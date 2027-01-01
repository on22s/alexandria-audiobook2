"""Step 1 lets a reply settle default roles without changing Auto routing (#3214, #2928)."""
import itertools
import json
import re
import sys
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import bracket_roles
import pass_quality as pq
import three_pass_generate as worker
from generate_script import LLMGenParams
from tests.pass_quality_family import PASS_QUALITY_FAMILY
from tests.refactor_patch_helpers import patch_family
from tests.three_pass_family import THREE_PASS_FAMILY


MOTTO = "He kept the old motto in mind, “We never close.”"
# A comma or a full stop leaves the quote to the model (#2928). The exclamation mark and the colon still keep the guess.
BOUND_MOTTO = "He kept the old motto in mind: “We never close!”"
HINT = "Nobody in our house could ever say “sorry” and mean it."
TAG = "“Wait here,” Mara said."
TAIL = [{"type": "SPOKEN", "text": "Wait here,"}, {"type": "NARRATOR", "text": "Mara said."}]
PAUSES = ("…", "…?", "…!", "—…")
# The gate matches the raw quote body, so spaces inside the marks must still bind (« …? » in French).
PADDED_PAUSES = ("…? ", " —…", "\u00a0…!\u00a0")

# #3305. Keep the controls in the same model-routed context as the pauses.
PAUSE_CASES = (
    *((f"“{body}”", True) for body in (
        "...?", "...!", "—...", "……?", "…?!", "?…", "—…?", "…—", "–…", "-…", " …？！ ", "…？", "…！", "？…", "…–",
        "！…", "!…", "…-", "…?!?", "?!?…")),
    *((quote, True) for quote in ("「…？」", "「…！」", "『…？』", "『…！』", "‘…’", "‘…?’", "‘ …? ’")),
    # #3320: every listed spelling is a pause too.
    *((quote, True) for quote in ("'…?'", "“– …”", "“- ...”", "“— …”", "“....?”", "“…...?”", "“?!…”", "“⋯？”",
                                  "“⋯⋯”", "「・・・」", "「。。。」", "「‥」", "“。。。”", "『―…』")),
    *((f"“{body}”", False) for body in (".", "?", "!", "?!", "..?", ". . ?", "Help!", "…A", "2…", "…? Later",
                                        "half-way…", "・", "。", "・。", "。・", "—", "– ?", "⋯A")),
)
# #3368. A pause that a cut splits, and then a single-quoted turn that a second paragraph reopens.
REOPENED_TURN = ("«…", "—» Then ‘Stay quiet.\n\n‘Meet me")
SPLIT_PAUSES = (("“…", "?”"), ("“—", "…”"), ("“.", "..!”"), ("「…", "！」"), ("‘…", "?’"),
                ('"...', '?"'), ("『…", "？』"))

# #3368. Where each single-quoted turn ends, by the mark of a turn that is already open. `read_marked_turns` reads a row.
SINGLE_TURNS = {
    "‘": (
        "by the stairs’⟧ Idris whispered.",
        "by the stairs’⟧ Idris whispered, turning toward the boys’ room.",
        "by the stairs’⟧ Idris whispered, while the boys’ Mira replied.",
        "by the stairs’⟧ Idris whispered. ⟪‘Run!’⟧ Mira shouted.",
        "by the stairs’⟦⟧ He stepped back. ⟪‘Run!’⟧ Mira shouted.",
        "by the stairs’⟧ Idris whispered, turning toward the boys’ room. ⟪‘Run!’⟧",
        "when the guards’ watch ends!’⟧ Idris whispered. ⟪‘Run!’⟧",
        "when the guards’ watch ends!’⟧ He eyed the boys’ room.",
        "‘inner by the guards’ watch ends!’⟧ Idris whispered.",
        "when the guards’ watch ends’⟧ Idris whispered.",
        "They were the guards’⟧",
        "They were the guards’⟧\n\nwatch ends!’",
        "’⟧ Idris whispered.",
        "don’t rock ’n’ roll when the guards’ watch ends!’⟧",
        "no closing quote here",
        "aaaaaaaaaaaaaaa ‘the guards’ watch ends!’⟧",
        "when we waited near the old steps’⟧~Idris said the boys’ room.",
        "when we waited near the old steps’⟦ ~Idris said the boys’⟧ room.",
        "rock ’n’’⟧ Idris whispered.",
        "past th’ gate!’⟧ Idris whispered.",
        "the guards’; run!’⟧ Idris whispered.",
        "the guards’) run!’⟧ Idris whispered.",
        "we were goin’⟧ Idris whispered. ⟪‘Run!’⟧",
        "the guards’⟧, Idris whispered. ⟪‘Run!’⟧",
        "keep goin’⟦⟧ He stepped back. ⟪‘Run!’⟧",
        "keep goin’⟧",
        "ask the guards’⟧.",
        "into the cabin’⟧ Idris whispered. ⟪‘Run!’⟧ ok’",
        "ask Robin’⟧ Idris whispered. later’",
        "I was goin’ and the guards’⟧, he said, ⟪‘Run!’⟧",
        "past the ol’",
        "we were goin’⟦⟧ to give ‘em a hand. ⟪‘Run!’⟧",
        "by the stairs’⟧, he nodded. ⟪‘The ol’ bridge fell.’⟧",
        "not the guards’, the captain’s watch ends’⟧",
        "by the stairs’⟧, he nodded. ⟪‘Run!’⟧",
        "the guards’⟦, the boys’⟧, ⟪‘Run!’⟧",
        "by the stairs’⟦, he passed the boys’, the guards’⟧ tower.",
        "by the stairs’⟦ he passed the boys’⟧ tower.",
        "by the stairs’⟧, he turned past the boys’\n—no.",
        "over the guards’⟦ shouts Mara, still calm, shut the boys’⟧ gate",
        "not the guards’! The captain’s watch ends’⟧",
        "past the ol’ bridge⟧\n\nShe read the guards’",
        "past the good ol’’⟧ Idris said.",
        "for the guards’, then for the captains’⟧",
        "for the guards’, then for the captains’⟧\n\nShe left.",
        "past the guards’ gate and home!’⟧ Idris nodded.",
        "past the guards’⟦ gate and the boys’⟧ room",
        "by the ‘…’ gate and home!’⟧ Idris nodded.",
        "past the ol’ bridge and the guards’⟦ gate, give ‘em the boys’⟧ room",
        "to the guards’⟧! He walked past the boys’ tower.",
        "by the stairs’⟧|He passed the boys’ tower.",
        "by the guards’⟦|gate and the boys’⟧ room.",
        "by the stairs’⟦|he passed the boys’⟧ tower.",
        "for the guards’⟦, then to the boys’⟧! He left.",
        "to the guards’⟦! The captain’s watch ends’⟧ Idris whispered.",
        "over the guards’⟦ captain said the boys’⟧ room",
        "by the stairs’⟧ the old man said, near the boys’ room.",
        "by the stairs’⟧ his mother said, near the boys’ room.",
        "by the stairs’⟧ a woman said, near the boys’ room.",
        "by the stairs’⟧ an old woman said, near the boys’ room.",
        "by the stairs’⟧ said Idris, near the boys’ room.",
        "over the guards’⟦ old man said the boys’⟧ room",
        "by the stairs’⟧ — Idris said, near the boys’ room.",
        "by the stairs’⟧ he said, near the boys’ room.",
        "by the wall of 6’⟦⟧ ⟪‘or more.’⟧",
        # A pause in quotation marks right after a possessive shows that the turn has ended.
        "by the guards’⟧ «…»",
        "by the guards’⟧ «…|?!» The gulls cried.",
        "by the guards’⟧ “…” Idris turned away.",
        "by the guards’⟧ ‘…’ Idris turned away.",
        "by the guards’⟧ ‘—…’ Idris turned away.",
        "by the guards’⟧ '…' Idris turned away.",
        "by the guards’⟧ … Idris turned away.",
        "by the guards’⟧ ‘…’",
        "by the guards’⟧ ‘…|?!’ The gulls cried.",
        "by the guards’⟧ ‘…’ and then the boys’ room.",
        "by the guards’ ‘…’ and then we left!’⟧ Idris nodded.",
        "by the guards’⟦ gate, ‘…’ and the boys’⟧ room.",
        "by the guards’⟦⟧ “Old Mill” gate.",
        "by the guards’⟦⟧ ⟪‘Go!’⟧ Idris said.",
    ),
    "'": (
        "by the stairs'⟧ Idris whispered.",
        "by the stairs'⟦⟧ didn't stop. ⟪'Run!'⟧",
        "when the guards' watch didn't end!'⟧ ⟪'Run!'⟧",
        "by the gate!'⟧ ⟪'Round here,'⟧ he said.",
        "by the guards'⟧ '…' Idris turned away.",
    ),
    None: (
        # A turn that opens in the text. Rounds 5 to 8.
        "Mara paused. ⟪‘I heard “Go!” through the boys’ door. I left.’⟧",
        "Mara heard “Go!” and said ⟪‘I saw Tess’⟦ as she left. The boys’⟧ coats fell.",
        "⟪‘Done.’⟧",
        "⟪‘I don’t know.’⟧",
        "⟪‘rock ’n’ roll.’⟧",
        "⟪‘Listen. Tess’⟦ hands. «…» The boys’⟧ coats.",
        "⟪‘Listen. I saw Tess’ hands holding Chris’⟦ Ada said. «…» Done.’⟧",
        "⟪‘Listen. Tess’   ~Ada said. «…» Done.’⟧",
        "⟪‘Listen. Tess’⟦  ~Ada said. «…» Done.’⟧",
        "⟪‘Listen. Tess’ she paused. 'Go!' «…» I left.’⟧",
        "⟪‘Listen. Tess’⟦⟧ and ⟪‘he heard «…» I left.’⟧",
        "⟪‘Listen. “Hi!” Tess’⟦⟧ and ⟪‘fort’s done.’⟧",
        "⟪‘Listen. Tess’ and 'It's Go!' «…» I left.’⟧",
        "⟪‘Listen. Tess’ and 'It's fine «…» I left.’⟧",
        "⟪‘Listen. Tess’ and 'Go «…» I left.’⟧",
        "⟪‘Listen. Tess’ and don't «…» I left.’⟧",
        "⟪‘A Tess’ done.’⟧ ⟪‘B Bess’ done.’⟧",
        "⟪‘A Tess’ done.’⟧ don’t won’t",
        "⟪‘Listen. Tess’ hands holding Chris’ coat. Done.’⟧",
        "⟪‘Listen. Tess’ rock ’n’’⟧ «…» Done.’",
        "⟪‘Listen. Tess’ and 'Go' and 'Hi' «…» I left.’⟧",
        "⟪‘Listen. Tess’⟦⟧ and ⟪‘«…» I left.’⟧",
        "⟪‘Listen. Tess’⟦⟧ “Hi” ⟪‘fort’s done.’⟧",
        "⟪'Listen. Tess' and ‘Go’ «…» I left.'⟧",
        "⟪‘Listen. Tess’ and 'It's fine «…» I left.’⟧ ⟪'after'⟧",
        "⟪‘Listen. Tess’ and '«…» I left.’⟧",
        "⟪‘Listen. Tess’ and 'rock 'n'' «…» I left.’⟧",
        "⟪‘«…» Tess’ hands. I left.’⟧",
        "Mara “Go!” ⟪‘I saw Tess’ hands. Done.’⟧",
        "⟪‘Tess’⟦ hands Chris’⟧ coat a. ⟪‘wait «…»’⟧",
        "⟪‘Tess’ hands Chris’ coat’⟧",
        "⟪‘Tess’ «…»’⟧",
        "⟪‘Tess’⟦⟧ a. ⟪‘wait «…»’⟧",
        "⟪‘Tess’⟦⟧ hands",
        "«‘Tess’ coat»’",
        "⟪‘Tess’⟦ hands coat’⟧ “x”",
        "⟪‘«»Tess’ coat’⟧",
        "⟪‘Tess’⟦⟧ «x» hands ⟪‘wait’⟧",
        "⟪‘We met “Old Tom” by the steps’⟧~Idris said. Then the boys’ room.",
        "⟪‘We met “Old Tom” by the steps’⟦ ~Idris said. Then the boys’⟧ room.",
        # Chunks.
        "«…|—» Then ⟪‘Stay quiet.\n\n‘Meet me|at the east gate!’⟧ Idris whispered.",
        "Then ⟪‘Stay quiet.\n\n‘Meet me|by the old gate|and wait for me!’⟧ Idris nodded.",
        "Then ⟪‘Stay quiet.\n\n‘Meet me|by the guards’ gate|and wait for me!’⟧ Idris nodded.",
        "Then ⟪‘Stay quiet.\n\n‘Meet me|by the old gate|and wait for me. Idris nodded.",
        "Then ⟪‘Stay quiet.\n\n‘Meet me|by the guards’⟦⟧ gate|and wait for me. Idris nodded.",
        "⟪‘Stay quiet|‘Meet me there!’⟧ Idris said.",
        "⟪‘Stay quiet, said Mara.⟧|⟪‘Meet me there!’⟧ Idris said.",
        "⟪‘Stay quiet, said Mara.⟧\n\n⟪‘Meet me there!’⟧ Idris said.",
        "⟪‘Stay quiet.⟧\n\nMara left. ⟪‘Meet me there!’⟧",
        "⟪‘Come in and wait|by the gate.’⟧ Idris nodded. ⟪‘Then go|home!’⟧ Mira said.",
        # Marks: double-quoted speech, touching marks, straight marks beside punctuation, elided words.
        "⟪‘He said “I’m goin’ home!’ and left” today.’⟧ Idris nodded.",
        "⟪‘He said “Go”’⟧ Idris left.",
        "⟪‘Go.’⟧⟪‘Run!’⟧ Mira said.",
        "⟪'Go.'⟧ He left ⟪'by the gate.'⟧",
        "He left (⟪'Go!'⟧).",
        "⟪'“Go,” he cried!'⟧ Mira nodded.",
        "He read [⟪'…Go!'⟧] aloud.",
        "⟪‘Stay quiet.\u2029by the gate.’⟧ Idris nodded.",
        "He said ⟪'Round the corner!'⟧ and left.",
        "He went 'round the corner!' and left.",
        "It was the '90s. ⟪'Go!'⟧ he said.",
        "⟪'It was the '90s!'⟧ he said.",
        "‘…’s odd. ⟪‘Go.’⟧",
        "He heard ‘…’ twice. ⟪‘Go ‘—…’ now.’⟧",
        # Chunks: a mark at a chunk's edge.
        "⟪‘Come in ‘…|?!’ and wait!’⟧ Idris nodded.",
        "⟪‘Come in “…|?!” and wait|for me!’⟧ Idris nodded.",
        "⟪‘Come in «…|?!» and wait!’⟧ Idris nodded.",
        "⟪‘Come in “and wait!’⟦⟧ Idris nodded.",
        "⟪‘Come in “and wait.\n\n‘For me!’⟧ Idris nodded.",
        "⟪‘Stay quiet|‘Meet me there!’⟦ by the guards’⟧ Idris said.",
        # Two readings of an earlier mark.
        "⟪‘Come|‘by the gate!’⟦ to the guards’⟧ Idris said.",
        "⟪‘We saw Tess’⟦⟧ ⟪‘Go!’⟧ and ⟪‘Run!’⟧ Mara cried.",
        "⟪‘We saw Tess’⟧, he said. ⟪‘Go!’⟧",
        "⟪‘Go to Tess’⟦⟧ ⟪‘now’⟦⟧ and ⟪‘then.’⟧ Mira left.",
        "⟪‘Go to the ‘old’ and the ‘new’ gate!’⟧ Mira left.",
        "⟪‘Go to the ‘old gate and wait.’ Mira left.",
        "⟪‘Come in.’⟧ She read ⟪‘Old|‘Tom!’⟧ twice.",
    ),
}


def narrated(*paragraphs):
    return [{"type": "NARRATOR", "text": text} for text in paragraphs]


def spoken(text):
    return {"type": "SPOKEN", "text": text}


def read_reply(*rows):
    """Read `+` as speech, `-` as narration and `*` as a SYSTEM row."""
    return [{"type": {"+": "SPOKEN", "-": "NARRATOR", "*": "SYSTEM"}[row[0]], "text": row[1:]} for row in rows]


def read_marked_turns(row, opener=None):
    """-> (chunks, turns). `⟪` stands before the mark that opens a turn and `⟧` after the mark that ends it.

    `⟦` stands after the first of several marks that can end it, and `⟧` then after the last one. A turn without
    a closer has no `⟦`, and its `⟧` can stand at a paragraph's end. `|` is a chunk edge, and `~` is a gap that
    lets `Idris said` just fit into the window for a reporting tag.
    """
    text, turns = "", [[-1, None, None]] if opener else []
    for char in row.replace("~", " " * (pq._ATTRIBUTION_WINDOW - len("Idris said"))):
        if char == "⟪":
            turns.append([len(text), None, None])
        elif char == "⟦":
            turns[-1][1] = len(text) - 1
        elif char == "⟧":
            turns[-1][2] = len(text) - (text[-1] in "’'")
        else:
            text += char
    want = []
    for start, first, last in turns:
        sure = first is None and last is not None and text[last:last + 1] in ("’", "'")
        want.append((start, last if sure else first, len(text) if last is None else last, sure))
    return text.split("|"), want


_FAMILY_FILES = frozenset(mod.__file__ for mod in PASS_QUALITY_FAMILY)


def count_lines(call, *args, **kwargs):
    """Count the lines of `pass_quality` that a call runs, a cost that the load of the machine does not change."""
    ran = 0

    def trace(frame, event, _):
        nonlocal ran
        if frame.f_code.co_filename not in _FAMILY_FILES:
            return None
        ran += event == "line"
        return trace

    before = sys.gettrace()
    sys.settrace(trace)
    try:
        call(*args, **kwargs)
    finally:
        sys.settrace(before)
    return ran


def get_outcome(call, *args, **kwargs):
    """Return the result, or the exception's name, so that a crash fails the comparison too."""
    try:
        return call(*args, **kwargs)
    except (AttributeError, IndexError, TypeError) as error:
        return type(error).__name__


class BoundedText(str):
    """Source text that fails a walk that keeps reading it. A slice shares the budget."""

    def __new__(cls, text, budget=None):
        value = super().__new__(cls, text)
        value.budget = [2000] if budget is None else budget
        return value

    def spend(self):
        self.budget[0] -= 1
        if self.budget[0] < 0:
            raise AssertionError("the walk does not move on")

    def find(self, *args):
        self.spend()
        return super().find(*args)

    def rfind(self, *args):
        self.spend()
        return super().rfind(*args)

    def __getitem__(self, key):
        self.spend()
        part = super().__getitem__(key)
        return BoundedText(part, self.budget) if isinstance(key, slice) else part


class AutoQuoteGateTests(unittest.TestCase):
    def setUp(self):
        self.params = LLMGenParams(segmentation="auto", quoted_must_be_spoken=True, unquoted_must_be_narrator=True)
        self.params.auto_quote_roles = worker.get_auto_quote_policy(worker.AUTO_QUOTE_CUT_PLAN)

    def test_only_the_chunk_with_a_hint_calls_the_model_and_keeps_its_answer(self):
        client = Mock()
        create = client.chat.completions.create
        for paragraphs in ((BOUND_MOTTO,), (BOUND_MOTTO, HINT), (MOTTO,)):
            create.reset_mock()
            with self.subTest(paragraphs=paragraphs):
                chunk = "\n\n".join((*paragraphs, TAG))
                reply = narrated(*paragraphs) + TAIL
                message = SimpleNamespace(content=json.dumps(reply, ensure_ascii=False))
                create.return_value = SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")],
                                                      usage=None)
                rows = worker.segment_chunk_adaptively(client, "stub", chunk, self.params)
                if paragraphs != (BOUND_MOTTO,):
                    create.assert_called_once()
                    self.assertEqual(reply, rows)
                else:
                    create.assert_not_called()
                    self.assertEqual(narrated(BOUND_MOTTO.split("“")[0].strip()) +
                                     [{"type": "SPOKEN", "text": "We never close!"}] + TAIL, rows)

    def test_live_and_saved_rows_agree_on_guesses_and_tagged_speech(self):
        chunk = "\n\n".join((MOTTO, HINT, TAG))
        analysis = next(pq.iter_chunk_quote_analyses([chunk], auto_quote_roles=True))
        start, end = chunk.index("“"), chunk.index("”")
        self.assertIn((start, end, "SPOKEN"), analysis["auto_quote_defaults"])
        spoken = narrated(chunk[:start].strip()) + [{"type": "SPOKEN", "text": "We never close."}]
        for rows, codes in (
                (narrated(MOTTO, HINT) + TAIL, []),
                (spoken + narrated(HINT) + TAIL, []),
                (narrated(MOTTO, HINT, TAG), ["quote_region_misclassified"])):
            with self.subTest(rows=rows):
                report = worker.validate_segment_for_params(chunk, rows, self.params, analysis)
                saved = pq.is_completed_prefix_matching(rows, [chunk], 1, auto_quote_roles=True)
                self.assertEqual(not codes, saved)
                self.assertEqual(saved, report["passed"])
                self.assertEqual(codes, [finding["code"] for finding in report["findings"]])
                if codes:
                    self.assertEqual(3, report["findings"][0]["entry_number"])
        self.assertIn((start, end, None), pq.get_auto_quote_reply_spans(chunk, analysis, True))

    def test_live_gate_requires_a_spoken_pause_beside_a_narrated_guess(self):
        rows = narrated(MOTTO, HINT)
        for body in (*PAUSES, *PADDED_PAUSES):
            with self.subTest(body=body):
                quote = f"“{body}”"
                chunk = "\n\n".join((MOTTO, HINT, quote))
                spoken = rows + [{"type": "SPOKEN", "text": body.strip()}]
                report = worker.validate_segment_for_params(chunk, spoken, self.params)
                self.assertTrue(report["passed"], report["findings"])
                rejected = worker.validate_segment_for_params(chunk, rows + narrated(quote), self.params)
                self.assertEqual([("quote_region_misclassified", 3)],
                                 [(f["code"], f["entry_number"]) for f in rejected["findings"]])

    def test_a_written_lead_cannot_turn_a_pause_guess_into_a_routing_hint(self):
        for body in (*PAUSES, "Wait…?", "…! Later", "—…Wait"):
            with self.subTest(body=body):
                chunk = f'The words "{body}" faded.\n\n{HINT}'
                analysis = next(pq.iter_chunk_quote_analyses([chunk], auto_quote_roles=True))
                start, end = chunk.index('"'), chunk.rindex('"')
                self.assertIn((start, end, "SPOKEN"), analysis["auto_quote_defaults"])
                spans = pq.get_auto_quote_reply_spans(chunk, analysis, True)
                self.assertIn((start, end, "SPOKEN" if body in PAUSES else None), spans)

    def test_a_single_period_or_words_with_an_ellipsis_are_not_a_lone_pause(self):
        for quote in ("“.”", "“Wait…”", "“...Later”", "“Wait…?”", "“…! Later”", "“—…Wait”"):
            with self.subTest(quote=quote):
                chunk = "\n\n".join((quote, HINT, TAG))
                rows = narrated(quote, HINT) + TAIL
                report = worker.validate_segment_for_params(chunk, rows, self.params)
                self.assertTrue(report["passed"], report["findings"])
                self.assertTrue(pq.is_completed_prefix_matching(rows, [chunk], 1, auto_quote_roles=True))

    def test_resume_requires_a_spoken_pause_beside_a_narrated_guess(self):
        rows = narrated(MOTTO, HINT)
        for body in (*PAUSES, *PADDED_PAUSES):
            quote = f"“{body}”"
            chunk = "\n\n".join((MOTTO, HINT, quote))
            resolution = worker.get_step1_quote_decisions([chunk], self.params)[0][1]
            self.assertIsNone(resolution)
            for controls in ({}, dict(segment_controls=self.params, quote_resolutions=[resolution],
                                      resolutions=["clean"], segment_chunk_counts=[3])):
                with self.subTest(body=body, saved_counts=bool(controls)):
                    self.assertTrue(pq.is_completed_prefix_matching(
                        rows + [{"type": "SPOKEN", "text": body.strip()}], [chunk], 1, auto_quote_roles=True, **controls))
                    self.assertFalse(pq.is_completed_prefix_matching(
                        rows + narrated(quote), [chunk], 1, auto_quote_roles=True, **controls))

    def test_pause_routing_keeps_speech_only_for_complete_pauses(self):
        for body, role in (("...?", "SPOKEN"), ("…?!", "SPOKEN"), ("–…", "SPOKEN"),
                           ("…？", "SPOKEN"), ("Wait…?!", None), ("half-way…", None)):
            with self.subTest(body=body):
                chunk = f'The words "{body}" faded.\n\n{HINT}'
                analysis = next(pq.iter_chunk_quote_analyses([chunk]))
                self.assertIn((chunk.index('"'), chunk.rindex('"'), role),
                              pq.get_auto_quote_reply_spans(chunk, analysis, True))
        # The next chunk closes a speech that is no pause, so its first part is speech too (#3784). A mark of another kind
        # leaves it to the reply.
        for chunks, roles in ((["‘…", "?’"], (["SPOKEN"], ["SPOKEN"])), (["‘…", "? Later’"], (["SPOKEN"], [])),
                              (["‘…", "2?’"], (["SPOKEN"], [])), (["‘?", "!’"], (["SPOKEN"], [])),
                              (["‘…", "?”"], ([pq.OpenSpeech((), True, True, True)], []))):
            with self.subTest(chunks=chunks):
                self.assertEqual(list(roles), [
                    [span[2] for span in pq.get_auto_quote_reply_spans(chunk, analysis, True) or ()]
                    for chunk, analysis in zip(chunks, pq.iter_chunk_quote_analyses(chunks), strict=True)])

    def test_single_pause_needs_a_real_opener_and_one_paragraph(self):
        for chunk, expected in (("‘ …? ’", ["SPOKEN"]), ("‘ \n… ’", ["SPOKEN"]),
                                ("rock‘ …? ’", []), ("‘ \n\n…\n\n’", []), ("‘ …\n \n’", [])):
            with self.subTest(chunk=chunk):
                analysis = next(pq.iter_chunk_quote_analyses([chunk]))
                self.assertEqual(expected, [s[2] for s in analysis.get("auto_quote_spans", ())])

    def test_pause_rules_apply_only_to_current_auto(self):
        for policy in (True, pq.LEGACY_AUTO_QUOTE_ROLES):
            literal = next(pq.iter_chunk_quote_analyses(["“…?!”"], auto_quote_roles=policy))
            self.assertEqual(policy is True, bool(literal.get("auto_quote_pauses")))
            self.assertEqual(policy is not True, pq.is_completed_prefix_matching(
                narrated("…?!"), ["“…?!”"], 1, auto_quote_roles=policy))
            for chunks, older in ((["‘…", "?’"], [[], []]), (["‘ …? ’"], [[]]), (["‘…?’"], [[None]])):
                with self.subTest(policy=policy, chunks=chunks):
                    analyses = pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=policy)
                    self.assertEqual([["SPOKEN"]] * len(chunks) if policy is True else older,
                                     [[s[2] for s in a.get("auto_quote_spans", ())] for a in analyses])

    def test_single_cut_needs_two_marked_halves_and_no_words(self):
        for chunks in (["‘…", "?’"], ["‘ ", "…?’"], ["‘…?", " ’"], ["‘…?", "’"],
                       ["He said ‘yes", "…’ and left."], ["‘Go…", "?’ she said."],
                       ["rock‘…", "?’"], ["‘Go home.", "Then rest,’ she said. The door shut."]):
            with self.subTest(chunks=chunks):
                analyses = list(pq.iter_chunk_quote_analyses(chunks))
                if chunks[0] == "‘…":
                    self.assertTrue(analyses[1].get("auto_quote_unverified"))
                    self.assertEqual([[(0, 2, "SPOKEN")], [(-1, 1, "SPOKEN")]],
                                     [a.get("auto_quote_spans") for a in analyses])
                    self.assertFalse(any(a.get("auto_quote_defaults") for a in analyses))
                else:
                    self.assertFalse(any(a.get("auto_quote_pauses") for a in analyses))
                    # A speech that the next chunk closes is no pause, and its first part is speech (#3784).
                    # A chunk with nothing after the opener has no speech to check. Where the paragraph would
                    # stay open at the cut, the reply says where the speech goes on, but may not narrate it.
                    first = {"rock‘…": None, "‘ ": None, "He said ‘yes": [pq.OpenSpeech((), True, True, False)]}
                    self.assertEqual([first.get(chunks[0], ["SPOKEN"]), None],
                                     [a.get("auto_quote_spans") and [s[2] for s in a["auto_quote_spans"]] for a in analyses])
                if chunks[0] == "‘Go home.":
                    self.assertEqual([[], []], [a["regions"] for a in analyses])
                    self.assertEqual([(None, "auto_quote_roles_disagree"), (None, "no_quote_boundaries")],
                                     [d[1:] for d in worker.get_step1_quote_decisions(chunks, self.params)])

    def test_single_cut_keeps_existing_defaults_only(self):
        chunks = ["‘…", "?’\n\n" + HINT]
        analysis = list(pq.iter_chunk_quote_analyses(chunks))[1]
        start, end = chunks[1].index("“"), chunks[1].index("”")
        self.assertEqual(((start, end, "SPOKEN"),), analysis.get("auto_quote_defaults"))
        self.assertEqual([(-1, 1, "SPOKEN"), (start, end, None)],
                         pq.get_auto_quote_reply_spans(chunks[1], analysis, True))
        for role in ("SPOKEN", "NARRATOR"):
            rows = [{"type": role, "text": "?"}, *narrated(HINT)]
            report = worker.validate_segment_for_params(chunks[1], rows, self.params, analysis)
            self.assertEqual(role == "SPOKEN", report["passed"], report["findings"])
            self.assert_resume(chunks, [1, 2], [{"type": "SPOKEN", "text": "…"}, *rows], role == "SPOKEN")

    def test_cut_must_pair_the_restored_single_quote(self):
        for chunks, slot, expected in ((["‘…", "?’ " + TAG], 1, [(-1, 1, "SPOKEN")]),
                                       (["‘…", "?’s " + TAG], 1, []),
                                       ([TAG + " ‘Let us say ‘…", "?’"], 0, [])):
            with self.subTest(chunks=chunks):
                analysis = list(pq.iter_chunk_quote_analyses(chunks))[slot]
                self.assertEqual(expected, analysis.get("auto_quote_pauses", []))

    def test_single_cut_keeps_the_closed_pause_and_routes_the_unfinished_quote(self):
        chunks = ["He waited. “…!” she said. ‘…", "?’ He left."]
        analysis = next(pq.iter_chunk_quote_analyses(chunks))
        for role in ("SPOKEN", "NARRATOR"):
            rows = [*narrated("He waited."), {"type": role, "text": "…!"},
                    *narrated("she said."), {"type": "SPOKEN", "text": "…"}]
            report = worker.validate_segment_for_params(chunks[0], rows, self.params, analysis)
            self.assertEqual(role == "SPOKEN", report["passed"], report["findings"])
            self.assert_resume(chunks, [4], rows, role == "SPOKEN")
        decision = worker.get_step1_quote_decisions(["He said “Go.” ‘…", "?’ He left."], self.params)[0]
        self.assertEqual((None, "auto_quote_unverified"), decision[1:])

    def test_first_chunk_resumes_with_the_spoken_single_half(self):
        for lead in ("He said ", "(", "He stopped—"):
            chunks = [lead + "‘…", "?’)" if lead == "(" else "?’"]
            with self.subTest(lead=lead):
                self.assert_resume(chunks, [2], [*narrated(lead.strip()), {"type": "SPOKEN", "text": "…"}], True)
                self.assert_resume(chunks, [2], narrated(lead.strip(), "…"), False)

    def test_pause_must_fill_the_whole_quote(self):
        for quote, accepted in (("‘ …? ’", False), ("‘ …? Later’", True), ("‘…? Later’", True),
                                ("“…!”", False), ("“…? Later”", True), ("“..?”", True)):
            with self.subTest(quote=quote):
                self.assert_resume([quote], [1], narrated(quote), accepted)
        chunk = "He waited. ‘ …? Later’ she said."
        rows = narrated("He waited.", "‘ …? Later’ she said.")
        self.assertTrue(worker.validate_segment_for_params(chunk, rows, self.params)["passed"])
        self.assert_resume([chunk], [2], rows, True)

    def test_literal_pause_keeps_its_role_after_model_punctuation_edits(self):
        lead = "Mr. Hale didn’t look up from the long ledger on his desk -- not once."
        chunk = lead + " “…?” he asked."
        for before, after in (("", ""), ("…", "..."), ("Mr.", "Mr"), ("’", "'"), (" -- ", " — ")):
            for role in ("SPOKEN", "NARRATOR"):
                with self.subTest(before=before, role=role):
                    rows = [*narrated(lead.replace(before, after)), {"type": role, "text": "…?".replace(before, after)},
                            *narrated("he asked.")]
                    report = worker.validate_segment_for_params(chunk, rows, self.params)
                    self.assertEqual([] if role == "SPOKEN" else [("quote_region_misclassified", 2)],
                                     [(f["code"], f["entry_number"]) for f in report["findings"]])

    def test_literal_pause_accepts_equivalent_marks_only_as_speech(self):
        for quote, reply in (("“……”", "…"), ("“……”", "..."), ("“……?”", "…?"),
                             ("「……？」", "…？"), ("「……？」", "……?"), ("「…？」", "…?"),
                             ("“…?”", "…？"), ("“…!”", "…！"), ("“…!?”", "…?!"), ("“…?”", "…"),
                             ("“…”", "… …"), ("“. . .”", "…"), ("“…”", ". . ."), ("“...”", "…"),
                             ("“…”", "．．．"), ("“…”", "…..."), ("“…”", "！…"), ("“…”", "…!"),
                             ("“—…”", "…"), ("“?…”", "…"), ("“…”", "—…"), ("「…！」", "...!")):
            lead, tag = ("トムは見た。", "と彼は言った。") if quote == "「…？」" else ("Tom looked over.", "he said.")
            chunk = f"{lead} {quote} {tag}"
            for role in ("SPOKEN", "NARRATOR"):
                with self.subTest(quote=quote, reply=reply, role=role):
                    rows = [*narrated(lead), {"type": role, "text": reply}, *narrated(tag)]
                    report = worker.validate_segment_for_params(chunk, rows, self.params)
                    self.assertEqual([] if role == "SPOKEN" else [("quote_region_misclassified", 2)],
                                     [(f["code"], f["entry_number"]) for f in report["findings"]])

    def test_narration_ellipsis_cannot_shift_a_quoted_pause(self):
        for before, after in (("…", ","), ("…", "..."), (",", "…"), ("…", "…")):
            chunk = f"He paused{before} then spoke. “…” he said. “Go,” she said."
            for role, later in (("SPOKEN", "Go,"), ("NARRATOR", "Go,"), ("NARRATOR", "Go…,")):
                with self.subTest(before=before, after=after, role=role, later=later):
                    rows = [*narrated(f"He paused{after} then spoke."), {"type": role, "text": "…"},
                            *narrated("he said."), {"type": "SPOKEN", "text": later}, *narrated("she said.")]
                    report = worker.validate_segment_for_params(chunk, rows, self.params)
                    self.assertEqual([] if role == "SPOKEN" else [("quote_region_misclassified", 2)],
                                     [(f["code"], f["entry_number"]) for f in report["findings"]])

    def test_pause_cannot_move_past_a_tag_or_borrow_an_ellipsis(self):
        chunk = "He stopped… “…?” he said."
        rows = [*narrated("He stopped…"), {"type": "SPOKEN", "text": "…"}, *narrated("he said.")]
        self.assertTrue(worker.validate_segment_for_params(chunk, rows, self.params)["passed"])
        moved = [*narrated("He stopped.", "he said."), {"type": "SPOKEN", "text": "...？"}]
        self.assertFalse(worker.validate_segment_for_params(chunk, moved, self.params)["passed"])
        for changed in (narrated("…?"), [*narrated("?"), {"type": "SPOKEN", "text": "…"}]):
            rows = [*narrated("He stopped…"), *changed, *narrated("he said.")]
            report = worker.validate_segment_for_params(chunk, rows, self.params)
            self.assertIn(("quote_region_misclassified", 2),
                          [(f["code"], f["entry_number"]) for f in report["findings"]])

    def test_pause_boundaries_live_and_on_resume(self):
        def speech(text):
            return {"type": "SPOKEN", "text": text}

        def narrator(text):
            return {"type": "NARRATOR", "text": text}

        def twins(rows, pause, resumes):
            yield rows, True, resumes
            yield [*rows[:pause], dict(rows[pause], type="NARRATOR"), *rows[pause + 1:]], False, False

        lead, tag = narrator("Tom looked over."), narrator("he said.")
        pause = speech("…")
        cases = [
            ("He said. “…!” “Did you?”", [
                *twins([narrator("He said."), speech("… Did you?")], 1, False),
                ([narrator("He said."), speech("…? Did you!")], False, False),
            ]),
            ("He said. “…!” “…?”", [
                *twins([narrator("He said."), speech("…! …?")], 1, True),
                ([narrator("He said."), speech("…? …!")], False, False),
            ]),
            ("He said.\n\n…\n\n…\n\n“…”", twins([*narrated("He said.", "…", "…"), pause], 3, True)),
            ("Intro.\n\nMara…「…？」\n\nShe left.", [
                ([narrator("Intro."), dict(speech("?"), source_label="Mara…"), narrator("She left.")], False, False),
            ]),
            ("Tom looked over. “…” “I see.” he said.", [
                *twins([lead, speech("… I see."), tag], 1, True),
                ([lead, speech("I … see."), tag], False, False),
                ([lead, speech("I see.…"), tag], False, False),
            ]),
            ("Tom looked over. “I see.” “……” he said.", twins([lead, speech("I see. ……"), tag], 1, True)),
            ("トムは見た。「……」「わかった」と彼は言った。", [
                *twins([narrator("トムは見た。"), speech("……わかった"), narrator("と彼は言った。")], 1, True),
                ([narrator("トムは見た。"), speech("「……」「わかった」"), narrator("と彼は言った。")], False, True),
                ([narrator("トムは見た。"), narrator("「……」「わかった」"), narrator("と彼は言った。")], False, False),
            ]),
            ("Tom looked over.\n\n“…”\n\n“Fine,” he said.", twins([lead, speech("… Fine,"), tag], 1, True)),
            ("Tom looked over. “…” “I see.” “…” he said.", [
                *twins([lead, speech("… I see. …"), tag], 1, True),
                ([lead, speech("… I see."), tag], False, False),
            ]),
            ("Tom looked over. “…” “…” he said.", [
                *twins([lead, speech("… …"), tag], 1, True),
                ([lead, pause, tag], False, False),
            ]),
            ("Tom looked over. “…” he said. “…” she said.", [
                ([lead, speech("… he said. …"), narrator("she said.")], False, False),
                ([lead, pause, narrator("…"), tag, pause, narrator("she said.")], False, False),
                ([lead, speech("… …"), tag, narrator("she said.")], False, False),
                ([lead, narrator("… …"), tag, narrator("she said.")], False, False),
            ]),
            ("Tom looked up.\n\n…\n\n“…” he said.",
             twins([*narrated("Tom looked up.", "…"), pause, tag], 2, True)),
            ("Tom looked up.\n\n……\n\n「……？」と彼は言った。",
             twins([*narrated("Tom looked up.", "……"), speech("……？"), narrator("と彼は言った。")], 2, True)),
            ("He paused… then spoke. “…” she said.",
             twins([*narrated("He paused", "…", "then spoke."), pause, narrator("she said.")], 3, False)),
            ("“…” he said.\n\n…\n\nTom left.", twins([pause, tag, *narrated("…", "Tom left.")], 0, True)),
            ("Tom looked over. “…Wait.” he said. “…” she said.",
             twins([lead, pause, speech("Wait."), tag, pause, narrator("she said.")], 4, False)),
            ("Tom looked over. “Wait…” he said. “…” she said.",
             twins([lead, speech("Wait"), pause, tag, pause, narrator("she said.")], 4, False)),
            ("He paused… “…?” he said.", twins([narrator("He paused."), speech("…?"), tag], 1, False)),
            ("Tom looked over. “…!” he said.", [
                ([lead, speech("…?"), tag], False, False),
                ([lead, pause, narrator("!"), tag], False, False),
                *twins([lead, pause, speech("!"), tag], 2, False),
            ]),
            ("Tom looked over. “…?” he asked.", [
                *twins([lead, pause, speech("?"), narrator("he asked.")], 2, False),
                ([lead, speech("…!"), narrator("he asked.")], False, False),
            ]),
            ("Tom looked over. “..” he said.", twins([lead, speech(".."), tag], 1, True)),
            ("Tom looked over. “…” he said.", [
                case for marks in ("…", "……", "...", ". . .", "..", "‥", "・・・", "⋯", "。。。", "．．", "･･･", "｡｡｡")
                for case in twins([lead, speech(marks), tag], 1, marks == "…")
            ]),
        ]
        original = "Mr. Hale didn’t look up from the long ledger on his desk -- not once."
        for before, after in (("", ""), ("…", "..."), ("Mr.", "Mr"), ("’", "'"), (" -- ", " — ")):
            rows = [narrator(original.replace(before, after)), speech("…?".replace(before, after)), narrator("he asked.")]
            cases.append((original + " “…?” he asked.", twins(rows, 1, before == after)))
        for quote, reply in (("“……”", "…"), ("“……”", "..."), ("“……?”", "…?"),
                             ("「……？」", "…？"), ("「……？」", "……?"), ("「…？」", "…?"),
                             ("“…?”", "…？"), ("“…!”", "…！"), ("“…!?”", "…?!"), ("“…?”", "…")):
            start, end = ("トムは見た。", "と彼は言った。") if quote == "「…？」" else ("Tom looked over.", "he said.")
            cases.append((f"{start} {quote} {end}", twins([narrator(start), speech(reply), narrator(end)], 1, False)))
        cases.append(("Tom looked over. “…” … he said. “…” she said.",
                      twins([lead, pause, narrator("…"), tag, pause, narrator("she said.")], 4, True)))
        for meta in ({}, {"source_label": "Mara"}):
            cases.append(("Intro.\n\nMara「Wait!」\n\nShe left. “…?”",
                          [([narrator("Intro."), dict(speech("MaraWait!"), **meta),
                             narrator("She left."), speech("…?")], False, True)]))
            cases.append(("Intro.\n\nMara「…？」\n\nShe left.",
                          [([narrator("Intro."), dict(speech("Mara…？"), **meta),
                             narrator("She left.")], False, True)]))
        for marks in ("！…", "!…", "…-"):
            cases.append((f"Tom looked over. “{marks}” he said.", twins([lead, speech(marks), tag], 1, True)))
        for marks in ("…? Later", "…A", "..?"):
            cases.append((f"“{marks}”", [(narrated(f"“{marks}”"), False, True)]))
        cases.append(("‘ …? Later’", [(narrated("‘ …? Later’"), True, True)]))
        for later in ("Go,", "Go…,"):
            rows = [narrator("He paused, then spoke."), pause, tag, speech(later), narrator("she said.")]
            cases.append(("He paused… then spoke. “…” he said. “Go,” she said.", twins(rows, 1, False)))
        labelled = "Intro.\n\nMara「…？」\n\nShe left."
        saved = next(pq.iter_chunk_quote_analyses([labelled]))["regions"]
        cases.append((labelled, [
            *twins(saved, 1, True),
            ([*saved[:2], narrator("She stayed.")], False, False),
            ([*saved[:2], narrator("")], False, False),
            ([speech("Intro."), *saved[1:]], False, False),
            (saved[:-1], False, False),
        ]))
        cases.append(("Tom looked over. “…?” he asked.", [
            ([lead, {"type": "SYSTEM", "text": "…?"}, narrator("he asked.")], False, False),
        ]))
        def check(chunks, replies, prefix=None, missing=None):
            which = int(prefix is not None)
            analysis = list(pq.iter_chunk_quote_analyses(chunks))[which]
            for rows, live, resume in replies:
                with self.subTest(chunks=chunks, rows=rows):
                    report = worker.validate_segment_for_params(chunks[which], rows, self.params, analysis)
                    self.assertEqual(live, report["passed"], report["findings"])
                    if not live and missing is not None:
                        self.assertIn(("quote_region_misclassified", missing + 1),
                                      [(f["code"], f.get("entry_number")) for f in report["findings"]])
                    counts = [len(prefix), len(rows)] if prefix else [len(rows)]
                    self.assert_resume(chunks, counts, (prefix or []) + rows, resume)

        for chunk, replies in cases:
            check([chunk], replies)
        check(["“…” he said. Then", "she left."], [(narrated("… he said. Then"), True, True)])
        for start in ("He said ", "(", "He stopped—"):
            check([start + "‘…", "?’)" if start == "(" else "?’"], twins([narrator(start.strip()), pause], 1, True))
        check(["He said “Go.” ‘…", "?’ He left."], twins([narrator("He said"), speech("Go."), pause], 2, True))
        split = ["He looked up. “…", "?” “Stay,” he said."]
        check(split, twins([narrator("He looked up."), speech("...")], 1, False))
        check(split, [
            *twins([speech("?"), speech("Stay,"), tag], 0, True),
            ([speech("Stay,"), tag], False, False),
        ], [narrator("He looked up."), pause])

        for chunks, which, rows, missing in (
                (["She waited. “…” “…” Then she left."], 0,
                 [*narrated("She waited."), speech("…"), speech("…"), *narrated("Then she left.")], 2),
                (["He waited. “…!” she said. ‘…", "?’ He left."], 0,
                 [*narrated("He waited."), speech("…!"), *narrated("she said."), speech("…")], 1),
                (["He waited. “…!” ‘…", "?’ He left."], 0,
                 [narrator("He waited."), speech("…!"), pause], 1),
                (["He left. ‘?", "…’ “…!” she said."], 1,
                 [pause, speech("…!"), narrator("she said.")], 1),
                (["He left. ‘?", "…’ He waited. “…!” she said."], 1,
                 [speech("…"), *narrated("He waited."), speech("…!"), *narrated("she said.")], 2)):
            prefix = [narrator("He left."), speech("?")] if which else None
            check(chunks, [
                *twins(rows, missing, True),
                (rows[:missing] + rows[missing + 1:], False, False),
            ], prefix, missing)

    def assert_pause_reply(self, chunk, rows, accepted, *, exact=None, counted=None, system=True,
                           before=None, after=None, entry=None):
        chunks = ([before[0]] if before else []) + [chunk] + ([after] if after else [])
        self.params.model_system = system
        analysis = list(pq.iter_chunk_quote_analyses(chunks))[int(bool(before))]
        with self.subTest(chunks=chunks, rows=rows, system=system, path="live"):
            report = worker.validate_segment_for_params(chunk, rows, self.params, analysis)
            self.assertEqual(accepted, report["passed"], report["findings"])
            if entry is not None:
                self.assertIn(("quote_region_misclassified", entry),
                              [(f["code"], f.get("entry_number")) for f in report["findings"]])
        saved = (before[1] if before else []) + rows
        counts = ([len(before[1])] if before else []) + [len(rows)]
        decisions = [d[1] for d in worker.get_step1_quote_decisions(chunks, self.params)]
        controls = dict(segment_controls=self.params, quote_resolutions=decisions,
                        resolutions=[d or "clean" for d in decisions], segment_chunk_counts=counts)
        for path, expected, options in (("exact", exact, {}), ("counted", counted, controls)):
            with self.subTest(chunks=chunks, rows=rows, system=system, path=path):
                self.assertEqual(accepted if expected is None else expected, pq.is_completed_prefix_matching(
                    saved, chunks, len(counts), auto_quote_roles=True, model_system=system, **options))

    def test_adjacent_ascii_groups_keep_their_source_turns(self):
        for first, second in (("Wait...", "...?"), ("...", "...?"), ("..", ".."), ("Wait..", "...")):
            chunk = f"Tom looked over. “{first}” “{second}” he said."
            for text in (first, f"{first} {second}"):
                rows = [*narrated("Tom looked over."), {"type": "SPOKEN", "text": text}, *narrated("he said.")]
                self.assert_pause_reply(chunk, rows, text != first)

    def test_sentence_boundary_separates_a_pause_from_worded_speech(self):
        for suffix, after in (("?” he said.", None), ("", "?” he said.")):
            chunk = "Tom looked over. “Wait…” “…" + suffix
            for text in ("Wait…", "Wait. …", "Wait. ...", "Wait! …", "Wait。…"):
                turn = {"type": "SPOKEN", "text": text + ("?" if suffix and text != "Wait…" else "")}
                rows = [*narrated("Tom looked over."), turn]
                if suffix:
                    rows.extend(narrated("he said."))
                self.assert_pause_reply(chunk, rows, text != "Wait…", exact=False, after=after)

        # A punctuation edit on the worded row cannot consume the
        # following row's independently retained pause.
        for mark, edit in (("?", "!"), ("!", "?")):
            chunk = f"Tom looked over. “Wait…{mark}” “…{mark}” he said."
            turn = {"type": "SPOKEN", "text": "Wait…" + edit}
            for ending in (mark, edit):
                rows = [*narrated("Tom looked over."), turn, {"type": "SPOKEN", "text": "…" + ending},
                        *narrated("he said.")]
                self.assert_pause_reply(chunk, rows, ending == mark, exact=False)

    def test_single_cut_keeps_exact_speech_and_checks_system_spelling(self):
        left, right = "He waited. ‘…", "?’ She left."
        lead, tail = narrated("He waited."), narrated("She left.")
        prefix = (left, [*lead, {"type": "SPOKEN", "text": "‘…"}])
        # Main accepts the exact SYSTEM spelling on resume. The live
        # text gate rejects the opening half even with the opener intact.
        for role in ("SPOKEN", "SYSTEM", "NARRATOR"):
            for first, second in (("‘…", "?’"), ("…", "?")):
                exact = role == "SPOKEN" or (role == "SYSTEM" and first == "‘…")
                self.assert_pause_reply(left, [*lead, {"type": role, "text": first}],
                                        role == "SPOKEN", exact=exact, counted=exact, after=right)
                self.assert_pause_reply(right, [{"type": role, "text": second}, *tail],
                                        exact, before=prefix)

        # A middle chunk can preserve either, both or neither delimiter.
        for first in ("?", "?’"):
            for last in ("…", "‘…"):
                rows = [{"type": "SPOKEN", "text": first}, *narrated("She left."), {"type": "SPOKEN", "text": last}]
                self.assert_pause_reply("?’ She left. ‘…", rows, True, before=prefix, after="?’ He waited.")

    def test_dash_prefixed_pause_keeps_the_sentence_boundary(self):
        for dash in "—–-":
            chunk = f"Tom looked over. “Wait…” “{dash}…” he said."
            for text in ("Wait…", f"Wait. {dash}…", f"Wait? {dash}…", f"Wait! {dash}…"):
                rows = [*narrated("Tom looked over."), {"type": "SPOKEN", "text": text}, *narrated("he said.")]
                self.assert_pause_reply(chunk, rows, text != "Wait…", exact=False)
            rows = [*narrated("Tom looked over."), {"type": "SPOKEN", "text": "Wait…"}]
            self.assert_pause_reply(chunk, rows + narrated(dash + "…", "he said."), False)
            self.assert_pause_reply(chunk, rows + [{"type": "SPOKEN", "text": dash + "…"}] + narrated("he said."), True)

    def test_adjacent_quote_marks_identify_the_exact_glyph_groups(self):
        for system in (False, True):
            chunk = "トムは見た。「待って……」「……？」と彼は言った。"
            for text in ("待って…………？", "待って……？", "待って………？", "待って……"):
                rows = [*narrated("トムは見た。"), {"type": "SPOKEN", "text": text}, *narrated("と彼は言った。")]
                self.assert_pause_reply(chunk, rows, text == "待って…………？", system=system)
            lead = [*narrated("トムは見た。"), {"type": "SPOKEN", "text": "待って……"}]
            self.assert_pause_reply(chunk, lead + narrated("……？", "と彼は言った。"), False, system=system)
            self.assert_pause_reply(chunk, lead + [{"type": "SPOKEN", "text": "……？"}] + narrated("と彼は言った。"),
                                    True, system=system)

        chunk = "ミナは見た。「……」「……待って？」と彼女は言った。"
        for text in ("…………待って？", "……待って？"):
            rows = [*narrated("ミナは見た。"), {"type": "SPOKEN", "text": text}, *narrated("と彼女は言った。")]
            self.assert_pause_reply(chunk, rows, text == "…………待って？")

        for gap in ("", " "):
            chunk = f"ミキが見た。「行こう...」{gap}「...！」と彼女は言った。"
            rows = [*narrated("ミキが見た。"), {"type": "SPOKEN", "text": "行こう......！"}, *narrated("と彼女は言った。")]
            self.assert_pause_reply(chunk, rows, not gap)

    def test_single_cut_worker_takes_the_heard_quotation_as_speech(self):
        left = "‘…"
        previous = [{"type": "SPOKEN", "text": "…"}]
        for lead, words, tail, role in (
                ("She heard the", "The courier has arrived! Bring the blue ledger at once!",
                 "which burst from the doorway.", "SPOKEN"),
                ("She said,", "Run now!", "and left.", "SPOKEN"),
                ("She wrote the word", "sorry", "twice.", "NARRATOR")):
            chunk = f'?’\n\n{lead} "{words}" {tail}'
            chunks = [left, chunk]
            analysis = list(pq.iter_chunk_quote_analyses(chunks))[1]
            decision = worker.get_step1_quote_decisions(chunks, self.params)[1][:2]
            for kind in ("SPOKEN", "NARRATOR"):
                rows = [{"type": "SPOKEN", "text": "?"}, *narrated(lead), {"type": kind, "text": words}, *narrated(tail)]
                with self.subTest(lead=lead, kind=kind):
                    client = Mock()
                    create = client.chat.completions.create
                    create.return_value = SimpleNamespace(choices=[SimpleNamespace(
                        message=SimpleNamespace(content=json.dumps(rows)), finish_reason="stop")], usage=None)
                    saved = worker.segment_chunk_adaptively(client, "mock", chunk, self.params,
                                                            quote_analysis=analysis, quote_decision=decision)
                    self.assertEqual(rows if kind == role else [], saved)
                    self.assertEqual(1 if kind == role else 2, create.call_count)
                self.assert_split_recovery(chunks, [previous, rows], 1, kind == role, False)
                self.assert_split_recovery(chunks, [previous, [*narrated("?"), *rows[1:]]], 1, False, False)

    def test_legacy_joined_speech_keeps_the_ordinary_range_beside_a_pause(self):
        for left, right, first, last in (("“Hold now!”", "“Wait, listen!”", "Hold now!", "Wait, listen!"),
                                         ("「赤い扉！」", "『青い扉！』", "赤い扉！", "青い扉！")):
            for early in (False, True):
                pause = "「—…！」"
                chunks = [pause + "\n\n" + left, right] if early else [left, right + "\n\n" + pause]
                for words in ([first, last], [first + " " + last]):
                    for role in ("SPOKEN", "NARRATOR"):
                        rows = [{"type": "SPOKEN", "text": text} for text in words]
                        rows.insert(0 if early else len(rows), {"type": role, "text": pause})
                        with self.subTest(chunks=chunks, rows=rows):
                            self.assert_resume(chunks, None, rows, role == "SPOKEN")

    def test_legacy_system_keeps_narration_boundaries_beside_a_pause(self):
        for left, right, first, last in (("“Hold now!”", "“Wait, listen!”", "Hold now!", "Wait, listen!"),
                                         ("The gate shifted.", "Rain fell.", "The gate shifted.", "Rain fell.")):
            chunks = [left, right + "\n\n「—…！」"]
            for words in ([first, last], [first + " " + last]):
                rows = [*narrated(*words), {"type": "SPOKEN", "text": "「—…！」"}]
                # The marks show that the quoted words are speech (#3339), so narration is wrong in either split.
                with self.subTest(chunks=chunks, rows=rows):
                    self.assertEqual(len(words) == 2 and left == first, pq.is_completed_prefix_matching(
                        rows, chunks, 2, auto_quote_roles=True, model_system=True))

    def test_legacy_narration_can_cross_either_pause_chunk_boundary(self):
        for chunks, narration, swapped, index in (
                (["“...?” he said. Then", "she left."], "he said. Then she left.", "he said. Then left she.", 0),
                (["She put it", "down. “...?”"], "She put it down.", "She it put down.", 1)):
            for role in ("SPOKEN", "NARRATOR"):
                turn = {"type": role, "text": "...?"}
                for text in (narration, swapped, narration + " More."):
                    rows = narrated(text)
                    rows.insert(index, turn)
                    with self.subTest(chunks=chunks, rows=rows):
                        self.assert_resume(chunks, None, rows, role == "SPOKEN" and text == narration)
                live = narrated(chunks[index].replace("“...?”", "").strip())
                live.insert(index, turn)
                self.assert_pause_reply(chunks[index], live, role == "SPOKEN", system=False)

    def test_split_pause_keeps_the_heard_command_spoken_and_the_written_word_narrated(self):
        command = "Turn the valve! Let the steam out!"
        tail = "which echoed off the stairwell."
        before = ("‘…", [{"type": "SPOKEN", "text": "…"}])
        for system in (False, True):
            for lead in ("She heard this", "She heard that", "She listened to the", "She heard the voice shout the",
                         "They listened to his", "She overheard the", "We listened for the", "She wrote the word"):
                written = lead == "She wrote the word"
                words, ending = ("sorry", "twice.") if written else (command, tail)
                if lead in ("She heard that", "She overheard the", "We listened for the"):
                    ending = "that carried down the hall."
                chunk = f'?’\n\n{lead} "{words}" {ending}'
                for kind in ("SPOKEN", "NARRATOR"):
                    rows = [{"type": "SPOKEN", "text": "?"}, *narrated(lead),
                            {"type": kind, "text": words}, *narrated(ending)]
                    chunks = [before[0], chunk]
                    self.assert_split_recovery(chunks, [before[1], rows], 1, (kind == "NARRATOR") == written, system)
                    self.assert_split_recovery(chunks, [before[1], [*narrated("?"), *rows[1:]]], 1, False, system)

    def test_grouped_pauses_after_a_separate_worded_turn(self):
        for lead, first, middle, last, tail, marks in (
                ("梅が来た。", "再見……", "…", "…？", "と梅は言った。", "「」『』「」"),
                ("梅が来た。", "再見...", "...", "...!", "と梅は言った。", "「」『』「」"),
                ("He turned. ", "Wait…", "…", "…?", " she said.", "“”“”“”")):
            chunk = f"{lead}{marks[0]}{first}{marks[1:3]}{middle}{marks[3:5]}{last}{marks[5]}{tail}"
            for system in (False, True):
                for kind, body in (("SPOKEN", middle + last), ("SPOKEN", last), ("NARRATOR", middle + last)):
                    rows = [*narrated(lead.strip()), {"type": "SPOKEN", "text": first},
                            {"type": kind, "text": body}, *narrated(tail.strip())]
                    valid = kind == "SPOKEN" and body == middle + last
                    self.assert_pause_reply(chunk, rows, valid, system=system)

        chunk = "Mara turned. “Hold…”“…”“……”“…”“…?” she said."
        for middle in ("……", "…", "……!"):
            rows = [*narrated("Mara turned."), {"type": "SPOKEN", "text": "Hold……"},
                    {"type": "SPOKEN", "text": middle}, {"type": "SPOKEN", "text": "……?"}, *narrated("she said.")]
            self.assert_pause_reply(chunk, rows, middle == "……")

    def test_legacy_joined_narration_after_an_unspaced_closer(self):
        self.params.model_system = False
        for quote, first, second in (("「…？」", "と彼は", "言った。"), ("“...?”", "Then Ivo", "left quietly."),
                                     ("“...?”", "— Then Ivo", "left quietly.")):
            chunks = [quote + first, second]
            for kind in ("SPOKEN", "NARRATOR"):
                pause = {"type": kind, "text": quote[1:-1]}
                spoken = kind == "SPOKEN"
                self.assert_pause_reply(chunks[0], [pause, *narrated(first)], spoken, system=False, after=second)
                self.assert_pause_reply(second, narrated(second), True, system=False,
                                        before=(chunks[0], [pause, *narrated(first)]), exact=spoken, counted=spoken)
                with self.subTest(chunks=chunks, kind=kind):
                    self.assert_resume(chunks, None, [pause, *narrated(first + " " + second)], spoken)
                    self.assert_resume(chunks, None, [pause, *narrated(second + " " + first)], False)

    def test_two_sided_cut_refuses_a_narrated_command(self):
        # #3339: both saved-prefix paths refuse the command that live validation refuses.
        before = ("The wheel turned. 「…", [*narrated("The wheel turned."), {"type": "SPOKEN", "text": "…"}])
        for kind in ("NARRATOR", "SPOKEN"):
            rows = [{"type": "SPOKEN", "text": "?"}, {"type": kind, "text": "Wait wait!"},
                    {"type": "SPOKEN", "text": "—"}]
            for system in (False, True):
                self.assert_pause_reply('?」 “Wait wait!” “—', rows, kind == "SPOKEN",
                                        before=before, after='...” The axle held.', system=system)

    def test_split_pause_leaves_a_written_quotation_to_the_ordinary_gate(self):
        # A neutral relative clause is no evidence of speech. The uncut sentence keeps its narrated reading.
        # Beside the cut, a copying verb gives the same role (#3358). Without one, neither role may pass there.
        before = ("‘…", [{"type": "SPOKEN", "text": "…"}])
        words = "Keep these panes shut!"
        for lead, tail, copied in (("Nela photocopied the", "which occupied the center of the card.", True),
                                   ("Nela took a photo of the", "that spanned the width of the board.", False),
                                   ("Nela pasted over the", "which occupied the top of the poster.", True),
                                   ("Nela underlined the", "which stood in the middle of the placard.", False),
                                   ("She heard the bell. Nela erased the", "which ran down the board.", True)):
            for opener, closer in ('""', "“”", "「」"):
                line = f"{lead} {opener}{words}{closer} {tail}"
                for system in (False, True):
                    for kind in ("SPOKEN", "NARRATOR"):
                        rows = [*narrated(lead), {"type": kind, "text": words}, *narrated(tail)]
                        self.assert_pause_reply(line, rows, kind == "NARRATOR", system=system)
                        beside = copied and kind == "NARRATOR"
                        self.assert_pause_reply(f"?’\n\n{line}", [{"type": "SPOKEN", "text": "?"}, *rows], beside,
                                                system=system, before=before)
                        self.assert_pause_reply(f"{line}\n\n‘—", [*rows, {"type": "SPOKEN", "text": "—"}], beside,
                                                system=system, after="…’ Kito waited.")

    # What a reply gets (live, exact match, resume of a book that was saved with it):
    # A accepted on every path, C refused by the exact match alone, R refused on every path. N and M are wrong replies
    # that a single-quoted speech now refuses (#3784). A book that was saved with one before still resumes as it did:
    # N was an A, and M was a C.
    VERDICTS = {"A": (True, True, True), "C": (True, False, True), "N": (False, True, True), "M": (False, False, True),
                "R": (False, False, False)}

    def assert_split_verdict(self, chunks, batches, target, verdict, system):
        accepted, exact, counted = self.VERDICTS[verdict]
        self.assert_split_recovery(chunks, batches, target, accepted, system, exact=exact, counted=counted)

    def assert_split_recovery(self, chunks, batches, target, accepted, system, *, exact=None, counted=None):
        from fastapi import HTTPException
        from routers import script

        self.params.model_system = system
        analysis = list(pq.iter_chunk_quote_analyses(chunks))[target]
        report = worker.validate_segment_for_params(chunks[target], batches[target], self.params, analysis)
        with self.subTest(path="live"):
            self.assertEqual(report["passed"], accepted, report["findings"])
        records = [{"text": text} for text in chunks]
        plan = worker.NATIVE_AUTO_QUOTE_PLAN
        spec = dict(chunk_digests=worker.get_segment_chunk_digests(records), params=vars(self.params),
                    **worker.get_saved_plan_fields(plan, params=self.params))
        labels = [d[1] for d in worker.get_step1_quote_decisions(chunks, self.params)]
        for done in range(1, len(batches) + 1):
            saved = sum(batches[:done], [])
            options = dict(segment_controls=self.params, quote_resolutions=labels[:done],
                           resolutions=[label or "clean" for label in labels[:done]],
                           segment_chunk_counts=list(map(len, batches[:done])))
            # The route gives a save without labels the answer of the same save with labels (#3645).
            recovered = done <= target or (accepted if counted is None else counted)
            for mode, controls, verdict in (("exact", {}, exact), ("counted", options, counted)):
                expected = done <= target or (accepted if verdict is None else verdict)
                with self.subTest(path=mode, done=done, chunks=chunks, rows=saved, system=system):
                    self.assertEqual(pq.is_completed_prefix_matching(
                        saved, chunks, done, auto_quote_roles=True, model_system=system, **controls), expected)
                checkpoint = dict(stage="segment", chunks_done=done, segmented=saved)
                if controls:
                    checkpoint.update(resolutions=options["resolutions"],
                                      segment_chunk_counts=options["segment_chunk_counts"])
                with self.subTest(path=mode + " recovery", done=done, chunks=chunks, rows=saved, system=system):
                    try:
                        cut = script._get_verified_checkpoint_cut(checkpoint, records, spec, legacy=not controls)
                    except HTTPException as exc:
                        self.assertEqual(exc.status_code, 409)
                        self.assertFalse(recovered)
                    else:
                        self.assertTrue(recovered)
                        self.assertEqual(cut, pq.get_checkpoint_segment_cut(
                            records, done, "segment", quoted_must_be_spoken=True, unquoted_must_be_narrator=True))

    def test_negated_copy_preserves_the_heard_warning(self):
        lead = "I heard but did not copy the warning"
        tail = "which I recalled later."
        chunks = ["“?…", f"!”\n\n{lead} “Lower the grille!” {tail}"]
        for system in (False, True):
            for kind in ("SPOKEN", "NARRATOR"):
                rows = [{"type": "SPOKEN", "text": "!"}, *narrated(lead),
                        {"type": kind, "text": "Lower the grille!"}, *narrated(tail)]
                # Live and resume require speech (#3339).
                self.assert_split_recovery(chunks, [[{"type": "SPOKEN", "text": "?…"}], rows], 1, kind == "SPOKEN", system)
                self.assert_split_recovery(chunks, [narrated("?…"), rows], 0, False, system)

    def test_cut_preserves_caption_recovery_and_refuses_new_written_speech(self):
        for system in (False, True):
            lead = "I filed the caption"
            tail = "which had been embossed on the plate."
            chunks = ['"...', f'?!"\n\n{lead} “Lower the grille!” {tail}']
            first = [{"type": "SPOKEN", "text": "..."}]
            for kind in ("SPOKEN", "NARRATOR"):
                rows = [{"type": "SPOKEN", "text": "?!"}, *narrated(lead),
                        {"type": kind, "text": "Lower the grille!"}, *narrated(tail)]
                self.assert_split_recovery(chunks, [first, rows], 1, kind == "SPOKEN", system)
            lead = "On the glass she wrote"
            tail = "which I could read from inside."
            chunks = ["‘…", f"—’\n\n{lead} “Lower the grille!” {tail}"]
            for keep in (True, False):
                first = [{"type": "SPOKEN", "text": "‘…" if keep else "…"}]
                rows = [{"type": "SPOKEN", "text": "—’" if keep else "—"}, *narrated(lead),
                        {"type": "SPOKEN", "text": "Lower the grille!"}, *narrated(tail)]
                # The literal live gate voices the caption on main. Only SYSTEM
                # opt-in already permits the stripped rows with counts.
                self.assert_split_recovery(chunks, [first, rows], 1, True, system,
                                           exact=keep, counted=keep or system)
            if not system:
                decision = worker.get_step1_quote_decisions(chunks, self.params)[1]
                self.assertEqual("quote_presegmented", decision[1])
                self.assertEqual([{"type": "SPOKEN", "text": "—’"}, *rows[1:]], decision[0])
                straight = [chunks[0], chunks[1].replace("“", '"').replace("”", '"')]
                self.assertEqual((*decision[:2], "auto_quote_roles_agree"),
                                 worker.get_step1_quote_decisions(straight, self.params)[1])
                self.assert_split_recovery(straight, [first, rows], 1, True, False, exact=False, counted=False)

    def assert_cut_marks(self, middle, accepted, system, *, single=True, label="", **saved):
        left, right = ("‘…", "—’") if single else ('"...', '?!"')
        chunks = [left, f"{right}\n\n{label}“找找找…”“…！？”\n\n{left}", right]
        first = [{"type": "SPOKEN", "text": left[1:]}]
        last = [{"type": "SPOKEN", "text": right[:-1]}]
        self.assert_split_recovery(chunks, [first, last + middle + first, last], 1, accepted, system, **saved)

    def test_cut_keeps_the_exact_joined_word_and_pause(self):
        for system in (False, True):
            for single in (False, True):
                for marks in ("…！？", ""):
                    self.assert_cut_marks([{"type": "SPOKEN", "text": "找找找…" + marks}],
                                          bool(marks), system, single=single)

    def test_cut_cannot_supply_an_invented_speaker(self):
        pause = {"type": "SPOKEN", "text": "…！？"}
        word = {"type": "SPOKEN", "text": "找找找…"}
        for system in (False, True):
            self.assert_cut_marks([word, pause], True, system)
            self.assert_cut_marks([dict(word, source_label="Rin"), pause], False, system)
            self.assert_cut_marks([dict(word, source_label="Una"), pause], True, system, label="Una: ")

    def test_split_pause_preserves_printed_speaker_at_its_offset(self):
        chunks = ["The brass dial stuck. 「-", "…」 Nia: “Turn it…?”‘...", "？’ A pin dropped."]
        first = [*narrated("The brass dial stuck."), {"type": "SPOKEN", "text": "-"}]
        last = [{"type": "SPOKEN", "text": "？’"}, *narrated("A pin dropped.")]
        for system in (False, True):
            for label in ("Nia:", "NIA", "Nia", "Bea", "Rin"):
                turn = {"type": "SPOKEN", "text": "Turn it…?", "source_label": label}
                middle = [{"type": "SPOKEN", "text": "…"}, turn, {"type": "SPOKEN", "text": "‘..."}]
                accepted = label not in ("Bea", "Rin")
                with self.subTest(system=system, label=label):
                    self.assert_split_recovery(chunks, [first, middle, last], 1, accepted, system)
                    if accepted:
                        saved, resolutions = self.get_worker_batches(chunks, [first, middle, last], system=system)
                        self.assertEqual(saved[1], middle)
                        self.assertEqual(worker.get_deterministic_named_entry(saved[1][1])["speaker"], "NIA")
                        self.assert_worker_recovery(chunks, saved, resolutions)
            shifted = [{"type": "SPOKEN", "text": "…"}, {"type": "SPOKEN", "text": "Turn"},
                       {"type": "SPOKEN", "text": "it…?", "source_label": "Nia"},
                       {"type": "SPOKEN", "text": "‘..."}]
            self.assert_split_recovery(chunks, [first, shifted, last], 1, False, system)

    def test_complete_single_pause_keeps_its_dash_inside_worded_speech(self):
        chunks = ["“Come…!”", "‘…—’ “Here.”"]
        for system in (False, True):
            for pause in ("‘…—’", "‘…’", "‘…–’", "‘…’—"):
                batches = [[{"type": "SPOKEN", "text": "Come…!"}], [{"type": "SPOKEN", "text": pause + " Here."}]]
                with self.subTest(system=system, pause=pause):
                    accepted = pause == "‘…—’"
                    self.assert_split_recovery(chunks, batches, 1, accepted, system)
                    if accepted:
                        saved, resolutions = self.get_worker_batches(chunks, batches, system=system)
                        self.assertEqual(saved, batches)
                        self.assert_worker_recovery(chunks, saved, resolutions)

    def test_counted_cut_requires_the_original_pause_order(self):
        for system in (False, True):
            for marks in ("…！？", "！？…", "…？！"):
                rows = [{"type": "SPOKEN", "text": t} for t in ("找找找…", marks)]
                self.assert_cut_marks(rows, marks == "…！？", system)

    def test_opposite_guillemets_narrate_the_copied_label(self):
        # #3355. The label is written text, whichever way its marks point.
        lead = "Tess heard the gate swing and copied the label"
        tail = "that covered the switch."
        chunks = ["«...", f"！»\n\n{lead} »Lock the windows!« {tail}"]
        analysis = list(pq.iter_chunk_quote_analyses(chunks))[1]
        for kind in ("SPOKEN", "NARRATOR"):
            rows = [{"type": "SPOKEN", "text": "！"}, *narrated(lead),
                    {"type": kind, "text": "Lock the windows!"}, *narrated(tail)]
            self.assertEqual(worker.validate_segment_for_params(chunks[1], rows, self.params, analysis)["passed"],
                             kind == "NARRATOR")

    def test_correct_source_label_resumes(self):
        # #3356: exact recovery reads the source-backed label too.
        rows = [{"type": "SPOKEN", "text": "找找找…", "source_label": "Una"},
                {"type": "SPOKEN", "text": "…！？"}]
        for system in (False, True):
            self.assert_cut_marks(rows, True, system, single=False, label="Una: ")

    def test_opted_in_system_pause_passes_live_and_saved(self):
        # #3357. Live refused a SYSTEM row that is only a pause, and both saved checks accepted it.
        word = spoken("找找找…")
        for single in (False, True):
            for marks in ("…！？", "“…！？”"):
                pause = {"type": "SYSTEM", "text": marks}
                self.assert_cut_marks([word, pause], True, True, single=single)
                for rows in ([word, *narrated(marks)], [pause, word], [word, pause, pause]):
                    self.assert_cut_marks(rows, False, True, single=single)
        # The row must have the marks of its own turn.
        for marks in ("…", "！？…", "…！", "…！？！", "“！？…”"):
            self.assert_cut_marks([word, {"type": "SYSTEM", "text": marks}], False, True, single=False)

    def test_system_pause_has_its_place_between_other_turns(self):
        # #3357 without a cut, beside worded SYSTEM and spoken rows.
        lead, tag = narrated("Tom looked over."), narrated("he said.")
        message, pause = {"type": "SYSTEM", "text": "Level up!"}, {"type": "SYSTEM", "text": "…?"}
        for gap in ("", " "):
            chunk = f"Tom looked over. “Level up!”{gap}“…?” he said."
            for row in (pause, spoken("…?")):
                self.assert_pause_reply(chunk, [*lead, message, row, *tag], True)
            self.assert_pause_reply(chunk, [*lead, message, *narrated("…?"), *tag], False)
            self.assert_pause_reply(chunk, [*lead, message, *tag], False)
            chunk = f"Tom looked over. “…!”{gap}“…?”{gap}“Go on…” he said."
            for first in ("SYSTEM", "SPOKEN"):
                for second in ("SYSTEM", "SPOKEN"):
                    rows = [{"type": first, "text": "…!"}, {"type": second, "text": "…?"}, spoken("Go on…")]
                    self.assert_pause_reply(chunk, [*lead, *rows, *tag], True)
                    self.assert_pause_reply(chunk, [*lead, rows[1], rows[0], rows[2], *tag], False)
                    self.assert_pause_reply(chunk, [*lead, rows[0], rows[2], *tag], False)
            # One row can hold several pauses, also with a dropped sign, and one quotation several ellipses.
            chunk = f"Tom looked over. “…”{gap}“…!”{gap}“…! …”{gap}“…?” he said."
            for rows in ((spoken("… …! …! …"), pause), (spoken("… … … …"), pause), (spoken("… …!"), spoken("…! …"), pause),
                         ({"type": "SYSTEM", "text": "… …!"}, {"type": "SYSTEM", "text": "…! … …?"})):
                self.assert_pause_reply(chunk, [*lead, *rows, *tag], True, exact=rows[0]["text"] != "… … … …")
            self.assert_pause_reply(f"Tom looked over. “Wait…”{gap}“…!”{gap}“…?” he said.",
                                    [*lead, spoken("Wait… …!"), pause, *tag], True)
            self.assert_pause_reply(chunk, [*lead, spoken("… …!"), pause, spoken("…! …"), *tag], False)
            for first, second in (("…", "?…"), ("...", "...")):
                chunk = f"Tom looked over. “{first}”{gap}“{second}”{gap}“…?” he said."
                for kind in ("SYSTEM", "SPOKEN"):
                    self.assert_pause_reply(chunk, [*lead, {"type": kind, "text": f"{first} {second}"}, pause, *tag], True)
            # Narration between the pauses is not one of them.
            for text in ("…", "… …"):
                self.assert_pause_reply(
                    f"Tom looked over. “…!”{gap}{text}{gap}“…?”{gap}“…” he said.",
                    [*lead, {"type": "SYSTEM", "text": "…!"}, *narrated(text), pause, {"type": "SYSTEM", "text": "…"}, *tag],
                    True)
            # A quotation of other marks is a turn too.
            for text in ("?!", "—"):
                self.assert_pause_reply(f"Tom looked over. “Wait…”{gap}“{text}” he said.",
                                        [*lead, spoken("Wait…"), {"type": "SYSTEM", "text": text}, *tag], True)
        # The pause that a worded row holds, or the narrator's own, is not this row's.
        self.assert_pause_reply("Tom looked over. “…?” “Go on.” “Level up!”“…?” he said.",
                                [*lead, spoken("…? Go on."), message, pause, *tag], True)
        self.assert_pause_reply("Tom looked over. …? “…?” he said.", [*lead, *narrated("…?"), pause, *tag], True)

    def test_system_pause_after_carried_speech_passes_in_order(self):
        # #3357 behind speech that the chunk before this one opened, which has no pause check of its own.
        opening, tag = [*narrated("Tom said,"), spoken("Wait")], narrated("he said.")
        shout, ask = ({"type": "SYSTEM", "text": text} for text in ("…!", "…?"))
        for gap in ("", " "):
            chunks = ["Tom said, “Wait", f"for now.”\n\n“…!”{gap}“…?” he said."]
            for pauses, accepted in (([shout, ask], True), ([shout, spoken("…?")], True), ([ask, shout], False),
                                     ([ask], False)):
                self.assert_split_recovery(chunks, [opening, [spoken("for now."), *pauses, *tag]], 1, accepted, True)
        # Narration cannot hold a pause. Without the space, every path refused it already.
        chunks[1] = "for now.”\n\n“…!”“…?” he said."
        for pauses in ([shout, *narrated("…?")], [*narrated("…!"), ask]):
            self.assert_split_recovery(chunks, [opening, [spoken("for now."), *pauses, *tag]], 1, False, True)
        # The row cannot have a pause that is printed behind the next words.
        chunks[1] = "for now.”\n\nShe sighed. “…?” he said."
        for rows, accepted in (([*narrated("She sighed."), ask], True), ([ask, *narrated("She sighed.")], False)):
            self.assert_split_recovery(chunks, [opening, [spoken("for now."), *rows, *tag]], 1, accepted, True)
        # A quoted name in narration behind the carried speech.
        chunks[1] = "for now.”\n\nShe read “The Old Grey Mare” to me. “Wait…”“…?” he said."
        rows = [spoken("for now."), *narrated("She read “The Old Grey Mare” to me."), spoken("Wait…")]
        self.assert_split_recovery(chunks, [opening, [*rows, ask, *tag]], 1, True, True)

    def test_text_finding_names_the_system_row_with_the_wrong_pause(self):
        # #3357. The rows before it are taken out of the comparison, so their number must not shift the finding.
        lead, tag = narrated("Tom looked over."), narrated("he said.")
        pauses = [{"type": "SYSTEM", "text": text} for text in ("…!", "…?")]
        for chunk, rows, entry in (
                ("“…!” “…?” he said.", [*pauses[::-1], *tag], 2),
                ("“…!” he said. “…?”", [pauses[1], *tag, spoken("…!")], 2),
                ("“…!” [Alpha] he said.", [pauses[0], {"type": "SYSTEM", "text": "[alpha]"}, *tag], 3),
                # The first check names the row before it, because that row keeps its marks.
                ("“!…” “…!”", [{"type": "SYSTEM", "text": "“!…”"}, {"type": "SYSTEM", "text": "?…"}], 3)):
            chunk = "Tom looked over. " + chunk
            analysis = next(pq.iter_chunk_quote_analyses([chunk]))
            self.params.model_system = True
            report = worker.validate_segment_for_params(chunk, [*lead, *rows], self.params, analysis)
            with self.subTest(chunk=chunk, rows=rows):
                self.assertFalse(report["passed"])
                self.assertEqual([entry], [finding["entry_number"] for finding in report["findings"]
                                           if finding["code"] == "segment_text_mismatch"])

    def test_reply_without_words_is_refused_by_its_row(self):
        # #3357. The second text check has no row left to name, so the finding has the row of the first check.
        self.params.model_system = True
        labelled = {**spoken("…?"), "source_label": "Una"}
        for chunk, rows, entry in (("Una: “…?” “……”", [labelled, {"type": "SYSTEM", "text": "……"}], 2),
                                   ("Una: “…?” “……”", [labelled, {"type": "SYSTEM", "text": "“……”"}], 2),
                                   ("“…?” »", [{"type": "SYSTEM", "text": "…?"}], 1),
                                   ("“…?” »", [{"type": "SYSTEM", "text": "“…?”"}], 1)):
            analysis = next(pq.iter_chunk_quote_analyses([chunk]))
            with self.subTest(chunk=chunk, rows=rows):
                report = worker.validate_segment_for_params(chunk, rows, self.params, analysis)
                self.assertFalse(report["passed"])
                self.assertEqual([("segment_text_mismatch", entry)],
                                 [(finding["code"], finding["entry_number"]) for finding in report["findings"]])
        self.assert_pause_reply("“…?” “……”", [{"type": "SYSTEM", "text": text} for text in ("…?", "……")], True)

    def test_system_pause_with_its_marks_does_not_hide_a_lost_turn(self):
        # #3357. The mask for the marks of the SYSTEM row also hid marks of the next pause.
        def system(text):
            return {"type": "SYSTEM", "text": text}

        lead, tag = narrated("Tom looked over."), narrated("he said.")
        chunk = "Tom looked over. “…?” “…!” “Go on.”"
        ask, shout, words = system("“…?”"), system("“…!”"), spoken("Go on.")
        for rows, entry in (([ask, spoken("…!")], None), ([spoken("…?"), shout], None), ([ask, shout], None),
                            ([ask], 3), ([shout], 2), ([shout, spoken("…?")], 2), ([spoken("…!"), ask], 2)):
            self.assert_pause_reply(chunk, [*lead, *rows, words], entry is None, entry=entry)
        # The evidence shows the row as the model wrote it.
        analysis = next(pq.iter_chunk_quote_analyses([chunk]))
        report = worker.validate_segment_for_params(chunk, [*lead, ask, words], self.params, analysis)
        self.assertEqual(["quote_region_misclassified"], [finding["code"] for finding in report["findings"]])
        self.assertEqual(3, report["rejection_evidence"][0]["entry_number"])
        # A stray closing mark in the chunk does not hide it either.
        chunk = "Tom looked over. “…!” “…—” “Go on.” Quest: 3 ”"
        for rows, accepted in (([shout, spoken("…—")], True), ([shout], False), ([system("“…—”"), spoken("…!")], False)):
            self.assert_pause_reply(chunk, [*lead, *rows, words, system("Quest: 3 ”")], accepted)
        # The row can keep half a pair at the start of a chunk.
        before = ("Tom said, “…?", [*narrated("Tom said,"), spoken("…?")])
        chunk = "!” “……” “Go on.” he said."
        for half in (system("!”"), spoken("!")):
            self.assert_pause_reply(chunk, [half, system("“……”"), words, *tag], True, before=before)
            self.assert_pause_reply(chunk, [half, words, *tag], False, before=before, exact=half["type"] == "SYSTEM")
        # Neighbours that the pause check cannot place by their marks alone still pass.
        # Worded SYSTEM rows drop outer quotation marks per the SYSTEM prompt (#4777).
        for chunk, rows in (
                ("Tom looked over. “……” “…??!” “…!” “…?!” “Go on.” he said.",
                 [system("“……”"), spoken("…??!"), shout, spoken("…?!"), words]),
                ("Tom looked over. “…?” “Go on.” “…!” he said.", [ask, system("Go on."), system("…!")]),
                ("Tom looked over. “…!” — ‘?…’ “Go on.” he said.", [shout, *narrated("—"), spoken("?…"), system("Go on.")]),
                ("Tom looked over. “…”“…” “Go on.” he said.", [system("“…”“…”"), words]),
                ("Tom looked over. “...” “Halt……” “!…” he said.", [system("“...”"), system("Halt……"), system("“!…”")])):
            self.assert_pause_reply(chunk, [*lead, *rows, *tag], True)
        # A pause of two `。` or `・` is an ellipsis too.
        level = system("Level up.")
        for dots in ("。。", "・・"):
            chunk = f"Tom looked over. “{dots}” “…?” “Level up.”"
            for rows, accepted in (([system(f"“{dots}”"), spoken("…?")], True), ([spoken(dots), ask], True),
                                   ([system(f"“{dots}”")], False), ([ask], False), ([ask, spoken(dots)], False)):
                self.assert_pause_reply(chunk, [*lead, *rows, level], accepted)
            self.assert_pause_reply(f"Tom looked over. “{dots}” “Level up.”", [*lead, system(f"“{dots}”"), level], True)
            chunk = f"Tom looked over. “{dots}” “…” “……” “Level up.”"
            for first, second in (("…", "……"), ("……", "…")):
                rows = [*lead, system(f"“{dots}”"), spoken(first), spoken(second), level]
                self.assert_pause_reply(chunk, rows, first == "…")
            # The same dots behind a word are not the lost pause.
            chunk = f"Tom looked over. “Wait{dots}” “…?” “…!” “Go on.”"
            for rows, accepted in (([spoken("…?"), shout], True), ([shout], False)):
                self.assert_pause_reply(chunk, [*lead, spoken(f"Wait{dots}"), *rows, words], accepted)
        # A reply that another check refuses gets no finding from this one.
        analysis = next(pq.iter_chunk_quote_analyses(["“Ready!” “…—”"]))
        report = worker.validate_segment_for_params("“Ready!” “…—”", [system("“…—”")], self.params, analysis)
        self.assertNotIn("quote_region_misclassified", [finding["code"] for finding in report["findings"]])

    def test_exact_ellipsis_does_not_displace_the_next_required_pause(self):
        # A three-sign turn is outside the required pause list. When the row
        # preserves it exactly, its ellipsis cannot spend the next turn.
        chunk = "“…??!” “…!” “……?” “Go on.”"
        notice = {"type": "SYSTEM", "text": "“……?”"}
        rows = [spoken("…??!"), spoken("…!"), notice, spoken("Go on.")]
        self.assert_pause_reply(chunk, rows, True)
        self.assert_pause_reply(chunk, [rows[0], *rows[2:]], False)

        # An ordinary marked pause still cannot conceal a dropped turn.
        bad = [spoken("…?"), {"type": "SYSTEM", "text": "“……?”"}, spoken("Go on.")]
        self.assert_pause_reply("“…?” “…!” “……?” “Go on.”", bad, False)

    def test_cut_pause_cannot_claim_the_narrators_optional_dots(self):
        before = ('"…', [spoken("…")])
        for gap in ("", " ", "\n\n"):
            chunk = f'…"{gap}…{gap}“…”'
            for system in (False, True):
                self.assert_pause_reply(chunk, [spoken("…"), spoken("…")], True,
                                        exact=False, before=before, system=system)
                self.assert_pause_reply(chunk, [spoken("…"), *narrated("…"), spoken("…")], True,
                                        before=before, system=system)
                self.assert_pause_reply(chunk, [spoken("…")], False, before=before, system=system)

    def test_resume_keeps_the_quote_beside_a_masked_system_row(self):
        for gap, pause in itertools.product(("", " ", "\n\n"), ("…!", "…—")):
            chunk = gap.join(("“…??!”", "“…?”", f"“{pause}”", "“Go on.”"))
            rows = [spoken("…??!"), {"type": "SYSTEM", "text": "“…?”"}, spoken(pause), spoken("Go on.")]
            self.assert_split_recovery([chunk], [rows], 0, True, True)
            rows[2] = {"type": "NARRATOR", "text": pause}
            self.assert_split_recovery([chunk], [rows], 0, False, True)
            if gap:
                unquoted = chunk.replace(f"“{pause}”", pause)
                self.assert_split_recovery([unquoted], [rows], 0, True, True)

    def test_resume_masks_neither_a_pause_nor_the_start_of_the_next_turn(self):
        for gap, pause, final in itertools.product(
                (" ", "\n\n"), ("…!", "…—", "⋯—"), ("¿Listo?", "—Go on.", "…Go on.")):
            rows = [spoken("…??!"), {"type": "SYSTEM", "text": "“…?”"}, spoken(pause), spoken(final)]
            chunk = gap.join(("“…??!”", "“…?”", f"“{pause}”", f"“{final}”"))
            self.assert_split_recovery([chunk], [rows], 0, True, True)
            rows[2] = {"type": "NARRATOR", "text": pause}
            self.assert_split_recovery([chunk], [rows], 0, False, True)
            unquoted = gap.join(("“…??!”", "“…?”", pause, f"“{final}”"))
            self.assert_split_recovery([unquoted], [rows], 0, True, True)

    def test_quoted_pause_keeps_compound_signs_beside_a_masked_system_row(self):
        for gap, pause in itertools.product(("", " ", "\n\n"), ("… —", "…??!")):
            rows = [spoken("…??!"), {"type": "SYSTEM", "text": "“…?”"}, spoken(pause), spoken("Go on.")]
            chunk = gap.join(("“…??!”", "“…?”", f"“{pause}”", "“Go on.”"))
            self.assert_split_recovery([chunk], [rows], 0, True, True)
            rows[2] = {"type": "NARRATOR", "text": pause}
            self.assert_split_recovery([chunk], [rows], 0, False, True)
            if gap:
                unquoted = gap.join(("“…??!”", "“…?”", pause, "“Go on.”"))
                self.assert_split_recovery([unquoted], [rows], 0, True, True)

    def test_long_japanese_dot_runs_keep_their_ellipsis_reading(self):
        for (first, second), system in itertools.product(
                (("・・・", "・・・・"), ("。。。", "。。。。"), ("・・・", "・・・・・・")), (False, True)):
            chunk = f"「{first}」「{second}」「はい。」"
            rows = [spoken("…"), spoken("……"), spoken("はい。")]
            self.assert_pause_reply(chunk, rows, True, exact=False, counted=system, system=system)
            self.assert_pause_reply(chunk, rows[1:], False, system=system)

    def test_two_dot_pause_keeps_the_length_of_the_longer_runs_beside_it(self):
        for short, (first, second), system in itertools.product(
                ("・・", "。。"), (("・・・", "・・・・"), ("。。。", "・・・・・・")), (False, True)):
            reply, options = [spoken("…"), spoken("……")], dict(system=system, exact=False, counted=system)
            for chunk, place in ((f"「{short}」「{first}」「{second}」「はい。」", 0), (f"「{first}」「{short}」「{second}」「はい。」", 1),
                                 (f"「{first}」「{second}」「{short}」「はい。」", 2)):
                for turns, accepted in ((reply, True), (reply[::-1], False)):
                    rows = [*turns[:place], spoken("…"), *turns[place:], spoken("はい。")]
                    self.assert_pause_reply(chunk, rows, accepted, **(options if accepted else dict(system=system)))
                self.assert_pause_reply(chunk, [*reply, spoken("はい。")], False, system=system)
            # The two dots can also be in another part of the chunk.
            chunk = f"「{first}」「{second}」「はい。」「{short}」「いいえ。」"
            tail = [spoken("はい。"), spoken(short), spoken("いいえ。")]
            self.assert_pause_reply(chunk, [*reply, *tail], True, **options)
            self.assert_pause_reply(chunk, [reply[1], *tail], False, system=system)

    def test_printed_one_dot_leaders_cannot_hide_a_lost_turn(self):
        for dots, system in itertools.product(("\u2024\u2024", "\u2024\u2024\u2024"), (False, True)):
            chunk = f"“{dots}” “…?” “Go on.”"
            self.assert_pause_reply(chunk, [spoken(dots), spoken("…?"), spoken("Go on.")], True, system=system)
            self.assert_pause_reply(chunk, [spoken("…"), spoken("Go on.")], False, system=system)

    def test_dropped_ellipsis_before_japanese_or_leader_pause_passes_with_system(self):
        for dots, reply in (("・・・", "…"), ("・・・・", "……"), ("。。。", "…"), ("。。。。", "……")):
            chunk = f"“Wait…” “{dots}” “Go on.”"
            self.assert_pause_reply(chunk, [spoken("Wait"), spoken(reply), spoken("Go on.")], True,
                                    exact=False, counted=True, system=True)
            # Also when a two-dot pause elsewhere in the chunk forces the one-dot-leader second reading.
            with_short = f"{chunk} “・・” “Yes.”"
            tail = [spoken("Go on."), spoken("・・"), spoken("Yes.")]
            self.assert_pause_reply(with_short, [spoken("Wait"), spoken(reply), *tail], True,
                                    exact=False, counted=True, system=True)
        # Two printed one dot leaders are one ellipsis, not two full stops.
        self.assert_pause_reply("“Wait…” “・・・” “\u2024\u2024” “Go on.”", list(map(spoken, ("Wait", "…", "…", "Go on."))), True,
                                exact=False, counted=True, system=True)
        self.assert_pause_reply("“Wait.” “・・・” “\u2024\u2024” “Go on.”", list(map(spoken, ("Wait", ". …", "…", "Go on."))), False,
                                system=True)
        # Moving a dropped full stop into a pause stays refused.
        self.assert_pause_reply("“Wait.” “・・・・” “Go on.” “・・” “Yes.”",
                                [spoken("Wait"), spoken(". ……"), spoken("Go on."), spoken("・・"), spoken("Yes.")],
                                False, system=True)

    def test_two_dot_respell_survives_literal_longer_japanese_dots_elsewhere(self):
        for short, literal, system in itertools.product(("・・", "。。"), ("・・・", "・・・・", "。。。"), (False, True)):
            options = dict(system=system, exact=False, counted=system)
            self.assert_pause_reply(
                f"「{short}」「・・・」「はい。」 彼は{literal}と言った。",
                [spoken("…"), spoken("……"), spoken("はい。"), *narrated(f"彼は{literal}と言った。")],
                True, **options)
            self.assert_pause_reply(
                f"「{short}」「・・・」「はい。」「{literal}」「いいえ。」",
                [spoken("…"), spoken("……"), spoken("はい。"), spoken(literal), spoken("いいえ。")],
                True, **options)
            self.assert_pause_reply(
                f"“{short}” “…？” he said{literal}",
                [spoken("⋯"), spoken("……？"), *narrated(f"he said{literal}")],
                True, **options)
            # Negative control: swapping longer runs beside a literal two-dot turn stays refused.
            self.assert_pause_reply(
                f"「{short}」「・・・」「・・・・」「はい。」",
                [spoken(short), spoken("……"), spoken("…"), spoken("はい。")],
                False, system=system)

    def test_masked_system_row_still_refuses_narrated_two_dot_and_leader_pauses(self):
        for gap, pause, final in itertools.product(
                ("", " ", "\n\n"), ("・・", "。。", "・・ —", "\u2024\u2024", "\u2024\u2024\u2024"),
                ("Go on.", "¿Listo?", "…Go on.")):
            rows = [spoken("…??!"), {"type": "SYSTEM", "text": "“…?”"}, spoken(pause), spoken(final)]
            chunk = gap.join(("“…??!”", "“…?”", f"“{pause}”", f"“{final}”"))
            self.assert_split_recovery([chunk], [rows], 0, True, True)
            rows[2] = {"type": "NARRATOR", "text": pause}
            self.assert_split_recovery([chunk], [rows], 0, False, True)
            if gap:
                unquoted = gap.join(("“…??!”", "“…?”", pause, f"“{final}”"))
                self.assert_split_recovery([unquoted], [rows], 0, True, True)

    def test_two_dot_turn_is_not_the_dropped_ellipsis_of_the_words_before_it(self):
        for gap, dots, last in itertools.product(("", " ", "\n\n"), ("・・", "。。", "..."), ("Go on.", "はい。")):
            chunk = gap.join(("“Wait…”", f"“{dots}”", f"“{last}”"))
            options = dict(exact=False, counted=True)
            self.assert_pause_reply(chunk, [spoken("Wait"), spoken("…"), spoken(last)], True, **options)
            self.assert_pause_reply(chunk, [spoken("Wait…"), spoken(dots), spoken(last)], True)
            # A second ellipsis, or a lost turn, still shows.
            for rows in ([spoken("Wait"), spoken("… …"), spoken(last)], [spoken("Wait"), spoken(last)]):
                self.assert_pause_reply(chunk, rows, False)
            chunk = gap.join(("“Wait…”", "“…”", f"“{dots}”", f"“{last}”"))
            self.assert_pause_reply(chunk, [spoken("Wait"), spoken("…"), spoken("…"), spoken(last)], True, **options)
            self.assert_pause_reply(chunk, [spoken("Wait"), spoken("… …"), spoken("…"), spoken(last)], False)
            chunk = gap.join(("“Wait…”", "“\u2024\u2024”", "“…”", f"“{last}”"))
            self.assert_pause_reply(chunk, [spoken("Wait"), spoken("… …"), spoken("…"), spoken(last)], False)
            # The two dots do not cover a moved full stop.
            self.assert_pause_reply(gap.join(("“Wait.”", f"“{dots}”", f"“{last}”")),
                                    [spoken("Wait"), spoken(". …"), spoken(last)], False)

    def test_dropped_ellipsis_of_the_words_before_it_is_not_taken_from_a_compound_pause(self):
        for gap in ("", " ", "\n\n"):
            for turns, rows, last in (
                    (("…??!", "…??!"), [{"type": "SYSTEM", "text": "“…??!”"}, spoken("…??!")], "…Go on"),
                    (("?…", "。。", "…??!"), [spoken("?…"), {"type": "SYSTEM", "text": "“。。”"}, spoken("…??!")], "Go on")):
                chunk = gap.join(f"“{turn}”" for turn in ("Wait…", *turns, "…Go on."))
                self.assert_pause_reply(chunk, [spoken("Wait"), *rows, spoken(last)], True, exact=True, counted=True)
                self.assert_pause_reply(chunk, [spoken("Wait"), *rows[:-1], spoken(last)], False)

    def test_system_row_cannot_stand_in_for_a_lost_compound_pause(self):
        for gap, pause in itertools.product(("", " ", "\n\n"), ("… —", "・・ —", "…??!")):
            notice, last = {"type": "SYSTEM", "text": f"“{pause}”"}, spoken("Go on.")
            chunk = gap.join((f"“{pause}”", f"“{pause}”", "“Go on.”"))
            # #4777: exact resume places marked wordless SYSTEM turns in order too.
            self.assert_pause_reply(chunk, [notice, spoken(pause), last], True, exact=True, counted=True)
            self.assert_pause_reply(chunk, [notice, last], False)
            # Also when the other pauses are at another place in the text.
            chunk = gap.join(("“…”", "“Yes.”", chunk))
            self.assert_pause_reply(chunk, [spoken("…"), spoken("Yes."), notice, spoken(pause), last], True)
            self.assert_pause_reply(chunk, [spoken("…"), spoken("Yes."), notice, last], False)
            chunk = gap.join((f"“{pause}”", f"“{pause}”", "“Yes.”", "“…”", "“Go on.”"))
            self.assert_pause_reply(chunk, [notice, spoken("Yes."), spoken("…"), last], False)
            # One row can join two turns that are not on the pause list (#4777 moved `．．` and `…??!` onto it).
            chunk = gap.join((f"“{pause}”", "“・・ —”", "“… —”", "“Go on.”"))
            self.assert_pause_reply(chunk, [notice, spoken("・・ —… —"), last], True, exact=not gap, counted=True)
            # A turn without an ellipsis at the same place does not hide them.
            chunk = gap.join(("“—”", f"“{pause}”", f"“{pause}”", "“Go on.”"))
            self.assert_pause_reply(chunk, [{"type": "SYSTEM", "text": "“—”"}, spoken(pause), last], False)
            if gap == "\n\n":
                # The narrator's own dots stay narration.
                chunk = gap.join((f"“{pause}”", pause, "“Go on.”"))
                self.assert_pause_reply(chunk, [notice, *narrated(pause), last], True)

        # A turn that is not on the list can come before the listed ones.
        rows = [{"type": "SYSTEM", "text": "“．．”"}, *map(spoken, ("…Go on.", "。。", "・・", "Wait…"))]
        self.assert_pause_reply("“．．”\n\n“…Go on.”\n\n“。。”\n\n“・・”\n\n“Wait…”", rows, True)

    def test_narrated_compound_pause_beside_a_system_row_is_refused(self):
        ask, last = {"type": "SYSTEM", "text": "“…?”"}, spoken("Go on.")
        for gap, pause in itertools.product(("", " ", "\n\n"), ("… —", "・・ —", "…")):
            chunk = gap.join(("“…?”", f"“{pause}”", "“…??!”", "“Go on.”"))
            self.assert_pause_reply(chunk, [ask, spoken(pause), spoken("…??!"), last], True)
            rows = [ask, spoken(pause), *narrated("…??!"), last]
            if pause == "…":
                self.assert_split_recovery([chunk], [rows], 0, False, True)
            else:
                # Recovery can keep an old save with this fault, but a new reply cannot have it.
                self.params.model_system = True
                analysis, = pq.iter_chunk_quote_analyses([chunk])
                with self.subTest(chunk=chunk):
                    report = worker.validate_segment_for_params(chunk, rows, self.params, analysis)
                    self.assertFalse(report["passed"])
            if gap:
                chunk = gap.join(("“…?”", f"“{pause}”", "…??!", "“Go on.”"))
                self.assert_split_recovery([chunk], [[ask, spoken(pause), *narrated("…??!"), last]], 0, True, True)
                # The narrator can use single quotes.
                chunk = gap.join(("“…?”", "‘… —’", "“Go on.”"))
                self.assert_pause_reply(chunk, [ask, *narrated("‘… —’"), last], True)
        # But a lost turn in single quotes shows (including on exact resume, #4777).
        notice = {"type": "SYSTEM", "text": "“…—”"}
        self.assert_pause_reply("“…—” ‘… —’ “Go on.”", [notice, last], False)
        self.assert_pause_reply("“…—”‘ ?! ’‘…’“Wait.”", [spoken("…—"), spoken("?!"), spoken("Wait.")], False, system=False)
        late = {"type": "SYSTEM", "text": "“?…”"}
        for gap, pause in itertools.product(("", " ", "\n\n"), ("・・", "。。", "…")):
            tail = [spoken(pause), late, spoken("…"), last]
            chunk = gap.join(("“…??!”", f"“{pause}”", "“?…”", "“…”", "“Go on.”"))
            self.assert_pause_reply(chunk, [spoken("…??!"), *tail], True)
            self.assert_split_recovery([chunk], [[*narrated("…??!"), *tail]], 0, False, True)
            if gap == "\n\n":
                chunk = gap.join(("…??!", f"“{pause}”", "“?…”", "“…”", "“Go on.”"))
                self.assert_split_recovery([chunk], [[*narrated("…??!"), *tail]], 0, True, True)

    def test_joined_pauses_keep_the_signs_of_each_turn(self):
        last = spoken("Go on.")
        for gap, system in itertools.product(("", " ", "\n\n"), (False, True)):
            for first, second in (("…??!", "…"), ("…", "…??!"), ("…??!", "……"), ("…", "……??!"), ("...??!", "...")):
                chunk = gap.join((f"“{first}”", f"“{second}”", "“Go on.”"))
                self.assert_pause_reply(chunk, [spoken(first + " " + second), last], True, system=system)
                # One lost turn, and two turns in the wrong order, still show.
                for row in (first, second, second + " " + first):
                    self.assert_pause_reply(chunk, [spoken(row), last], False, system=system)
                # The first turn cannot be there twice.
                self.assert_pause_reply(chunk, [spoken(first + " " + first), last], False, system=system)

    def test_lost_turn_without_an_ellipsis_beside_a_system_pause_is_refused(self):
        last = spoken("Go on.")
        for gap, pause, turn in itertools.product(("", " ", "\n\n"), ("…", "—", "!"), ("!", "——", "?!")):
            notice = {"type": "SYSTEM", "text": f"“{pause}”"}
            for turns, rows, lost in (
                    ((pause, turn), [notice, spoken(turn)], 1), ((turn, pause), [spoken(turn), notice], 0),
                    ((pause, "…", turn), [notice, spoken("…"), spoken(turn)], 2),
                    ((pause, turn, "Yes."), [notice, spoken(turn), spoken("Yes.")], 1)):
                chunk = gap.join(f"“{text}”" for text in (*turns, "Go on."))
                # #4777: unspaced marked SYSTEM turns before words now pass live, exact, and counted.
                self.assert_pause_reply(chunk, [*rows, last], True, exact=True)
                self.assert_pause_reply(chunk, [*rows[:lost], *rows[lost + 1:], last], False)
                if lost == 1 and pause != "…":
                    self.assert_pause_reply(chunk, [notice, *narrated(turn), *rows[2:], last], False)
            # With a row for each turn, a reply can still drop a sign beside an ellipsis or print the ellipsis shorter.
            # An empty pair is no turn.
            for shown, empty in itertools.product(("……", "…?", "… —"), ("", "“”", "“ ”")):
                chunk = " ".join(filter(None, ("“…??!”", f"“{shown}”", f"“{turn}”", empty, "“Go on.”")))
                rows = [{"type": "SYSTEM", "text": "“…??!”"}, spoken("…"), spoken(turn), last]
                self.assert_pause_reply(chunk, rows, True, exact=False)
                self.assert_pause_reply(chunk, [*rows[:2], last], False)

    def test_lost_pause_away_from_the_system_pause_is_refused(self):
        last = spoken("Go on.")
        for gap, notice, first, (second, shown) in itertools.product(
                (" ", "\n\n"), ("!", "…", "…??!"), ("… —", "…??!"),
                (("… —", '"… —"'), ("．．", "“．．”"), ("…", '"…"'), ("……", '"……"'))):
            for words in ([], ["Yes."]):
                chunk = gap.join((f"“{notice}”", *(f'"{text}"' for text in words), f"“{first}”", shown, "“Go on.”"))
                lead = [{"type": "SYSTEM", "text": f"“{notice}”"}, *map(spoken, words)]
                for row in (first, second):
                    self.assert_pause_reply(chunk, [*lead, spoken(row), last], False)
                if gap == " " or words:
                    # Two rows, or one row for both turns. An ellipsis can be shorter there.
                    for rows in ((first, second), (f"{first} {second}",), (f"{first} {second.replace('……', '…')}",)):
                        with self.subTest(chunk=chunk, rows=rows):
                            report = worker.validate_segment_for_params(
                                chunk, [*lead, *map(spoken, rows), last], self.params, next(pq.iter_chunk_quote_analyses([chunk])))
                            self.assertTrue(report["passed"], report["findings"])

        # The narrator can have a turn in single quotes outside the pause list, not one in double quotes (#4777).
        for gap in (" ", "\n\n"):
            for shown, accepted in (("‘… —’", True), ("“… —”", False)):
                chunk = gap.join(("“… —”", "“… —”", shown, "“Go on.”"))
                rows = [{"type": "SYSTEM", "text": "“… —”"}, spoken("… —"), *narrated("… —"), last]
                analysis = next(pq.iter_chunk_quote_analyses([chunk]))
                with self.subTest(chunk=chunk):
                    report = worker.validate_segment_for_params(chunk, rows, self.params, analysis)
                    self.assertEqual(accepted, report["passed"], report["findings"])
                self.assert_pause_reply(chunk, [*rows[:2], last], False)
            # One turn in single quotes does not let the narrator have the others.
            chunk = gap.join(("“…??!”", "“… —”", "‘……’", "“Go on.”"))
            rows = [{"type": "SYSTEM", "text": "“…??!”"}, *narrated("… —"), spoken("……"), last]
            self.assert_pause_reply(chunk, rows, False)
            self.assert_pause_reply(chunk, [rows[0], *narrated("…", "……"), last], False)

    def test_turn_joined_beside_a_system_pause_is_not_lost(self):
        last, options = spoken("Go on."), dict(counted=True)
        for gap, pause in itertools.product((" ", "\n\n"), ("…??!", "!")):
            notice = {"type": "SYSTEM", "text": f"“{pause}”"}
            for first, second, printed in (("!", "——", "! ––"), ("?!", "…", "?! …"), ("！", "… —", "! … —"),
                                           ("——", "⋯", "—— …"), ("!", "・・・", "! …"), ("!", "…", "! ⋯")):
                chunk = gap.join(f"“{text}”" for text in (pause, first, second, "Go on."))
                self.assert_pause_reply(chunk, [notice, spoken(printed), last], True,
                                        exact=printed == f"{first} {second}", **options)
                self.assert_pause_reply(chunk, [notice, spoken(second), last], False)
            for turn in ("——", "?!"):
                chunk = gap.join((f"“{pause}”", f"“{turn}”", "“… Go on.”"))
                self.assert_pause_reply(chunk, [notice, spoken(f"{turn} … Go on.")], True, exact=True, **options)
                self.assert_pause_reply(chunk, [notice, spoken("… Go on.")], False)
                chunk = gap.join(("“Yes!”", f"“{turn}”", f"“{pause}”", "“Go on.”"))
                self.assert_pause_reply(chunk, [spoken("Yes!"), notice, last], False)
        self.assert_pause_reply("“Yes!” “!” “!” “Go on.”", [spoken("Yes! !"), sign := {"type": "SYSTEM", "text": "“!”"}, last],
                                True, exact=True, **options)
        self.assert_pause_reply("“Yes!” “!” “!” “Go on.”", [spoken("Yes!"), sign, last], False)

    def test_lost_cut_half_beside_a_system_pause_is_refused(self):
        lead = [*narrated("He nodded."), spoken("…")]
        for gap, half in itertools.product((" ", "\n\n"), ("??!", " —", "…")):
            for pause, turn in (("…??!", "!"), ("…", "!"), ("——", "!"), ("…??!", "…??!")):
                chunk = half + "”" + gap + gap.join(f"“{text}”" for text in (pause, turn, "Go on."))
                chunks = ["He nodded. “…", chunk]
                notice = {"type": "SYSTEM", "text": f"“{pause}”"}
                rows = [spoken(half.strip()), notice, spoken(turn), spoken("Go on.")]
                self.assert_pause_reply(chunk, rows[1:], False, before=(chunks[0], lead))
                if half == "…":
                    # The reply with the half stays resumable.
                    self.assertTrue(pq.is_completed_prefix_matching(
                        [*lead, *rows], chunks, 2, auto_quote_roles=True, model_system=True))

        # Dots that a cut divides are no ellipsis on either side.
        for dot, gap in itertools.product("․．", ("", " ", "\n\n")):
            chunk = dot + "”" + gap + gap.join(("“…??!”", "“…??!”", "“Go on.”"))
            rows = [{"type": "SYSTEM", "text": "“…??!”"}, spoken("…??!"), spoken("Go on.")]
            self.assert_pause_reply(chunk, rows, False, before=("He nodded. “" + dot, [lead[0], spoken(dot)]))
        # The narrator cannot have the half, also beside a turn in single quotes.
        rows = [*narrated("??!"), {"type": "SYSTEM", "text": "‘…??!’"}, spoken("・・"), spoken("…Go on.")]
        self.assert_pause_reply("??!”‘…??!’“・・”“…Go on.”", rows, False, before=("He nodded. “…", lead))
        # The half counts at the start of the chunk only, not beside the later SYSTEM pause.
        # #4777: exact resume now accepts marked wordless SYSTEM pauses before another pause too.
        chunk = " —” “… —” “Wait.” “・・” “……” “Yes.”"
        rows = [spoken("—"), spoken("… —"), spoken("Wait."), {"type": "SYSTEM", "text": "“・・”"}, spoken("……"), spoken("Yes.")]
        self.assert_pause_reply(chunk, rows, True, before=("He nodded. “…", lead))
        self.assert_pause_reply(chunk, rows[1:], False, before=("He nodded. “…", lead))

    def test_dropped_ellipsis_before_a_pause_and_a_system_pause_passes(self):
        last = spoken("Go on.")
        for gap, pause, notice in itertools.product((" ", "\n\n"), ("…!", "…"), ("・・?", "…")):
            chunk = gap.join(f"“{text}”" for text in ("Wait…", pause, notice, "Go on."))
            system = {"type": "SYSTEM", "text": f"“{notice}”"}
            self.assert_pause_reply(chunk, [spoken("Wait"), spoken(pause), system, last], True)
            for rows in ([], narrated(pause)):
                self.assert_pause_reply(chunk, [spoken("Wait"), *rows, system, last], False)
        # Only the words before can drop an ellipsis. The narrator cannot take the pause of a later turn.
        for gap in (" ", "\n\n"):
            chunk = gap.join(f"“{text}”" for text in ("…??!", "…??!", "…—", "…—", "Go on."))
            rows = [{"type": "SYSTEM", "text": "“…??!”"}, spoken("…??!"), spoken("…—"), spoken("…—"), last]
            self.assert_pause_reply(chunk, rows, True)
            self.assert_pause_reply(chunk, [*rows[:2], *narrated("…—"), *rows[3:]], False)

    def test_joined_pause_keeps_its_literal_inner_spacing(self):
        tag = narrated("he said.")
        for gap in (" ", "\n\n"):
            for system in (False, True):
                self.assert_pause_reply(f"“… …”{gap}“…” he said.", [spoken("… ……"), *tag], True,
                                        exact=False, counted=system, system=system)
                self.assert_pause_reply(f"“……”{gap}“…” he said.", [spoken("… ……"), *tag], False, system=system)
                for changed, accepted in (("…??! …!", True), ("…?! …!", True), ("…! …!", False)):
                    self.assert_pause_reply(f"“…??!”{gap}“…!” he said.", [spoken(changed), *tag], accepted,
                                            exact=changed == "…??! …!", counted=changed == "…??! …!" or accepted and system,
                                            system=system)
                chunk = f"Tom waited. “…??!”{gap}“…!”{gap}“…?” “Go on.”"
                lead, tail = narrated("Tom waited."), [spoken("…?"), spoken("Go on.")]
                self.assert_pause_reply(chunk, [*lead, spoken("…??! …!"), *tail], True, system=system)
                self.assert_pause_reply(chunk, [*lead, spoken("…! …!"), *tail], False, system=system)
                one_sign = chunk.replace("…??!", "…?!")
                self.assert_pause_reply(one_sign, [*lead, spoken("…! …!"), *tail], True,
                                        exact=False, counted=system, system=system)

    def test_two_dot_turn_can_change_ellipsis_glyph_without_borrowing_length(self):
        tag = narrated("he said.")
        for system in (False, True):
            self.assert_pause_reply("“・・” “…？” he said.", [spoken("⋯"), spoken("……？"), *tag], True,
                                    exact=False, counted=system, system=system)

    def test_short_pause_cannot_spend_an_earlier_literal_ellipsis(self):
        previous = spoken("…??!")
        notice = {"type": "SYSTEM", "text": "“…—”"}
        for dots in ("。。", "・・"):
            chunk = f"“…??!” “…—” “{dots}” he said."
            tag = narrated("he said.")
            self.assert_pause_reply(chunk, [previous, notice, spoken(dots), *tag], True)
            self.assert_pause_reply(chunk, [previous, notice, *tag], False)

    def test_two_dot_pause_cannot_hide_a_swap_of_the_turns_before_it(self):
        # #3359. `…??!` is outside the required pauses, so its ellipsis has to leave the order check of the others.
        first, second, ask, tag = spoken("—…"), spoken("………"), spoken("…??!"), narrated("he said.")
        for dots in ("。。", "・・", "..."):
            chunk = f"“—…”\n\n“………”\n\n“…??!”\n\n“{dots}” he said."
            for last in (spoken(dots), {"type": "SYSTEM", "text": dots}, {"type": "SYSTEM", "text": f"“{dots}”"}):
                for system in (True, False) if last["type"] == "SPOKEN" else (True,):
                    self.assert_pause_reply(chunk, [first, second, ask, last, *tag], True, system=system)
                    self.assert_pause_reply(chunk, [second, first, ask, last, *tag], False, system=system)
        # A second reading prints the dots as an ellipsis. They do not join the full stop before them.
        for pause in ("・・", "…", "……"):
            self.assert_pause_reply("“Wait?” Then he nodded. 。。 “・・” he said.",
                                    [spoken("Wait?"), *narrated("Then he nodded.", "。。"), spoken(pause), *tag], True,
                                    exact=pause == "・・", system=False, counted=pause == "・・")
        # That reading takes these lost and swapped turns. The one with the printed dots refuses them.
        for turns, replies in ((("…??!", "。。"), (("。。",),)), (("。。?", "。。", "Wait…"), (("。。?", "Wait…"),)),
                               (("・・", "。。", "Wait……"), (("。。", "・・", "Wait……"),))):
            chunk = " ".join(f"“{turn}”" for turn in turns) + " he said."
            for system in (True, False):
                self.assert_pause_reply(chunk, [*map(spoken, turns), *tag], True, system=system)
                for reply in replies:
                    self.assert_pause_reply(chunk, [*map(spoken, reply), *tag], False, system=system)
        lead = narrated("Tom looked over.")
        self.assert_pause_reply("Tom looked over. 。。 “?。。” “。。?” he said.", [*lead, *narrated("。。"), spoken("?。。 。。?"), *tag], True)
        self.assert_pause_reply("Tom looked over. “。。?” “……” he said.", [*lead, spoken("……"), spoken("……"), *tag], False)
        self.assert_pause_reply(
            "“…?” “。。?” “⋯” “Wait…” he said.",
            [{"type": "SYSTEM", "text": "…?"}, spoken("。。?"), {"type": "SYSTEM", "text": "“⋯”"},
             {"type": "SYSTEM", "text": "Wait…"}, *tag], True)
        # The ellipsis of a worded turn beside these turns is not one of theirs.
        for turns in (("Wait…", "…!!!", "…?", "。。"), ("…!!!", "…?", "。。", "…So?")):
            chunk = " ".join(["Tom looked over.", *(f"“{turn}”" for turn in turns), "he said."])
            for system in (True, False):
                self.assert_pause_reply(chunk, [*lead, *map(spoken, turns), *tag], True, system=system)
        # The narrator's own dots can change beside such a turn.
        for system in (True, False):
            for source, line in (("…", "……"), ("—…", "……"), ("…", "......")):
                self.assert_pause_reply(
                    f"Tom looked over. “…!!!” “…?” “。。” {source} he said.",
                    [*lead, *map(spoken, ("…!!!", "…?", "。。")), *narrated(line), *tag], True,
                    exact=False, system=system, counted=system)
        self.assert_pause_reply(
            "“...”\n\n“?。。”\n\n。。\n\n—\n\nhe said.",
            [{"type": "SYSTEM", "text": "..."}, {"type": "SYSTEM", "text": "“?。。”"}, *narrated("…", "—"), *tag], True, exact=False,
            before=("Ann waited.", narrated("Ann waited.")))

    def test_ellipsis_outside_the_required_pauses_keeps_its_own_mark(self):
        # The line without quote marks is not a pause of a speaker, whichever type the reply gives it.
        lead, words = narrated("Tom looked over."), spoken("Go on.")
        ask, notice = spoken("…?"), {"type": "SYSTEM", "text": "“…!”"}
        for line in (*narrated("……"), {"type": "SYSTEM", "text": "……"}):
            chunk = "Tom looked over.\n\n……\n\n“…?” “…!” “Go on.”"
            self.assert_pause_reply(chunk, [*lead, line, ask, notice, words], True)
            self.assert_pause_reply(chunk, [*lead, line, notice, words], False)
            self.assert_pause_reply(chunk, [*lead, line, ask, words], False)
        # The first pause of a later chunk is not in the list either.
        before = ("The door shut. “Hello,” she said.",
                  [*narrated("The door shut."), spoken("Hello,"), *narrated("she said.")])
        for tail, last in ((" he said.", narrated("he said.")), (" “Go on.”", [words])):
            chunk = "“...” “…!” “……?”" + tail
            for rows, accepted in (([notice, spoken("……?")], True), ([spoken("…!"), spoken("……?")], True), ([notice], False),
                                   ([spoken("…!"), {"type": "SYSTEM", "text": "“……?”"}], True)):
                self.assert_pause_reply(chunk, [spoken("..."), *rows, *last], accepted, before=before)
        # A turn with three signs has a place in the order too, and it cannot stand in for a lost pause before it.
        for turns, swapped in ((("!!!…", "…?!!", "?…"), ("!!!…", "?…", "…?!!")),
                               (("?…", "…—", "…??!", "!…"), ("…??!", "…—", "?…", "!…")),
                               (("…!", "!!!…", "…—"), ("!!!…", "…!", "…—")),
                               (("…??!", "...", "…So?"), ("...", "…??!", "…So?")),
                               (("Wait…", "...", "…?!", "!!!…"), ("Wait…", "!!!…", "…?!", "...")),
                               (("!!!…", "?。。"), ("?。。", "!!!…"))):
            chunk = " ".join(["Tom looked over.", *(f"“{turn}”" for turn in turns), "he said."])
            for system in (True, False):
                self.assert_pause_reply(chunk, [*lead, *map(spoken, turns), *narrated("he said.")], True, system=system)
                self.assert_pause_reply(chunk, [*lead, *map(spoken, swapped), *narrated("he said.")], False, system=system)
        for turns, lost in ((("!!!…", "…", "?…", "…??!", "Halt……"), 2), (("!!!…", "……", "…", "…—", "Halt……"), 3)):
            chunk = " ".join(["Tom looked over.", *(f"“{turn}”" if turn != "…" else turn for turn in turns)])
            rows = [spoken(turn) if turn != "…" else narrated(turn)[0] for turn in turns]
            self.assert_pause_reply(chunk, [*lead, *rows], True)
            self.assert_pause_reply(chunk, [*lead, *rows[:lost], *rows[lost + 1:]], False)
        # The same turns behind a pause that a chunk edge cuts, and in single quotes.
        cut, tag = ("‘…", [spoken("…")]), narrated("he said.")
        ask, first, second = spoken("…??!"), spoken("…!"), spoken("……?")
        for rows, accepted in (([ask, first, second], True), ([ask, second, first], False), ([ask, second], False)):
            self.assert_pause_reply("?’ “…??!” “…!” “……?” “Go on.”", [spoken("?"), *rows, words], accepted, before=cut)
        cut, last = ("Tom said, “. .", [*narrated("Tom said,"), spoken(". .")]), spoken("?…")
        for system in (True, False):
            for rows, accepted in (([ask, last], True), ([last, ask], False)):
                self.assert_pause_reply(".” ‘…??!’ ‘?…’ he said.", [spoken("."), *rows, *tag], accepted, exact=False,
                                        system=system, before=cut)
        # The dots of worded speech or of narration alone need no second reading, so a reply can still shorten them.
        self.assert_pause_reply("Tom looked over. “Wait・・” “…?!” … 。。 he said.",
                                [*lead, *map(spoken, ("Wait。", "…?!")), *narrated("…", "。。", "he said.")], True, exact=False)

    def test_mark_of_a_turn_outside_the_pause_list_cannot_stand_in_for_a_lost_turn(self):
        # #3359. Turns with three signs are not in the pause list, and the first pause of a later chunk can be missing too.
        lead, words, tag = narrated("Tom looked over."), spoken("Go on."), narrated("he said.")
        for turns, reply in (("…!!! …! ……?", "…!!! ……?"), ("…??! … ……?", "…??! ……?"), ("・・! …!??", "…!??"),
                             ("。。??! …", "… 。。??!"), ("?。。 …—", "…—"),
                             # One turn is printed twice.
                             ("…??! …!", "…??! …??!"), ("…??? …! ……", "…??? …! …!"), ("…??? …! ……", "…??? …… ……"),
                             ("…??! …! …???", "…??! …! …??!"), ("…? …!!! …!", "…? …? …!"),
                             ("…! …??!", "…!"), ("…! …!!!", "…! …?"), ("…??! …— …??!", "…??! …—")):
            for gap in (" ", "\n\n"):
                chunk = gap.join(["Tom looked over.", *(f"“{turn}”" for turn in turns.split()), "“Go on.”"])
                for system in (True, False):
                    for marks, accepted in ((turns, True), (reply, False)):
                        self.assert_pause_reply(chunk, [*lead, *map(spoken, marks.split()), words], accepted, system=system)
                    # In one row, too.
                    self.assert_pause_reply(chunk, [*lead, spoken(reply), words], False, system=system)
        chunk = "Tom looked over. “…??!” “?…” “…!” he said."  # `?… ?…` in one row can be `…?` and `…`.
        self.assert_pause_reply(chunk, [*lead, *map(spoken, ("?…", "?…", "…!")), *tag], False)
        for marks, accepted in (("…… 。。?", True), ("……", False)):
            self.assert_pause_reply("“……” “。。?” “Go on.”", [*map(spoken, marks.split()), words], accepted,
                                    before=("Ann waited.", narrated("Ann waited.")))
        # Dots without quote marks are narration, so they cannot be the first of two turns.
        chunk = "Tom looked over. … “…?” “…!” he said."
        for line, accepted in ((*narrated("…"), True), (spoken("…"), False)):
            self.assert_pause_reply(chunk, [*lead, line, spoken("…?"), spoken("…!"), *tag], accepted)
        # A row for the narrator's dots that is speech does not make up for a turn that is narration.
        chunk = "Tom looked over. … “…!??” “…?” “……” he said."
        self.assert_pause_reply(chunk, [*lead, spoken("…"), *narrated("…!??"), *map(spoken, ("…?", "……")), *tag], False)
        # A pause in the narrator's row is lost, also when speech has marks for each turn.
        self.assert_pause_reply("Tom looked over.“。。”‘…??!’he said.",
                                [*lead, spoken("‘…??!’"), *narrated("。。", "he said.")], False)
        # A narrator cannot have the pause behind a SYSTEM pause that keeps its marks.
        chunk, notice = "“…??!” “…!” “…!” “Go on.”", {"type": "SYSTEM", "text": "“…!”"}
        self.assert_pause_reply(chunk, [spoken("…??!"), notice, spoken("…!"), words], True)
        analysis = next(iter(pq.iter_chunk_quote_analyses([chunk])))
        report = worker.validate_segment_for_params(
            chunk, [spoken("…??!"), notice, *narrated("…!"), words], self.params, analysis)
        self.assertFalse(report["passed"])

    def test_changed_mark_beside_a_turn_outside_the_pause_list_still_passes(self):
        # A live reply can drop a sign or shorten an ellipsis beside every turn, also when the marks have spaces or dashes.
        for source, reply in (("“…?” “… ?”", "… | … ?"), ("“…—” “…??!—”", "… | …??!—"), ("“…?…” “…”", "…?… | …?"),
                              ("“… …” “……”", "…… | …"), ("“….” “……”", ".... | ..."), ("… “…?” “… …”", "…? | … …"),
                              ("… “…!” “… …” “…?”", "…! | … … | …?"), ("“……” “・・!” “…—?”", "…… | ・・! | …?"),
                              ("“・・” “・・!” 。。 “……?!?”", "・・ | ・・! | ……?!?"), ("“…” “…??!”", "… | …?!!"),
                              ("“……” “…?!”", "…… | …!!"), ("“…?!” “…”", "…… | …"), ("“Wait?” “…” “…?”", "Wait?… | …"),
                              ("… “…!!!” “…?”", "…!!! | …?"), ("“Wait…” “…!!!” “…?”", "Wait | …!!! | …?"),
                              ("“…!” … “…So?”", "…! | …So?")):
            for system in (True, False):
                self.assert_pause_reply(
                    f"Tom looked over. {source} he said.",
                    [*narrated("Tom looked over."), *map(spoken, reply.split(" | ")), *narrated("he said.")], True,
                    system=system, exact=False, counted=system)
        # The marks of a SYSTEM row can hide a quote mark of its neighbours. Then the narrator's dots look quoted.
        chunk, notice = "Tom said,\n\n“…?”\n\n“?…”\n\n…\n\n“…So?”", {"type": "SYSTEM", "text": "“…?”"}
        self.assert_pause_reply(chunk, [*narrated("Tom said,"), notice, spoken("?…"), *narrated("…"), spoken("…So?")], True)
        self.assert_pause_reply("“?。。”\n\n“…!”\n\n“Go on.”",
                                [spoken("?。。"), {"type": "SYSTEM", "text": "“…!”"}, spoken("Go on.")], True)
        # A row can join two turns without a space when one is outside the pause list (#4777 moved `…???`/`…??!` onto it).
        before = ("Ann waited.", narrated("Ann waited."))
        for source, reply, first in (("“。。。” “… —”", "。。。… —", None), ("“……” “… —”", "……… —", None),
                                     ("“。。 —” “……” “…!”", "。。 — | ………!", before), ("“… —” “?…” “…”", "… — | ?……", None),
                                     ("“……” “… —” “…”", "……… —…", None), ("“?…” 。。 “…!”", "?…。。…!", None)):
            for system in (True, False):
                rows = [*narrated("Tom looked over."), *map(spoken, reply.split(" | ")), *narrated("he said.")]
                self.assert_pause_reply(f"Tom looked over. {source} he said.", rows, True, system=system, exact=False,
                                        counted=system, before=first)
        self.assert_pause_reply("Tom looked over. “…—” “……” “…??!” he said.",
                                [*narrated("Tom looked over."), *map(spoken, ("………—", "…??!")), *narrated("he said.")], False)
        self.assert_pause_reply("Tom looked over. “…?” “。。” “。。?” he said.",
                                [*narrated("Tom looked over."), notice, spoken("。。。。?"), *narrated("he said.")], True, exact=False,
                                before=before)
        self.assert_pause_reply("“… —” “⋯” “… —” “Go on.”",
                                [{"type": "SYSTEM", "text": "“… —”"}, spoken("⋯… —"), spoken("Go on.")], True, exact=False)
        # A dash opens speech too, but the narrator's dots behind the pause are not a quoted turn.
        self.assert_pause_reply("— “。。” … he said.", [*narrated("—"), spoken("。。"), *narrated("…", "he said.")], True)
        # A quotation in the words of a turn belongs to them.
        self.assert_pause_reply("“・・” “…?” “‘…??!’ Go” “…?” “Go on.”",
                                [*map(spoken, ("・・", "…?‘…??!’ Go", "…?")), {"type": "SYSTEM", "text": "Go on."}], True)
        # Marks in single quotes can be the narrator's, and then a changed mark beside them is no lost turn.
        for system in (True, False):
            self.assert_pause_reply(
                "Tom looked over.“—…”。。‘…??!’he said.",
                [*narrated("Tom looked over."), spoken("—…"), *narrated("…", "‘…??!’", "he said.")], True, exact=False,
                system=system, counted=system)
        # A row whose text is a number is no reason to stop the second reading of the dots.
        self.assert_pause_reply("“。。” 5", [spoken("。。"), {"type": "NARRATOR", "text": 5}], True, exact=False, counted=False)
        self.assert_pause_reply("“。。” 5", [spoken("。。"), 5], False)

    def test_pause_that_takes_the_length_of_a_later_one_is_refused(self):
        # Each reply mark is as long as the next source pause, so only the longest length is lost.
        lead, words = narrated("Tom looked over."), spoken("Go on.")
        chunk = "Tom looked over. “…………” “……” “…” “Go on.”"
        for system in (True, False):
            for pauses, accepted in (("………… …… …", True), ("…… … …", False)):
                self.assert_pause_reply(chunk, [*lead, *map(spoken, pauses.split()), words], accepted, system=system)

    def assert_neighbor_roles(self, lead, words, tail, role, *, retained=False, hall=""):
        first, last = ("“...", "?”") if retained else ("‘…", "?’")
        left = {"type": "SPOKEN", "text": first if retained else first[1:]}
        right = {"type": "SPOKEN", "text": last if retained else last[:-1]}
        for pair in ('""', "“”", "「」"):
            line = f"{lead} {pair[0]}{words}{pair[1]} {tail}"
            for kind in ("SPOKEN", "NARRATOR"):
                rows = [*narrated(lead), {"type": kind, "text": words}, *narrated(tail)]
                for system in (False, True):
                    for target in (0, 1):
                        if target:
                            chunks = [(hall + " " + first).strip(), last + "\n\n" + line]
                            batches = [[*(narrated(hall) if hall else []), left], [right, *rows]]
                        else:
                            chunks = [line + "\n\n" + first, last]
                            batches = [[*rows, left], [right]]
                        with self.subTest(chunks=chunks, kind=kind, system=system):
                            # Both saved checks give the live answer (#3358).
                            self.assert_split_recovery(chunks, batches, target, kind == role, system)
                            bad = [*batches]
                            if target:
                                bad[1] = [*narrated(right["text"]), *rows]
                            else:
                                bad[0] = [*rows, *narrated(left["text"])]
                            self.assert_split_recovery(chunks, bad, target, False, system)

    def test_split_pause_gives_the_notice_and_the_cry_the_role_of_their_own_verb(self):
        for lead, role in (("I heard the latch click, but I copied the notice", "NARRATOR"),
                           ("I heard the bell and copied the warning", "NARRATOR"),
                           ("I copied the label, then heard the warning", "SPOKEN"),
                           ("At the empty station I heard the cry", "SPOKEN")):
            self.assert_neighbor_roles(lead, "Return by dawn!", "which I remembered all week.",
                                       role, hall="The hall cooled.")

    def test_complete_pause_keeps_the_copied_warning_narrated(self):
        chunks = ["‘…", "?’\n\n“...?” he said. I copied the warning “Turn back!” twice."]
        first = [{"type": "SPOKEN", "text": "…"}]
        for kind in ("NARRATOR", "SPOKEN"):
            rows = [{"type": "SPOKEN", "text": "?"}, {"type": "SPOKEN", "text": "...?"},
                    *narrated("he said. I copied the warning"), {"type": kind, "text": "Turn back!"},
                    *narrated("twice.")]
            for system in (False, True):
                with self.subTest(kind=kind, system=system):
                    self.assert_split_recovery(chunks, [first, rows], 1, kind == "NARRATOR", system)
                    for index in (0, 1):
                        bad = [*rows]
                        bad[index] = dict(rows[index], type="NARRATOR")
                        self.assert_split_recovery(chunks, [first, bad], 1, False, system)

    def test_retained_pause_keeps_the_photocopy_narrated(self):
        self.assert_neighbor_roles("Nela photocopied the", "Keep these panes shut!",
                                   "which occupied the center of the card.", "NARRATOR", retained=True)

    def test_split_pause_follows_the_verb_of_the_quotation_before_relative_clauses(self):
        for lead, role in (("I heard the latch click, but I photocopied the", "NARRATOR"),
                           ("After I heard the latch click, I photocopied the", "NARRATOR"),
                           ("I heard the latch click and photocopied the", "NARRATOR"),
                           ("I never heard the", None),
                           ("I photocopied the card, but I heard the", "SPOKEN")):
            self.assert_neighbor_roles(lead, "Go past the gate!", "which occupied the center of the card.", role)
        self.assert_neighbor_roles("She noticed the", "Go past the gate!", "which echoed off the stairwell.", None)
        self.assert_neighbor_roles("She heard the", "Go past the gate!", "that was printed on the sign.", None)

    def test_added_space_before_a_joined_pause_run_resumes(self):
        # #3353: resume accepts the extra space on each path, as the live gate does.
        for system in (False, True):
            for gap in ("", " "):
                rows = [*narrated("Tamar stepped forward."), {"type": "SPOKEN", "text": f"Gale…{gap}…——…"},
                        *narrated("she called.")]
                self.assert_pause_reply("Tamar stepped forward. 「Gale…」「…—」「—…」 she called.", rows, True, system=system)

    def test_indirect_hearing_leads_accept_the_command(self):
        # #3354. The clause behind the command does not say whether somebody heard or read it, so the reply decides.
        before = ("‘…", [{"type": "SPOKEN", "text": "…"}])
        words, tail = "Close the hatch! Start the pumps!", "that came from the bridge."
        for lead in ("I caught the", "Mara could make out the"):
            for kind in ("SPOKEN", "NARRATOR"):
                rows = [{"type": "SPOKEN", "text": "?"}, *narrated(lead), {"type": kind, "text": words},
                        *narrated(tail)]
                for system in (False, True):
                    self.assert_pause_reply(f'?’\n\n{lead} "{words}" {tail}', rows, True, system=system, before=before)

    def test_split_pause_keeps_a_labelled_word_narrated_before_a_relative_clause(self):
        # A lexical label is written evidence even before a relative clause.
        before = ("‘…", [{"type": "SPOKEN", "text": "…"}])
        chunk = '?’\n\nShe wrote the word "Stop!" which filled the page.'
        for kind in ("SPOKEN", "NARRATOR"):
            rows = [{"type": "SPOKEN", "text": "?"}, *narrated("She wrote the word"), {"type": kind, "text": "Stop!"},
                    *narrated("which filled the page.")]
            self.assert_pause_reply(chunk, rows, kind == "NARRATOR", before=before)

    def test_grouped_row_keeps_the_exact_source_mark_sequence(self):
        for first, middle, last, after in (
                ("Gale…", "…—", "—…", ""), ("Gale…", "…–", "–…", ""), ("Gale…", "?…", "…?!", ""),
                ("Gale…", "…？", "—…", ""), ("行け……", "…—", "—…", ""), ("Gale…", "—…?", "…—", ""),
                ("Gale—", "?…", "…?!", ""), ("Gale!", "……", "…?", ""), ("Gale", "?…", "…?!", ""),
                ("Gale…", "…—", "—…", "…Gale"), ("Gale", "?…", "…?!", "—Gale")):
            for opener, closer in ("「」", "“”"):
                turns = [first, middle, last, *([after] if after else [])]
                chunk = f"Tamar stepped forward. {''.join(opener + turn + closer for turn in turns)} she called."
                for system in (False, True):
                    # A space the source does not have changes no mark's order or owner.
                    for spoken in (["".join(turns)], turns, [" ".join(turns)]):
                        rows = [*narrated("Tamar stepped forward."), *({"type": "SPOKEN", "text": text} for text in spoken),
                                *narrated("she called.")]
                        # Two worded turns that are joined into one row are refused, live and on resume (#3339).
                        self.assert_pause_reply(chunk, rows, not after or len(spoken) > 1, system=system)
                    # The same before a joined run (#3353).
                    rows = [*narrated("Tamar stepped forward."),
                            {"type": "SPOKEN", "text": turns[0] + " " + "".join(turns[1:])}, *narrated("she called.")]
                    self.assert_pause_reply(chunk, rows, not after, system=system)

    def test_grouped_row_keeps_each_source_gap(self):
        # A space between two source turns stays in the reply, as a space
        # or a row boundary. Closing it cannot show which marks are whose.
        chunk = "Tamar stepped forward. 「Gale…」「…」 「…?」 she called."
        for system in (False, True):
            for spoken, accepted in ((["Gale…… …?"], True), (["Gale… … …?"], True), (["Gale……", "…?"], True),
                                     (["Gale………?"], False)):
                rows = [*narrated("Tamar stepped forward."), *({"type": "SPOKEN", "text": text} for text in spoken),
                        *narrated("she called.")]
                self.assert_pause_reply(chunk, rows, accepted, exact=accepted, counted=accepted, system=system)
        chunk = "Tamar stepped forward. 「Gale…」「…—」「—…」 「…Gale」 she called."
        for system in (False, True):
            for last, accepted in (("…Gale", True), ("Gale", False)):
                rows = [*narrated("Tamar stepped forward."), {"type": "SPOKEN", "text": "Gale……——…"},
                        {"type": "SPOKEN", "text": last}, *narrated("she called.")]
                self.assert_pause_reply(chunk, rows, accepted, exact=accepted, counted=accepted, system=system)

    def test_grouped_row_keeps_narration_marks_between_pauses(self):
        # Narration punctuation at the same word offset is part of the
        # ordered source sequence, in a spoken row or its own row.
        chunk = "Tamar stepped forward. 「Gale…」「…」—「…?」 she called."
        for system in (False, True):
            for spoken, accepted in ((["Gale……—…?"], True), (["Gale………?"], False)):
                rows = [*narrated("Tamar stepped forward."), *({"type": "SPOKEN", "text": text} for text in spoken),
                        *narrated("she called.")]
                self.assert_pause_reply(chunk, rows, accepted, exact=accepted, counted=accepted, system=system)
            rows = [*narrated("Tamar stepped forward."), {"type": "SPOKEN", "text": "!"},
                    {"type": "SPOKEN", "text": "……?"}, *narrated("she called.")]
            self.assert_pause_reply("Tamar stepped forward.「!」「…」「…?」 she called.", rows, True, system=system)

    def test_grouped_row_refuses_a_short_reordered_or_narrated_sequence(self):
        for first, middle, last in (("Gale…", "…—", "—…"), ("Gale…", "?…", "…?!"), ("行け……", "…—", "—…")):
            chunk = f"Tamar stepped forward. 「{first}」「{middle}」「{last}」 she called."
            for system in (False, True):
                for body in ([("SPOKEN", first + last)], [("SPOKEN", first + last + middle)],
                             [("SPOKEN", first), ("NARRATOR", middle + last)]):
                    rows = [*narrated("Tamar stepped forward."), *({"type": kind, "text": text} for kind, text in body),
                            *narrated("she called.")]
                    self.assert_pause_reply(chunk, rows, False, system=system)

    def test_attached_narration_after_a_guillemet_pause_still_resumes(self):
        # #3908: a standalone forward «…?» pause is now read as spoken speech,
        # not flipped to reverse guillemets, so the live gate accepts it. A run
        # saved before that may hold it as narration, and it still resumes (#3348).
        self.params.model_system = False
        fwd_chunks = ["«…?»— Mara", "shut the", "door.", "Rain fell."]
        for kind in ("NARRATOR", "SPOKEN"):
            rows = [{"type": kind, "text": "…?"}, *narrated("— Mara shut the door.")]
            with self.subTest(case="forward", kind=kind):
                self.assert_resume(fwd_chunks[:3], None, rows, True)
        fwd_analysis = list(pq.iter_chunk_quote_analyses(fwd_chunks))[0]
        fwd_spoken = [{"type": "SPOKEN", "text": "…?"}, *narrated("— Mara")]
        self.assertTrue(worker.validate_segment_for_params(fwd_chunks[0], fwd_spoken, self.params, fwd_analysis)["passed"])
        # #3348: when the chunk really uses reverse guillemets so «…?» is
        # unverified, both saved-prefix paths still accept a narrated pause
        # that the live gate refuses.
        rev_chunks = ["»Ja«, sagte er. «…?»— Mara", "shut the", "door.", "Rain fell."]
        for kind in ("NARRATOR", "SPOKEN"):
            rows = [spoken("Ja"), *narrated(", sagte er."), {"type": kind, "text": "…?"},
                    *narrated("— Mara shut the door.")]
            with self.subTest(case="reverse_unverified", kind=kind):
                self.assert_resume(rev_chunks[:3], None, rows, True)
        rev_analysis = list(pq.iter_chunk_quote_analyses(rev_chunks))[0]
        rev_spoken = [spoken("Ja"), *narrated(", sagte er."), {"type": "SPOKEN", "text": "…?"}, *narrated("— Mara")]
        self.assertFalse(worker.validate_segment_for_params(rev_chunks[0], rev_spoken, self.params, rev_analysis)["passed"])

    def test_changed_worded_tail_cannot_supply_the_next_pause(self):
        # #3342. Even when the changed mark now matches the pause, it
        # still belongs to the words. Keep a separate spoken turn.
        for system in (False, True):
            for pair in ("“”", "«»", "‘’", '""', "「」"):
                for old, new, pause in (("?", "!", "…!"), ("?", "!", "…"), ("!", "?", "…?"),
                                        ("？", "！", "…！"), ("", "!", "…!")):
                    first = "Wait…" + old
                    chunk = f"Tom looked over. {pair[0]}{first}{pair[1]} {pair[0]}{pause}{pair[1]} he said."
                    lead, tag = narrated("Tom looked over."), narrated("he said.")
                    self.assert_pause_reply(chunk, [*lead, spoken("Wait…" + new), *tag], False, system=system)
                    self.assert_pause_reply(chunk, [*lead, spoken(first), spoken(pause), *tag], True, system=system)

    def test_changed_tail_keeps_a_separate_pause_on_retry(self):
        chunks = ["Tom looked over. “Wait…?” “…!” he said."]
        lead, tag = narrated("Tom looked over."), narrated("he said.")
        bad = [*lead, spoken("Wait…!"), *tag]
        good = [*lead, spoken("Wait…?"), spoken("…!"), *tag]
        saved = self.assert_worker_prefix(chunks, good, system=True, retry=bad)
        self.assertEqual(good, saved)
        self.assert_worker_recovery(chunks, [bad], ["clean"], exact=False, counted=False)
        self.assert_pause_reply(chunks[0], [*lead, spoken("Wait…?"), *narrated("…!"), *tag], False)
        self.assert_pause_reply(chunks[0], [*lead, spoken("Wait! …!"), *tag], True, exact=False)

    def test_pause_before_worded_speech_keeps_its_own_mark_and_retry_row(self):
        # #3342. A mark before the words can belong to the pause. With an
        # extra mark, reserve the last one for the worded turn instead.
        lead, tag = narrated("Tom left."), narrated("he said.")
        turn = spoken("…! Wait.")
        self.assert_pause_reply("Tom left. “…” “…?Wait.” he said.", [*lead, turn, *tag], True, exact=False)
        self.assert_pause_reply("Tom left. “…” “…Wait.” he said.", [*lead, spoken("…"), spoken("Wait."), *tag],
                                True, exact=False)
        chunk = "Tom left. “…” … “…” “…?Wait.” he said."
        rows = [*lead, spoken("…"), *narrated("…"), turn, *tag]
        self.assert_pause_reply(chunk, rows, False, entry=4)
        self.assert_pause_reply(chunk, [*rows[:3], spoken("…"), turn, *tag], True, exact=False)

        # With too few marks, point to the missing pause beside Wait.
        # The earlier exclamation is a separate, intact turn.
        self.assert_pause_reply("Tom left. “!” “…” “…” “…?Wait.” he said.",
                                [*lead, spoken("!"), turn, *tag], False, entry=3)

    def test_conflicting_mark_between_two_ellipses_is_refused(self):
        # #3343. Neither turn has the exclamation mark, and `…?` cannot become `!…`. In a row of its own it was refused.
        lead, tag = narrated("Tom looked over."), narrated("he said.")
        for system in (False, True):
            for first, second, marks in (("Wait…", "…?", "Wait… !…"), ("Wait…", "…?", "Wait… ! …"),
                                         ("Wait…", "…?", "Wait…!…"), ("Wait…", "…!", "Wait… ?…"),
                                         ("待って……", "……？", "待って…… ！……")):
                chunk = f"Tom looked over. “{first}” “{second}” he said."
                self.assert_pause_reply(chunk, [*lead, spoken(marks), *tag], False, system=system)
                self.assert_pause_reply(chunk, [*lead, spoken(f"{first} {second}"), *tag], True, system=system)
            self.assert_pause_reply("Tom looked over. “Wait…” “…?” he said.",
                                    [*lead, spoken("Wait…"), spoken("!…"), *tag], False, system=system)
            self.assert_pause_reply("Tom looked over. “…” “…?” he said.", [*lead, spoken("… !…"), *tag], False,
                                    system=system)
            # The turn that has the sign in the source keeps it, on either side of the space.
            for first, second in (("Wait…!", "…"), ("Wait…", "!…"), ("Wait…!", "…?"), ("Wait…?", "!…"),
                                  ("…!", "…"), ("…", "!…"), ("…?", "!…")):
                chunk = f"Tom looked over. “{first}” “{second}” he said."
                self.assert_pause_reply(chunk, [*lead, spoken(f"{first} {second}"), *tag], True, system=system)
                self.assert_pause_reply(chunk, [*lead, spoken(f"{first}{second}"), *tag], True, system=system,
                                        exact=False, counted=system)
            # A sign that is written against the first ellipsis is still an edit of that turn, as in a row of its own.
            for rows in (("Wait…! …?",), ("Wait…! …",), ("Wait…!", "…")):
                self.assert_pause_reply("Tom looked over. “Wait…” “…?” he said.", [*lead, *map(spoken, rows), *tag], True,
                                        system=system, exact=False, counted=system)
            for reply in ("… !…", "…?…"):
                self.assert_pause_reply("Tom looked over. “…?” “!…” he said.", [*lead, spoken(reply), *tag], True,
                                        system=system, exact=False, counted=system)

    def test_joined_pause_does_not_take_part_of_a_long_sign_run(self):
        chunk = "Dana looked around. “Wait…” “…?” Mira answered."
        lead, tag = narrated("Dana looked around."), narrated("Mira answered.")
        for system in (False, True):
            for text in ("Wait… ??!…", "Wait… ?!!!…", "Wait… ？？！…"):
                self.assert_split_recovery([chunk], [[*lead, spoken(text), *tag]], 0, False, system)
            self.assert_split_recovery([chunk], [[*lead, spoken("Wait… …?"), *tag]], 0, True, system)
            # Other marks between the signs do not hide the last one either.
            for text in ("Wait…?—!…", "Wait… ? !…", "Wait…??—!…", "Wait… ?, !…", "Wait…?―!…", "Wait… ?\n!…"):
                self.assert_split_recovery([chunk.replace("…?", "?…")], [[*lead, spoken(text), *tag]], 0, False, system)
            self.assert_pause_reply(chunk.replace("Wait…", "Wait…??!"), [*lead, spoken("Wait…??! …?"), *tag], True,
                                    system=system)

    def test_merged_single_pauses_at_a_cut_share_a_spoken_row(self):
        # #3344: a merged spoken row beside another curly single pause passes, as beside a curly double one.
        self.assert_pause_reply("He waited. ‘…!’ ‘…", [*narrated("He waited."), {"type": "SPOKEN", "text": "…! …"}],
                                True, system=False, after="?’ He left.")
        before = ("He left. ‘?", [*narrated("He left."), {"type": "SPOKEN", "text": "?"}])
        self.assert_pause_reply("…’ ‘…!’ she said.", [{"type": "SPOKEN", "text": "… …!"}, *narrated("she said.")],
                                True, system=False, before=before)

    def test_padded_pause_keeps_the_live_neighbour_punctuation_rule(self):
        for space in (" ", "\u202f"):
            pause = f"‘{space}?…{space}’"
            chunk = "The bell rang. “Wait!” he said. " + pause
            for tag in ("he said.", "he said"):
                lead = [*narrated("The bell rang."), {"type": "SPOKEN", "text": "Wait!"}, *narrated(tag)]
                # A saved exact comparison still requires the final period.
                for text in ("?…", pause):
                    self.assert_split_recovery([chunk], [[*lead, {"type": "SPOKEN", "text": text}]],
                                               0, True, True, exact=tag.endswith("."))
                    self.assert_split_recovery([chunk], [lead + narrated(text)], 0, False, True)
                self.assert_split_recovery([chunk], [lead], 0, False, True)
                misplaced = [lead[0], {"type": "SPOKEN", "text": "?…"}, *lead[1:]]
                self.assert_split_recovery([chunk], [misplaced], 0, False, True)
                for marks in ("…", "…?", "?… ?…"):
                    self.assert_split_recovery([chunk], [[*lead, {"type": "SPOKEN", "text": marks}]],
                                               0, False, True)

    def test_padded_system_pause_keeps_its_source_delimiters(self):
        lead = [*narrated("The gong rang."), {"type": "SPOKEN", "text": "Again?"},
                *narrated("the keeper asked. The gong rang again.")]
        for space in (" ", "\u202f"):
            pause = f"‘{space}?…{space}’"
            chunk = "The gong rang. “Again?” the keeper asked. The gong rang again.\n\n" + pause
            for text in (pause, "?…"):
                rows = [*lead, {"type": "SYSTEM", "text": text}]
                for system in (False, True):
                    self.assert_split_recovery([chunk], [rows], 0, system, system)
                self.assert_split_recovery([chunk], [lead + narrated(text)], 0, False, True)
            self.assert_split_recovery([chunk], [[*lead, {"type": "SYSTEM", "text": pause.replace("?", "!")}]],
                                       0, False, True)
            # A hint already required a positional comparison before the pause was recognised.
            for text in (pause, "?…"):
                rows = [*narrated(HINT), {"type": "SYSTEM", "text": text}]
                self.assert_split_recovery([HINT + "\n\n" + pause], [rows], 0, True, True)

    def test_single_pause_keeps_exact_neighbours_after_routing_changes(self):
        for pause in ("‘\u2009！…\u2009’", "‘…—’"):
            for words in ("Hold, hold!", "Ready ready…"):
                chunk = f"{pause}\n(The surveyor sighed.) “{words}” she called from the quay."
                for text in (pause, pause[1:-1].strip()):
                    for reply in (words, words[:-1]):
                        rows = [{"type": "SPOKEN", "text": text}, *narrated("(The surveyor sighed.)"),
                                {"type": "SPOKEN", "text": reply}, *narrated("she called from the quay.")]
                        for system in (False, True):
                            self.assert_split_recovery([chunk], [rows], 0, system or reply == words, system,
                                                       exact=reply == words, counted=system or reply == words)

    def test_complete_single_pause_may_keep_its_own_pair(self):
        chunk = "‘…—’\n(The surveyor sighed.) “Hold, hold!” she called from the quay."
        tail = [*narrated("(The surveyor sighed.)"), {"type": "SPOKEN", "text": "Hold, hold!"},
                *narrated("she called from the quay.")]
        for system in (False, True):
            for role in ("SPOKEN", "SYSTEM", "NARRATOR"):
                for text in ("‘…—’", "…—", "‘…’", "…—’"):
                    rows = [{"type": role, "text": text}, *tail]
                    allowed = role == "SPOKEN" or (role == "SYSTEM" and system)
                    self.assert_split_recovery([chunk], [rows], 0, allowed and text in ("‘…—’", "…—"), system)
            # The marks of the neighbour show its role on resume too (#3339).
            rows = [{"type": "SPOKEN", "text": "‘…—’"}, tail[0], *narrated("Hold, hold!"), tail[2]]
            self.assert_split_recovery([chunk], [rows], 0, False, system)

    def get_worker_batches(self, chunks, replies, *, system, retry=None, retry_index=0):
        self.params.model_system = system
        self.params.auto_quote_roles = worker.get_auto_quote_policy(worker.NATIVE_AUTO_QUOTE_PLAN)
        decisions = worker.get_step1_quote_decisions(chunks, self.params)
        analyses = iter(pq.iter_chunk_quote_analyses(chunks))
        batches, resolutions = [], []
        for index, rows in enumerate(replies):
            attempt = retry if index == retry_index else None
            client = Mock()
            create = client.chat.completions.create
            create.side_effect = [SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content=json.dumps(reply)), finish_reason="stop")], usage=None)
                for reply in ([attempt] if attempt else []) + [rows] * 5]
            saved = worker.segment_chunk_adaptively(
                client, "mock", chunks[index], self.params, quote_analysis=next(analyses),
                quote_decision=decisions[index][:2], resolution_sink=resolutions)
            self.assertTrue(saved)
            self.assertEqual(create.call_count, 0 if decisions[index][1] else 2 if attempt else 1)
            batches.append(saved)
        return batches, resolutions

    def assert_worker_recovery(self, chunks, batches, resolutions, *, exact=True, counted=True):
        from fastapi import HTTPException
        from routers import script

        records = [{"text": chunk} for chunk in chunks]
        spec = dict(chunk_digests=worker.get_segment_chunk_digests(records), params=vars(self.params),
                    **worker.get_saved_plan_fields(worker.NATIVE_AUTO_QUOTE_PLAN, params=self.params))
        done = len(batches)
        labels = worker.get_step1_quote_resolutions(chunks, self.params, done)
        saved = sum(batches, [])
        checkpoint = dict(stage="segment", chunks_done=done, segmented=saved)
        for legacy, accepted in ((True, exact), (False, counted)):
            options = {}
            if not legacy:
                checkpoint.update(resolutions=resolutions, segment_chunk_counts=list(map(len, batches)))
                options = dict(segment_controls=self.params, quote_resolutions=labels,
                               resolutions=resolutions, segment_chunk_counts=checkpoint["segment_chunk_counts"])
            with self.subTest(legacy=legacy, rows=saved):
                self.assertEqual(pq.is_completed_prefix_matching(
                    saved, chunks, done, auto_quote_roles=True, model_system=self.params.model_system,
                    **options), accepted)
            with self.subTest(router=True, legacy=legacy, rows=saved):
                # The route gives a save without labels the answer of the same save with labels (#3645).
                try:
                    cut = script._get_verified_checkpoint_cut(checkpoint, records, spec, legacy=legacy)
                except HTTPException as error:
                    self.assertEqual(error.status_code, 409)
                    self.assertFalse(counted)
                else:
                    self.assertTrue(counted)
                    self.assertIsNone(cut)

    def assert_worker_prefix(self, chunks, replies, *, system, retry=None, exact=True):
        batches, resolutions = self.get_worker_batches(chunks, [replies], system=system, retry=retry)
        self.assert_worker_recovery(chunks, batches, resolutions, exact=exact)
        return batches[0]

    def test_worker_retries_an_edited_neighbour_only_after_a_pause_changes_routing(self):
        for words in ("Hold, hold!", "Ready ready…"):
            pause = "‘\u2009！…\u2009’"
            chunks = [f"{pause}\n(The surveyor sighed.) “{words}” she called from the quay.", "The watch continued."]
            for text in (pause, "！…"):
                rows = [{"type": "SPOKEN", "text": text}, *narrated("(The surveyor sighed.)"),
                        {"type": "SPOKEN", "text": words}, *narrated("she called from the quay.")]
                edited = [*rows[:2], dict(rows[2], text=words[:-1]), rows[3]]
                with self.subTest(words=words, text=text):
                    saved = self.assert_worker_prefix(chunks, rows, system=False, retry=edited)
                    self.assertIn(rows[2], saved)
                    saved = self.assert_worker_prefix(chunks, edited, system=True, exact=False)
                    self.assertIn(edited[2], saved)

    def assert_pause_beside_next_quote(self, chunks, replies, systems=(False, True), *, last=None):
        """Main accepts every reply here. Only a changed pause mark may refuse, or one row for two single-quoted speeches.

        Such a row has the verdict None: it is refused live, but a book that main saved with it resumes (#3784).
        """
        for system in systems:
            for middle, accepted, exact in replies:
                rows = [{"type": "SPOKEN", "text": text} for text in ([middle] if isinstance(middle, str) else middle)]
                first = chunks[0].strip("“‘”")
                batches = [[{"type": "SPOKEN", "text": first}], rows,
                           last or [{"type": "SPOKEN", "text": chunks[2][1:-1]}]]
                with self.subTest(middle=middle, system=system):
                    self.assert_split_recovery(chunks, batches, 1, bool(accepted), system, exact=bool(accepted and exact),
                                               counted=accepted is not False)
                    if accepted:
                        saved, resolutions = self.get_worker_batches(chunks, batches, system=system)
                        self.assertEqual(saved, batches)
                        self.assert_worker_recovery(chunks, saved, resolutions, exact=exact)

    def test_pause_marks_end_where_the_next_quote_begins(self):
        # R40-R47: the next quote's delimiters, apostrophes, padding and
        # sign are the ordinary gate's to judge. Only the pause's own
        # marks, at the pause's own position, can refuse a reply.
        def changed(rest):
            # Omitted, replaced and reordered marks, and either half of the
            # pause's own pair kept alone.
            return [("…" + rest, False, False), ("…–" + rest, False, False), ("—…" + rest, False, False),
                    ("‘…—" + rest, False, False), ("…—’" + rest, False, False)]

        for chunks, systems, replies in (
                # Without SYSTEM, main presegments these two chunks. The
                # pause alone moves them to the model, so R23/R26 applies.
                (["“Watch closely.”", "‘…—’‘?’“Lift it.”", "“Lift it.”"], (True,),
                 [("…—?Lift it.", True, False), *changed("?Lift it.")]),
                (["“Watch closely.”", "‘…—’‘?!…’“Lift it.”", "“Lift it.”"], (True,),
                 [("‘…—’‘?!…’Lift it.", True, True), ("…—?!…Lift it.", True, False), *changed("?!…Lift it.")]),
                (["“Watch closely.”", "‘…—’‘?Lift it.’", "“Lift it.”"], (False, True),
                 [(["…—", "?Lift it."], True, True), ("…—?Lift it.", None, False), *changed("?Lift it.")]),
                (["“Count the lamps.”", "‘…—’‘?Don’t lift it.’", "“Bring them here.”"], (False, True),
                 [(["…—", "?Don’t lift it."], True, True), ("…—?Don’t lift it.", None, False),
                  *changed("?Don’t lift it.")]),
                (["“Count the lamps.”", "‘…—’‘?Jo’s turn.’", "“Bring them here.”"], (False, True),
                 [(["…—", "?Jo’s turn."], True, True), ("…—?Jo’s turn.", None, False)]),
                (["“Count the lamps.”", "‘…—’‘?Turn it.’", "“Bring them here.”"], (False, True),
                 [(["…—", "?Turn it."], True, True), ("…—‘?Turn it.’", None, False), ("‘…—’?Turn it.", None, False),
                  ("…—Turn it.", None, False), ("…—?!Turn it.", None, False), ("‘…—’‘?Turn it.", None, False),
                  ("‘…—’?Turn it.’", None, False),
                  *changed("?Turn it.")]),
                (["“Watch the lamps.”", "‘ …— ’‘?The lamps flicker.’", "“Bring them in.”"], (False, True),
                 [("…—?The lamps flicker.", True, False), (" …— ?The lamps flicker.", True, False),
                  *changed("?The lamps flicker.")]),
                (["“Watch the lamps.”", "‘…—’‘?!…Lift it.’", "“Bring them in.”"], (False, True),
                 [(["…—", "?!…Lift it."], True, True), ("…—Lift it.", None, False), ("…—!Lift it.", None, False),
                  ("‘…—’Lift it.", None, False), *changed("Lift it.")]),
        ):
            with self.subTest(chunk=chunks[1]):
                self.assert_pause_beside_next_quote(chunks, replies, systems)

    def test_carried_pause_leaves_the_complete_pause_its_own_mark(self):
        # R45: a consumed cut half and the carried speech around it cannot
        # spend the complete pause's mark on the next quote.
        tail = [{"type": "SPOKEN", "text": "!’"}, {"type": "NARRATOR", "text": "The port light faded."}]
        for chunks, last, replies in (
                (["‘…", "—’‘…—’‘?Owners’ lamps flicker.’‘…", "!’ The port light faded."], tail,
                 [("—’‘…—’‘?Owners’ lamps flicker.’‘…", True, True), ("—’…—?Owners’ lamps flicker.‘…", True, False),
                  (["—’", "…—?Owners’ lamps flicker.", "‘…"], True, False),
                  ("—’…?Owners’ lamps flicker.‘…", False, False), ("—’…–?Owners’ lamps flicker.‘…", False, False),
                  ("—’—…?Owners’ lamps flicker.‘…", False, False)]),
                (["‘…", "—’‘…—’‘?Owners’ lamps flicker.’", "“Bring them in.”"], None,
                 [("—’…—?Owners’ lamps flicker.", True, False), ("—’…—Owners’ lamps flicker.", True, False),
                  ("—’…?Owners’ lamps flicker.", False, False)]),
                (["‘…", "—’‘…—’‘?!…Lift it.’", "“Bring them in.”"], None,
                 [("—’‘…—’Lift it.", True, False), ("—’‘…—’?!…Lift it.", True, False),
                  ("—’…—Lift it.", True, False), ("—’‘…—Lift it.", False, False), ("—’‘…–’Lift it.", False, False)]),
                (["‘…", "—’‘…！’‘?Jo’s lamp is lit.’", "“Bring them in.”"], None,
                 [("—’…！?Jo’s lamp is lit.", True, False), ("—’‘…！’‘?Jo’s lamp is lit.", True, False),
                  ("—’‘…！‘?Jo’s lamp is lit.", False, False), ("—’…！’?Jo’s lamp is lit.", False, False)]),
        ):
            with self.subTest(chunk=chunks[1]):
                self.assert_pause_beside_next_quote(chunks, replies, last=last)

    def test_sign_after_a_lone_pause_is_the_pauses_own(self):
        # With no later mark in the source, a sign after the pause changes
        # the pause itself.
        chunks = ["“Watch the lamps.”", "‘…—’ The door shut.", "“Bring them in.”"]
        for system in (False, True):
            for pause, accepted in (("…—", True), ("…—?", False), ("…—!", False)):
                batches = [[{"type": "SPOKEN", "text": "Watch the lamps."}],
                           [{"type": "SPOKEN", "text": pause}, {"type": "NARRATOR", "text": "The door shut."}],
                           [{"type": "SPOKEN", "text": "Bring them in."}]]
                with self.subTest(pause=pause, system=system):
                    # The verified pause also restores exactly; main has no pause rule.
                    self.assert_split_recovery(chunks, batches, 1, accepted, system)

    def assert_trailing_cut(self, cut, replies, system):
        """The middle chunk ends with the opening half of a split single-curly pause."""
        chunks = ["“Check the dial.”", f"‘…—’ “Watch the lamp.” {cut}", "?’ The hall went dark."]
        for first, reply, accepted, exact in replies:
            batches = [[{"type": "SPOKEN", "text": "Check the dial."}],
                       [{"type": "SPOKEN", "text": first}, {"type": "SPOKEN", "text": f"Watch the lamp. {reply}"}],
                       [{"type": "SPOKEN", "text": "?’"}, *narrated("The hall went dark.")]]
            with self.subTest(cut=cut, first=first, reply=reply, system=system):
                self.assert_split_recovery(chunks, batches, 1, accepted, system, exact=accepted and exact)
                if accepted:
                    saved, resolutions = self.get_worker_batches(chunks, batches, system=system)
                    self.assertEqual(saved, batches)
                    self.assert_worker_recovery(chunks, saved, resolutions, exact=exact)

    def test_trailing_cut_half_keeps_its_normalized_spelling(self):
        # R48. The cut check owns the opening half that the next chunk closes.
        for cut, replies in (
                ("‘...", (("‘…—’", "‘...", True, True), ("‘…—’", "‘…", True, True), ("‘…—’", "‘．．．", True, False),
                          ("‘…—’", "...", True, True), ("‘…—’", "…", True, True),
                          ("‘…—", "‘...", False, False), ("‘…—", "‘…", False, False))),
                ("‘—…", (("‘…—’", "‘—…", True, True), ("‘…—’", "‘—...", True, True), ("‘…—’", "—...", True, True),
                         ("‘…—’", "‘…", False, False), ("‘…—’", "‘...", False, False), ("‘…—’", "...", False, False)))):
            self.assert_trailing_cut(cut, replies, True)

    def test_route_guard_folds_only_the_verified_cut_spelling(self):
        # R49. With SYSTEM off the pause alone routes this chunk to a model.
        self.assert_trailing_cut("‘…", (
            ("‘…—’", "‘…", True, True), ("‘…—’", "…", True, True), ("‘…—’", "...", True, False),
            ("‘…—’", "‘...", True, False), ("‘…—’", "．．．", True, False),
            # Neighbour text, stops and dashes stay exact.
            ("‘…—’", "—...", False, False)), False)
        self.assert_trailing_cut("‘—…", (
            ("‘…—’", "‘—…", True, True), ("‘…—’", "—…", True, True), ("‘…—’", "‘—...", True, False),
            ("‘…—’", "—...", True, False), ("‘…—’", "...", False, False), ("‘…—’", "‘…", False, False)), False)
        chunks = ["“Check the dial.”", "‘…—’ “Watch the lamp.” ‘…", "?’ The hall went dark."]
        self.params.model_system = False
        analysis = list(pq.iter_chunk_quote_analyses(chunks))[1]
        for text in ("Watch the lamp ...", "Watch the lamp! ...", "Watch the lamp, ...",
                     "Watch the lamp. ..!", "Watch the lamp. ... .", "Watch a lamp. ..."):
            rows = [{"type": "SPOKEN", "text": "‘…—’"}, {"type": "SPOKEN", "text": text}]
            with self.subTest(text=text):
                report = worker.validate_segment_for_params(chunks[1], rows, self.params, analysis)
                self.assertFalse(report["passed"])
        rows = [{"type": "SPOKEN", "text": "‘…—’"},
                {"type": "SPOKEN", "text": "...", "source_label": "Mara"}]
        self.assertFalse(worker.validate_segment_for_params(chunks[1], rows, self.params, analysis)["passed"])

    def test_route_guard_keeps_the_neighbour_stop_with_its_word(self):
        # R50. The pause may share the word's row or follow in its own row.
        # A stop moved into the pause row changes the neighbour's spoken line.
        # Chained stops, a delimiter glued to the stop and a spaced stop too.
        for middle, word, pause in (("“Oren’s bolt.” ‘—…", "Oren’s bolt.", "‘—…"),
                                    ("“Oren’s bolt.” ‘…", "Oren’s bolt.", "‘…"),
                                    ("“Mira’s key!” ‘…", "Mira’s key!", "‘…"),
                                    ("“Mira’s key?!” ‘…", "Mira’s key?!", "‘…"),
                                    ("“Oren’s bolt.”‘…", "Oren’s bolt.", "‘…"),
                                    ("“Oren’s bolt !” ‘…", "Oren’s bolt !", "‘…")):
            chunks = ["“Mind the shutter.”", middle, "!’ The glass held."]
            bare, stop = word[:-1].rstrip(), word[-1]
            for rows, accepted in (([word, pause], True), ([f"{word} {pause}"], True),
                                   ([bare, stop + pause], False), ([bare, f"{stop} {pause}"], False),
                                   ([bare, pause], False)):
                batches = [[{"type": "SPOKEN", "text": "Mind the shutter."}],
                           [{"type": "SPOKEN", "text": text} for text in rows],
                           [{"type": "SPOKEN", "text": "!’"}, *narrated("The glass held.")]]
                # Main's recovery compares these rows as the source's own words.
                verbatim = accepted or " ".join(rows) == middle[1:].replace("”", "")
                with self.subTest(middle=middle, rows=rows):
                    self.assert_split_recovery(chunks, batches, 1, accepted, False,
                                               exact=verbatim, counted=verbatim)
                    if accepted:
                        saved, resolutions = self.get_worker_batches(chunks, batches, system=False)
                        self.assertEqual(saved, batches)
                        self.assert_worker_recovery(chunks, saved, resolutions)
                        continue
                    analysis = list(pq.iter_chunk_quote_analyses(chunks))[1]
                    decision = worker.get_step1_quote_decisions(chunks, self.params)[1]
                    client = Mock()
                    client.chat.completions.create.return_value = SimpleNamespace(choices=[SimpleNamespace(
                        message=SimpleNamespace(content=json.dumps(batches[1])), finish_reason="stop")],
                        usage=None)
                    saved = worker.segment_chunk_adaptively(
                        client, "mock", chunks[1], self.params, quote_analysis=analysis,
                        quote_decision=decision[:2], resolution_sink=[])
                    self.assertFalse(saved)
        # Only a stop is tied to its word. A spaced dash may open the next
        # row with the words it introduces.
        chunks = ["“Mind the shutter.”", "“Oren’s bolt — the latch.” ‘…", "!’ The glass held."]
        batches = [[{"type": "SPOKEN", "text": "Mind the shutter."}],
                   [{"type": "SPOKEN", "text": text} for text in ("Oren’s bolt", "— the latch.", "‘…")],
                   [{"type": "SPOKEN", "text": "!’"}, *narrated("The glass held.")]]
        self.assert_split_recovery(chunks, batches, 1, True, False)
        saved, resolutions = self.get_worker_batches(chunks, batches, system=False)
        self.assertEqual(saved, batches)
        self.assert_worker_recovery(chunks, saved, resolutions)

    def test_system_opt_in_keeps_the_neighbour_stop_with_its_word(self):
        # #3375. With SYSTEM rows on, every path accepted a reply that gives the stop to the pause.
        for bare, space, stop, pauses in (("Oren’s bolt", "", ".", ("‘—…", "—…")), ("Mira’s key", "", "?!", ("‘…", "…")),
                                          ("Oren’s bolt", " ", "!", ("‘…",)), ("ミラの鍵", "", "。", ("‘…", "…")),
                                          ("Oren’s bolt", "", ";", ("‘…",))):
            word = bare + space + stop
            for pause in pauses:
                chunks = ["“Mind the shutter.”", f"“{word}” {pauses[0]}", "!’ The glass held."]
                for rows, accepted in (([word, pause], True), ([f"{word} {pause}"], True),
                                       ([bare, stop + pause], False), ([bare, f"{stop} {pause}"], False),
                                       ([bare, stop, pause], False)):
                    batches = [[spoken("Mind the shutter.")], [*map(spoken, rows)],
                               [spoken("!’"), *narrated("The glass held.")]]
                    self.assert_split_recovery(chunks, batches, 1, accepted, True)
                # A dropped stop still passes the live gate and the counted check.
                batches[1] = [spoken(bare), spoken(pause)]
                self.assert_split_recovery(chunks, batches, 1, True, True, exact=False, counted=True)
        # The cut leaves two dots, so a third one is the stop.
        chunks = ["“Mind the shutter.”", "“Oren’s bolt.” ‘..", ".’ The glass held."]
        for rows, accepted in ((("Oren’s bolt.", "‘.."), True), (("Oren’s bolt.", ".."), True),
                               (("Oren’s bolt", "‘..."), False), (("Oren’s bolt", "..."), False)):
            batches = [[spoken("Mind the shutter.")], [*map(spoken, rows)], [spoken(".’"), *narrated("The glass held.")]]
            self.assert_split_recovery(chunks, batches, 1, accepted, True)

    def test_marks_outside_the_quotation_are_not_its_final_stop(self):
        # #3375 is about the stop inside the quotation. Narration can have the marks behind it, or another pause.
        for mark in ("—", "?", ".", " — ", " …"):
            for system in (False, True):
                rows = [spoken("Right"), *narrated(mark.strip()), spoken("…!"), *narrated("he said.")]
                self.assert_pause_reply(f"“Right”{mark}“…!” he said.", rows, True, system=system)
        for first, mark in (("‘Right’‘…’ “—…", "…"), ("“Right”? “—…", "?")):
            chunks = ["“Mind the shutter.”", first, "!” The glass held."]
            row = spoken(mark) if mark == "…" else narrated(mark)[0]
            batches = [[spoken("Mind the shutter.")], [spoken("Right"), row, spoken("—…")]]
            self.assert_split_recovery(chunks, batches, 1, True, True, exact=mark == "?", counted=True)

    def test_moved_stop_is_counted_against_the_marks_of_the_pause(self):
        # #3375. The pause's own signs do not count as the stop of the words before it.
        lead = narrated("Tom looked over.")
        for word, pause, rows, accepted in (
                ("Wait!", "!…", ("Wait!", "!…"), True), ("Wait!", "!…", ("Wait", "!…"), True),
                ("Wait!", "!…", ("Wait", "!!…"), False), ("Wait.", "...", ("Wait.", "..."), True),
                ("Wait.", "...", ("Wait", "...."), False), ("Wait.", "…", ("Wait", ".…"), False),
                ("Wait.", "…?", ("Wait", "….?"), False), ("Wait?", "…?", ("Wait", "…?"), True),
                ("Wait.", "…", ("Wait", "..."), True), ("Wait.", "…", ("Wait", "…?"), True),
                ("Wait.", "…", ("Wait", "…", "."), False), ("待って！", "…", ("待って", "!…"), False)):
            chunk = f"Tom looked over. “{word}” “{pause}” he said."
            with self.subTest(word=word, pause=pause, rows=rows):
                self.assert_pause_reply(chunk, [*lead, *map(spoken, rows), *narrated("he said.")], accepted,
                                        exact=accepted and rows == (word, pause))
        # A mark between two pauses is not the stop of the words before them.
        self.assert_pause_reply("Tom looked over. “Go” “…”! “…?” he said.",
                                [*lead, *map(spoken, ("Go", "…", "! …?")), *narrated("he said.")], True)
        # `⋯` and `‥` are whole ellipses, not the first dots of one that a chunk edge cut.
        for glyph in ("⋯", "‥"):
            self.assert_pause_reply(f"Tom looked over. “Wait…” “{glyph}” “...” he said.",
                                    [*lead, *map(spoken, ("Wait...", glyph, "…")), *narrated("he said.")], True)
        # This row goes on behind the pause, so its last mark is not the stop of the words before it.
        self.assert_pause_reply("Tom looked over. “Level up—” “…” “Ready” — he left.",
                                [*lead, {"type": "SYSTEM", "text": "“Level up—” “…” “Ready”"}, *narrated("— he left.")], True)
        # No path takes the joined turns of a speaker.
        self.assert_pause_reply("Tom looked over. “Go on—” “…” “Now” — “…” he said.",
                                [*lead, spoken("Go on— … Now"), *narrated("—"), spoken("…"), *narrated("he said.")], False)

    def test_system_row_keeps_a_stray_closer_in_counted_recovery(self):
        # #3248. The live gate refused the row, so no worker could save it.
        for mark, pair in (("»", "«»"), ("”", "“”"), ("’", "‘’"), ("」", "「」")):
            chunk = f"Bob nodded. [Skill acquired] {mark} {pair[0]}Run!{pair[1]} Mara said."
            rows = [*narrated("Bob nodded."), {"type": "SYSTEM", "text": f"[Skill acquired] {mark}"}, spoken("Run!"),
                    *narrated("Mara said.")]
            # The exact check has its own copy of the word walk, which still refuses the mark.
            self.assert_split_recovery([chunk], [rows], 0, True, True, exact=mark == "’", counted=True)
        # The mark that closes the speech is not stray, and no apostrophe closes it earlier.
        for speech in ("Go now, ’tis late.", "Stay by the guards’ gate."):
            rows = [*narrated("Bob nodded."), spoken(speech), {"type": "SYSTEM", "text": "[Skill acquired] ’"},
                    *narrated("Mara said.")]
            self.assert_split_recovery([f"Bob nodded. ‘{speech} [Skill acquired] ’ Mara said."], [rows], 0, False, True)

    def assert_legacy_prefix(self, chunks, rows, accepted, system, *, gated=False):
        # `gated`: the rows differ from the source as far as the Step 1 gate allows, so the route
        # recovers them with or without saved labels (#3645).
        from fastapi import HTTPException
        from routers import script

        self.params.model_system = system
        records = [{"text": text} for text in chunks]
        spec = dict(chunk_digests=worker.get_segment_chunk_digests(records), params=vars(self.params),
                    **worker.get_saved_plan_fields(worker.NATIVE_AUTO_QUOTE_PLAN, params=self.params))
        with self.subTest(path="exact", rows=rows, system=system):
            self.assertEqual(pq.is_completed_prefix_matching(
                rows, chunks, len(chunks), auto_quote_roles=True, model_system=system), accepted)
        checkpoint = dict(stage="segment", chunks_done=len(chunks), segmented=rows)
        with self.subTest(path="legacy recovery", rows=rows, system=system):
            try:
                script._get_verified_checkpoint_cut(checkpoint, records, spec, legacy=True)
            except HTTPException as exc:
                self.assertEqual(exc.status_code, 409)
                self.assertFalse(accepted or gated)
            else:
                self.assertTrue(accepted or gated)

    def test_legacy_join_beside_a_split_pause_keeps_ordinary_alignment(self):
        # R51. Main compares these chunks as words, so an older save may join
        # rows across an ordinary boundary. Each pause half is still checked
        # in its own chunk's rows.
        def spoken(text):
            return {"type": "SPOKEN", "text": text}

        for chunks, rows, trail, lead, join in (
                (["“Hold the handle.”", "“Turn it now.” ‘…", "?’ The door stuck."],
                 [spoken("Hold the handle."), spoken("Turn it now."), spoken("‘…"), spoken("?’"),
                  *narrated("The door stuck.")], 2, 3, 0),
                (["The dial shifted.", "On the bench. “Turn it now.” ‘…", "?’ The door stuck."],
                 [*narrated("The dial shifted.", "On the bench."), spoken("Turn it now."), spoken("‘…"),
                  spoken("?’"), *narrated("The door stuck.")], 3, 4, 0),
                (["“Hold the handle.” ‘…", "?’ “Turn it now.”", "“Turn it farther.”"],
                 [spoken("Hold the handle."), spoken("‘…"), spoken("?’"), spoken("Turn it now."),
                  spoken("Turn it farther.")], 1, 2, 3),
                (["“Hold the handle.” ‘…", "?’ The dial shifted.", "The door stuck."],
                 [spoken("Hold the handle."), spoken("‘…"), spoken("?’"),
                  *narrated("The dial shifted.", "The door stuck.")], 1, 2, 3),
                (["“Hold the handle.”", "“Turn it now.” ‘—…", "!’ The door stuck."],
                 [spoken("Hold the handle."), spoken("Turn it now."), spoken("‘—…"), spoken("!’"),
                  *narrated("The door stuck.")], 2, 3, 0)):
            halves = [*rows[:trail], spoken(rows[trail]["text"] + " " + rows[lead]["text"]), *rows[lead + 1:]]
            # Both halves in one row: main compares words, and the model path
            # never offered it. Narrating that row still refuses.
            variants = [(rows, True), (halves, "off"),
                        ([*halves[:trail], {"type": "NARRATOR", "text": halves[trail]["text"]}, *halves[trail + 1:]],
                         False)]
            for index in (trail, lead):
                text = rows[index]["text"]
                variants += [
                    ([*rows[:index], {"type": "NARRATOR", "text": text}, *rows[index + 1:]], False),
                    # Two dots for the ellipsis: the gate allows them on the half that opens the pause.
                    ([*rows[:index], spoken(text.replace("…", "..").translate(str.maketrans("?!", "!?"))),
                      *rows[index + 1:]], "gated" if index == trail else False),
                    ([*rows[:index], spoken(text.strip("…—?!") or "‘"), *rows[index + 1:]], False),
                    ([*rows[:index], *rows[index + 1:]], False)]
            for saved, accepted in variants:
                at = next(i for i, row in enumerate(saved) if row is rows[join])
                joined = [*saved[:at], dict(saved[at], text=saved[at]["text"] + " " + saved[at + 1]["text"]),
                          *saved[at + 2:]]
                for system in (False, True):
                    self.assert_legacy_prefix(chunks, saved, accepted is True or (accepted == "off" and not system),
                                              system, gated=accepted == "gated" and system)
                    # The model path never offered this join, on main or here.
                    self.assert_legacy_prefix(chunks, joined, accepted in (True, "off") and not system, system)

    def test_retained_single_pause_keeps_the_dash_beside_a_second_pause(self):
        pair = [{"type": "SPOKEN", "text": text} for text in ("“–...”", "‘…—’")]
        chunk = "“–...”‘…—’ 黒猫が来た。"
        with self.subTest(path="worker"):
            saved = self.assert_worker_prefix([chunk], pair + narrated("黒猫が来た。"), system=True)
            self.assertIn(pair[1], saved)
        for cut in (False, True):
            chunks = ["‘…", "—’ The door shut. “–...”‘…—’ 「…", "？」"] if cut else [chunk]
            for marks in (pair, pair[:1], pair[::-1], [pair[0], *narrated("‘…’")]):
                # The old exact format can retain delimiters the worker strips.
                batches = [[*marks, *narrated("黒猫が来た。")]]
                if cut:
                    batches = [[{"type": "SPOKEN", "text": "‘…"}],
                               [{"type": "SPOKEN", "text": "—’"}, *narrated("The door shut."), *marks,
                                {"type": "SPOKEN", "text": "「…"}], [{"type": "SPOKEN", "text": "？」"}]]
                self.assert_saved_pause_rows(chunks, batches, marks == pair, target=int(cut))

    def assert_saved_pause_rows(self, chunks, batches, accepted, *, target=0):
        self.params.model_system = True
        labels = worker.get_step1_quote_resolutions(chunks, self.params)
        for done in range(1, len(batches) + 1):
            options = dict(segment_controls=self.params, quote_resolutions=labels[:done],
                           resolutions=[label or "clean" for label in labels[:done]],
                           segment_chunk_counts=list(map(len, batches[:done])))
            for controls in ({}, options):
                with self.subTest(chunks=chunks, batches=batches, done=done, counted=bool(controls)):
                    self.assertEqual(pq.is_completed_prefix_matching(
                        sum(batches[:done], []), chunks, done, auto_quote_roles=True, model_system=True,
                        **controls), done <= target or accepted)

    def test_system_cut_keeps_the_only_delimiter_in_a_pause_only_chunk(self):
        for tail in ("", " The lock clicked."):
            chunks = ["‘…", "—’" + tail]
            first = [{"type": "SYSTEM", "text": "‘…"}]
            stripped = [{"type": "SYSTEM", "text": "…"}]
            last = [{"type": "SYSTEM", "text": "—’"}, *(narrated(tail.strip()) if tail else [])]
            with self.subTest(tail=tail):
                self.assertEqual(self.assert_worker_prefix(chunks, first, system=True, retry=stripped), first)
            self.assert_saved_pause_rows(chunks, [first, last], True)
            self.assert_saved_pause_rows(chunks, [stripped, last], False)
            self.params.model_system = False
            analysis = next(pq.iter_chunk_quote_analyses(chunks))
            self.assertFalse(worker.validate_segment_for_params(chunks[0], first, self.params, analysis)["passed"])
            spoken = [dict(first[0], type="SPOKEN")]
            self.assertEqual(self.assert_worker_prefix(chunks, spoken, system=False), spoken)

    def test_worded_ellipsis_tokenizer_calls_stay_flat(self):

        self.params.model_system = True
        for leading, trailing in ((False, False), (True, False), (False, True), (True, True)):
            counts = []
            for turns in (4, 240):
                source = " ".join(["“Go slow…” “…?”"] * turns)
                rows = [{"type": "SPOKEN", "text": text} for _ in range(turns) for text in ("Go slow…", "…?")]
                if leading:
                    source = "—’ " + source
                    rows.insert(0, {"type": "SPOKEN", "text": "—’"})
                if trailing:
                    source += " ‘?"
                    rows.append({"type": "SPOKEN", "text": "‘?"})
                chunks = (["‘…"] if leading else []) + [source] + (["…’"] if trailing else [])
                analysis = list(pq.iter_chunk_quote_analyses(chunks))[int(leading)]
                with patch_family(PASS_QUALITY_FAMILY, "tokens", wraps=pq.tokens) as calls:
                    report = worker.validate_segment_for_params(source, rows, self.params, analysis)
                self.assertTrue(report["passed"], report["findings"])
                counts.append(calls.call_count)
                with self.subTest(turns=turns, leading=leading, trailing=trailing):
                    self.assertLessEqual(calls.call_count, 12)
                if turns == 4:
                    self.assertFalse(worker.validate_segment_for_params(
                        source, rows[2:], self.params, analysis)["passed"])
                    replies = ([[{"type": "SPOKEN", "text": "‘…"}]] if leading else []) + [rows]
                    saved, resolutions = self.get_worker_batches(chunks, replies, system=True)
                    self.assertEqual(saved[-1], rows)
                    self.assert_worker_recovery(chunks, saved, resolutions)
                    self.assert_worker_recovery(chunks, saved[:-1] + [saved[-1][2:]], resolutions,
                                                exact=False, counted=False)
            with self.subTest(leading=leading, trailing=trailing):
                self.assertEqual(counts[0], counts[1])

    def test_joined_pause_at_either_cut_keeps_its_own_pair(self):
        for reverse in (False, True):
            chunks = ["The latch fell. ‘?…’“—", "...”"] if reverse else ["“...", "—”‘?…’ The latch fell."]
            edge = "“—" if reverse else "—”"
            half = {"type": "SPOKEN", "text": edge}
            pause = {"type": "SPOKEN", "text": "‘?…’"}
            tail = narrated("The latch fell.")
            replies = [[*tail, pause, half], [{"type": "SPOKEN", "text": "...”"}]] if reverse else [
                [{"type": "SPOKEN", "text": "“..."}], [half, pause, *tail]]
            for system in (False, True):
                with self.subTest(reverse=reverse, system=system):
                    saved, resolutions = self.get_worker_batches(chunks, replies, system=system)
                    self.assert_worker_recovery(chunks, saved, resolutions)
                    target = int(not reverse)
                    rows = saved[target]
                    self.assertEqual(rows[1], pause)
                    # Legacy saves can retain the delimiter the worker strips.
                    cut = dict(rows[-1 if reverse else 0], text=edge)
                    joined = dict(cut, text=rows[1]["text"] + edge if reverse else edge + rows[1]["text"])
                    analysis = list(pq.iter_chunk_quote_analyses(chunks))[target]
                    for marks, accepted in (([joined], True), ([cut], False)):
                        variant = rows[:1] + marks if reverse else marks + rows[-1:]
                        self.assertFalse(worker.validate_segment_for_params(
                            chunks[target], variant, self.params, analysis)["passed"])
                        batches = saved[:target] + [variant] + saved[target + 1:]
                        self.assert_worker_recovery(chunks, batches, resolutions, exact=accepted, counted=accepted)

    def test_padded_pause_keeps_the_printed_speaker_and_punctuation(self):
        pause = "‘\u2009！…\u2009’"
        label = {"type": "SPOKEN", "text": "戻れ！", "source_label": "Tala"}
        for first in (True, False):
            paragraphs = ["On the north quay.", "Tala「戻れ！」", "One bell rang."]
            paragraphs.insert(0 if first else 3, pause)
            chunks = ["\n\n".join(paragraphs), "Rain fell."]
            for text in (pause, "！…"):
                rows = [*narrated("On the north quay."), label, *narrated("One bell rang.")]
                rows.insert(0 if first else 3, {"type": "SPOKEN", "text": text})
                for edit in (None, dict(label, source_label="Rin"), dict(label, text="戻れ")):
                    with self.subTest(first=first, text=text, edit=edit):
                        retry = [edit if row == label else row for row in rows] if edit else None
                        saved, resolutions = self.get_worker_batches(chunks, [rows], system=False, retry=retry)
                        self.assertIn(label, saved[0])
                        if resolutions == ["clean"]:
                            self.assertEqual(saved, [rows])
                        # The worker resumes its own prefix with the printed label (#3324). Without run controls,
                        # nothing tells whether the reply may leave out the single quotes of the pause too.
                        self.assert_worker_recovery(chunks, saved, resolutions, exact=text == pause)
                        if edit:
                            changed = [edit if row == label else row for row in saved[0]]
                            self.assert_worker_recovery(chunks, [changed], resolutions, exact=False, counted=False)

    def test_nested_label_keeps_its_literal_marks_beside_a_padded_pause(self):
        pause = "‘\u2002—...\u2002’"
        chunks = [f"Iona: “Turn «slowly» now!”\n\n{pause}"]
        for words in ("Turn «slowly» now!", "Turn slowly now!"):
            turn = {"type": "SPOKEN", "text": words, "source_label": "Iona"}
            rows = [turn, {"type": "SPOKEN", "text": "—..."}]
            for edit in (dict(turn, text=words[:-1]), dict(turn, source_label="Rin"),
                         dict(turn, text="Turn quickly now!")):
                with self.subTest(words=words, edit=edit):
                    saved = self.assert_worker_prefix(chunks, rows, system=False, retry=[edit, rows[1]], exact=False)
                    self.assertEqual(saved, rows)

    def test_saved_joined_pause_keeps_the_dots_on_its_cut_half(self):
        pause = "‘\u00a0…—\u00a0’"
        word = {"type": "SPOKEN", "text": "Spin, spin…"}
        for reverse in (False, True):
            chunks = [f"“Spin, spin…” {pause}「..", ".！」"] if reverse else ["“.", f"..?”{pause} “Spin, spin…”"]
            half = "「.." if reverse else "..?”"
            other = [{"type": "SPOKEN", "text": chunks[int(reverse)]}]
            joined = pause + half if reverse else half + pause
            for system in (False, True):
                for text, role in ((joined, "SPOKEN"), (joined, "NARRATOR"), (half, "SPOKEN"),
                                   (half + pause if reverse else pause + half, "SPOKEN")):
                    marks = {"type": role, "text": text}
                    batches = [[word, marks], other] if reverse else [other, [marks, word]]
                    with self.subTest(reverse=reverse, text=text, role=role, system=system):
                        good = text == joined and role == "SPOKEN"
                        self.assert_split_recovery(chunks, batches, int(not reverse), False, system,
                                                   exact=good, counted=good)

    def test_adjacent_single_pauses_at_a_cut_keep_separate_spoken_rows(self):
        pause = "‘\u2002—...\u2002’"
        word = {"type": "SPOKEN", "text": "Spin, spin…"}
        for reverse in (False, True):
            chunks = [f"“Spin, spin…” {pause}‘—", "...!’"] if reverse else ["‘—", f"...!’{pause} “Spin, spin…”"]
            target = int(not reverse)
            analysis = list(pq.iter_chunk_quote_analyses(chunks))[target]
            for keep in (True, False):
                half = ("‘—" if keep else "—") if reverse else ("...!’" if keep else "...!")
                edge = {"type": "SPOKEN", "text": half}
                mark = {"type": "SPOKEN", "text": pause if keep else "—..."}
                rows = [word, mark, edge] if reverse else [edge, mark, word]
                for change in (None, mark, edge):
                    reply = [dict(row, type="NARRATOR") if row is change else row for row in rows]
                    with self.subTest(reverse=reverse, reply=reply):
                        report = worker.validate_segment_for_params(chunks[target], reply, self.params, analysis)
                        self.assertEqual(report["passed"], change is None, report["findings"])

    def test_ordinary_chunk_boundaries_skip_the_pause_walk(self):

        chunks = ["A gate swung.", "“Move now!” she said.", "Rain fell."]
        rows = [*narrated(chunks[0]), {"type": "SPOKEN", "text": "Move now!"}, *narrated("she said.")]
        with patch_family(PASS_QUALITY_FAMILY, "_get_split_pause_reading", wraps=pq._get_split_pause_reading) as split:
            analysis = list(pq.iter_chunk_quote_analyses(chunks))[1]
            self.assertTrue(worker.validate_segment_for_params(chunks[1], rows[1:], self.params, analysis)["passed"])
            self.assert_resume(chunks, [1, 2], rows, True)
            split.assert_not_called()

    def test_invented_speaker_beside_a_pause_is_refused_live_and_in_recovery(self):
        # #3367. Live gate, exact recovery, and counted recovery must refuse an invented source_label.
        chunks = ["‘\u2009！…\u2009’\n\n(The surveyor sighed.) “Hold, hold!” she called from the quay.", "Rain fell."]
        turn = {"type": "SPOKEN", "text": "Hold, hold!", "source_label": "Rin"}
        rows = [{"type": "SPOKEN", "text": "！…"}, *narrated("(The surveyor sighed.)"),
                turn, *narrated("she called from the quay.")]
        analysis = list(pq.iter_chunk_quote_analyses(chunks))[0]
        self.params.model_system = True
        decisions = [d[1] for d in worker.get_step1_quote_decisions(chunks, self.params)]
        controls = dict(
            segment_controls=self.params,
            quote_resolutions=decisions,
            resolutions=[d or "clean" for d in decisions],
            segment_chunk_counts=[len(rows)],
        )
        report = worker.validate_segment_for_params(chunks[0], rows, self.params, analysis)
        self.assertFalse(report["passed"], report["findings"])
        self.assertIn("quote_region_misclassified", [f["code"] for f in report["findings"]])
        self.assertFalse(pq._matches_exact_completed_prefix(rows, chunks, 1, auto_quote_roles=True, model_system=True))
        self.assertFalse(
            pq._matches_accepted_completed_prefix(rows, chunks, 1, auto_quote_roles=True, model_system=True, **controls)
        )
        self.assertFalse(
            pq.is_completed_prefix_matching(rows, chunks, 1, auto_quote_roles=True, model_system=True, **controls)
        )
        # Without the invented label, the same rows pass live and recover cleanly in both exact and counted paths.
        clean = [{"type": "SPOKEN", "text": "！…"}, *narrated("(The surveyor sighed.)"),
                 {"type": "SPOKEN", "text": "Hold, hold!"}, *narrated("she called from the quay.")]
        self.assertTrue(worker.validate_segment_for_params(chunks[0], clean, self.params, analysis)["passed"])
        self.assertTrue(pq._matches_exact_completed_prefix(clean, chunks, 1, auto_quote_roles=True, model_system=True))
        self.assertTrue(
            pq._matches_accepted_completed_prefix(clean, chunks, 1, auto_quote_roles=True, model_system=True, **controls)
        )
        self.assertTrue(
            pq.is_completed_prefix_matching(clean, chunks, 1, auto_quote_roles=True, model_system=True, **controls)
        )

    def test_pause_after_a_guillemet_cut_retries_narration(self):
        # #3368. Retry only the chunk that lost the complete spoken turn.
        chunks = ["«...", "—»‘?…’ The latch fell."]
        good = [spoken("—»"), spoken("‘?…’"), *narrated("The latch fell.")]
        bad = [good[0], *narrated("‘?…’", "The latch fell.")]
        for system in (False, True):
            first = [spoken("«...")]
            saved, resolutions = self.get_worker_batches(chunks, [first, good], system=system,
                                                         retry=bad, retry_index=1)
            self.assertEqual(saved, [first, good])
            self.assert_worker_recovery(chunks, [first, bad], resolutions, exact=False, counted=False)
            self.assert_worker_recovery(chunks, saved, resolutions)

    def test_complete_pauses_after_a_cut_keep_the_following_narration(self):
        for pair in ("«»", "»«", "“”", '""', "「」", "‘’"):
            keep = pair in ("«»", "»«", "‘’")
            left, right = pair[0] + "...", "—" + pair[1]
            before = (left, [spoken(left if keep else "...")])
            half = spoken(right if keep else "—")
            for quote in ("‘?…’", "‘…’", "‘— …’", "“…?”", "「…！」", '"...!"', "«…!»"):
                mark = quote if quote.startswith("‘") else quote[1:-1]
                chunk = right + quote + " The latch fell."
                for system in (False, True):
                    for role in ("NARRATOR", "SPOKEN"):
                        rows = [half, {"type": role, "text": mark}, *narrated("The latch fell.")]
                        self.assert_pause_reply(chunk, rows, role == "SPOKEN", before=before, system=system)

    def test_cut_preserves_adjacent_pauses_before_continued_speech(self):
        # #3368. A speech reopened in the next paragraph still counts
        # as a worded neighbor. Only the two pauses have fixed positions.
        chunks = ["«…", "?!»「…！」 “Run!\n\n“Go!” he said."]
        analysis = list(pq.iter_chunk_quote_analyses(chunks))[1]
        self.assertEqual([(-1, 2, "SPOKEN"), (3, 6, "SPOKEN")], analysis.get("auto_quote_pauses"))
        self.assertNotIn("auto_quote_spans", analysis)

    def test_cut_and_pause_counts_compare_by_value(self):
        # A long cut and a long run of complete pauses put both offsets
        # and counts outside the small integer cache.
        before = ("«...", [spoken("«...")])
        for dots, count in ((1, 2), (257, 1), (1, 257)):
            half = "." * dots + "»"
            chunk = half + "「…！」" * count + " The latch fell."
            rows = [spoken(half), *(spoken("…！") for _ in range(count)), *narrated("The latch fell.")]
            self.assert_pause_reply(chunk, rows, True, before=before)
            self.assert_pause_reply(chunk, [*rows[:count], *narrated("…！"), rows[-1]], False, before=before)

    def test_nested_guillemet_pause_preserves_enclosing_speech(self):
        # A cut pause inside an enclosing quotation must not promote
        # local pauses into a partition that narrates enclosing speech.
        for opener, closer in ("“”", "‘’", "„“"):
            chunks = [opener + "Look here.", "«...", "—»‘?…’ And then I left.", "That was all." + closer + " he said."]
            good = [[spoken("Look here.")], [spoken("«...")], [spoken("—‘?…’ And then I left.")],
                    [spoken("That was all."), *narrated("he said.")]]
            bad = [*good[:2], [spoken("—"), spoken("‘?…’"), *narrated("And then I left.")], good[3]]
            for system in (False, True):
                with self.subTest(opener=opener, system=system):
                    analyses = list(pq.iter_chunk_quote_analyses(chunks))
                    self.assertNotIn("auto_quote_spans", analyses[2])
                    self.params.model_system = system
                    rep = worker.validate_segment_for_params(chunks[2], bad[2], self.params, analyses[2])
                    self.assertFalse(rep["passed"], rep["findings"])
                    if opener != "„":
                        saved, resolutions = self.get_worker_batches(
                            chunks, good, system=system, retry=bad[2], retry_index=2)
                        self.assertEqual(saved[2], good[2])
                        if opener == "‘":
                            self.assert_worker_recovery(chunks, bad, resolutions, exact=False, counted=False)
                            self.assert_worker_recovery(chunks, saved, resolutions, exact=False, counted=True)
                        else:
                            self.assert_worker_recovery(chunks, saved, resolutions)

        # Same-chunk enclosing opener (including direct single-chunk calls) and multi-chunk single speech.
        for opener, closer in ("“”", "‘’"):
            chunks = [opener + "Look here. «...", "—»‘?…’ And then I left.", "That was all." + closer + " he said."]
            self.assertNotIn("auto_quote_spans", list(pq.iter_chunk_quote_analyses(chunks))[1])
            direct = pq.analyze_outer_quote_regions(chunks[1], previous_tail=chunks[0], next_head=chunks[2])
            self.assertNotIn("auto_quote_spans", direct)
            mid_apostrophe = [opener + "Look here.", "I don’t know.", "«...", "—»‘?…’ And then I left.",
                              "That was all." + closer + " he said."]
            self.assertNotIn("auto_quote_spans", list(pq.iter_chunk_quote_analyses(mid_apostrophe))[3])

        # Closed prior quotes, elided words, and standalone controls still enforce the spoken pause.
        for chunks in (
            ["“Hello,” she said.", "«...", "—»‘?…’ The latch fell."],
            ["‘Hello,’ she said.", "«...", "—»‘?…’ The latch fell."],
            ["‘Look here.", "That was all.’ he said.", "«...", "—»‘?…’ The latch fell."],
            ["“Look here.", "Done.” «...", "—»‘?…’ The latch fell."],
            ["Give ‘em room. «...", "—»‘?…’ The latch fell."],
            ["«...", "—»‘?…’ Tess’ hand fell."],
        ):
            target = len(chunks) - 1
            analyses = list(pq.iter_chunk_quote_analyses(chunks))
            self.assertIn("auto_quote_spans", analyses[target], chunks)
            tail = "Tess’ hand fell." if "Tess’" in chunks[target] else "The latch fell."
            good_rows = [spoken("—»"), spoken("‘?…’"), *narrated(tail)]
            bad_rows = [spoken("—»"), *narrated("‘?…’", tail)]
            self.assertTrue(worker.validate_segment_for_params(chunks[target], good_rows, self.params, analyses[target])["passed"])
            self.assertFalse(worker.validate_segment_for_params(chunks[target], bad_rows, self.params, analyses[target])["passed"])

        # Reopening single speech after closing one keeps enclosing_speech active.
        reopened = ["‘Look here.", "That was all.’ ‘Next", "«...", "—»‘?…’ And then I left.", "Done.’ he said."]
        self.assertNotIn("auto_quote_spans", list(pq.iter_chunk_quote_analyses(reopened))[3])
        # A complete inner single pause must not close an outer open single quotation.
        inner_pause = ["‘Look here.", "‘?…’ Still talking.", "«...", "—»‘?…’ And then I left.", "Done.’ he said."]
        self.assertNotIn("auto_quote_spans", list(pq.iter_chunk_quote_analyses(inner_pause))[3])
        # A SYSTEM row with a literal quote inside an enclosing quote preserves enclosing_speech through system masking.
        sys_nested = ["“Look here.", "«...", "—»‘?…’ And then I left.\n\nSkill “Dash acquired.", "That was all.” he said."]
        sys_analysis = list(pq.iter_chunk_quote_analyses(sys_nested))[2]
        self.params.model_system = True
        sys_bad = [spoken("—"), spoken("‘?…’"), *narrated("And then I left."),
                   {"type": "SYSTEM", "text": "Skill “Dash acquired."}]
        self.assertNotIn("auto_quote_spans",
                         pq.get_system_quote_analysis(sys_nested[2], sys_bad, sys_analysis, auto_quote_roles=True))
        self.assertFalse(worker.validate_segment_for_params(sys_nested[2], sys_bad, self.params, sys_analysis)["passed"])
        # Straight-single enclosing speech closes on a straight closer and reopens only on an unclosed opener.
        straight_open = ["'Look here.", "«...", "—»‘?…’ And then I left.", "Done.' he said."]
        self.assertNotIn("auto_quote_spans", list(pq.iter_chunk_quote_analyses(straight_open))[2])
        straight_closed = ["'Look here.", "Done.' he said.", "«...", "—»‘?…’ The latch fell."]
        self.assertIn("auto_quote_spans", list(pq.iter_chunk_quote_analyses(straight_closed))[3])

    def test_pause_before_cut_crossing_quote_checks_roles_and_recovery(self):
        # #3368. Keep certifying the complete pause when a following worded
        # turn stays open across the next cut, without relaxing neighbor roles.
        from tests.test_issue_3250_3098_step1_recovery import (
            PARA_A, PARA_B, PARA_C, PARA_D, _Step1CancelHarness, _refusal_fields,
        )

        for glue in ("", " ", "\n\n"):
            chunks = ["«...", f"—»{glue}‘?…’ Then “Wait", "here!” he said."]
            first = [spoken("«...")]
            good_mid = [spoken("—»"), spoken("‘?…’"), *narrated("Then"), spoken("Wait")]
            bad_narr = [spoken("—»"), *narrated("‘?…’", "Then"), spoken("Wait")]
            bad_then = [spoken("—»"), spoken("‘?…’"), spoken("Then"), spoken("Wait")]
            bad_wait = [spoken("—»"), spoken("‘?…’"), *narrated("Then", "Wait")]
            last = [spoken("here!"), *narrated("he said.")]
            for system in (False, True):
                with self.subTest(glue=glue, system=system):
                    analyses = list(pq.iter_chunk_quote_analyses(chunks))
                    self.assertEqual([(-1, 1, "SPOKEN"), (2 + len(glue), 5 + len(glue), "SPOKEN")],
                                     analyses[1].get("auto_quote_pauses"))
                    self.assertNotIn("auto_quote_spans", analyses[1])
                    self.params.model_system = system
                    self.assertTrue(worker.validate_segment_for_params(chunks[1], good_mid, self.params, analyses[1])["passed"])
                    for bad in (bad_narr, bad_then, bad_wait):
                        self.assertFalse(worker.validate_segment_for_params(chunks[1], bad, self.params, analyses[1])["passed"])
                    saved, resolutions = self.get_worker_batches(
                        chunks, [first, good_mid, last], system=system, retry=bad_narr, retry_index=1)
                    self.assertEqual(saved, [first, good_mid, last])
                    for bad in (bad_narr, bad_then, bad_wait):
                        self.assert_worker_recovery(chunks, [first, bad, last], resolutions, exact=False, counted=False)
                    self.assert_worker_recovery(chunks, saved, resolutions)

        # Also cover straight/CJK/non-guillemet open tails, single unclosed tail, and final delimiter at chunk end.
        for chunks, expected_pauses in (
            (["«...", '—»‘?…’ Then "Wait', 'here!" he said.'], [(-1, 1, "SPOKEN"), (2, 5, "SPOKEN")]),
            (["«...", "—»「…！」 Then “Wait", "here!” he said."], [(-1, 1, "SPOKEN"), (2, 5, "SPOKEN")]),
            (["«...", "—»‘?…’ Then 「待って", "よ！」と叫んだ。"], [(-1, 1, "SPOKEN"), (2, 5, "SPOKEN")]),
            (["“...", "—”‘?…’ Then “Wait", "here!” he said."], [(-1, 1, "SPOKEN"), (2, 5, "SPOKEN")]),
            (["«...", "—»「…！」"], [(-1, 1, "SPOKEN"), (2, 5, "SPOKEN")]),
        ):
            analyses = list(pq.iter_chunk_quote_analyses(chunks))
            self.assertEqual(expected_pauses, analyses[1].get("auto_quote_pauses"), chunks)
        eof_chunks = ["«...", "—»「…！」"]
        self.assert_pause_reply(eof_chunks[1], [spoken("—»"), spoken("…！")], True, before=("«...", [spoken("«...")]))
        self.assert_pause_reply(eof_chunks[1], [spoken("—»"), *narrated("…！")], False, before=("«...", [spoken("«...")]))
        # Touching and reversed guillemet open tails keep the cut closer out of the following speech.
        touch_guil = list(pq.iter_chunk_quote_analyses(["«...", "—»«Wait", "here!» he said."]))[1]
        self.assertEqual([{"type": "NARRATOR", "text": "—»"}, {"type": "SPOKEN", "text": "Wait"}], touch_guil["regions"])
        rev_guil = list(pq.iter_chunk_quote_analyses(["«...", "—»‘?…’ Then »Warte", "hier!« sagte er."]))[1]
        self.assertEqual([{"type": "NARRATOR", "text": "—»‘?…’ Then"}, {"type": "SPOKEN", "text": "Warte"}], rev_guil["regions"])
        # Pause-only straight quotes after a guillemet cut still use the positional order check.
        swapped = [spoken("—»"), spoken("…!"), spoken("..."), *narrated("The door closed.")]
        self.assert_pause_reply('—»"...""…!" The door closed.', swapped, False, before=("«…", [spoken("«…")]))

        # Unclosed single-quoted following speech must not get a pause-only positional partition.
        unclosed_single = list(pq.iter_chunk_quote_analyses(["«...", "—»‘?…’ Then ‘Wait", "here!’ he said."]))[1]
        self.assertEqual([(-1, 1, "SPOKEN"), (2, 5, "SPOKEN")], unclosed_single.get("auto_quote_pauses"))
        self.assertNotIn("auto_quote_spans", unclosed_single)

        # Reject bogus open tails: no next chunk, unmatched closer, non-worded opener, nested opener, pause inside tail.
        self.assertNotIn("auto_quote_pauses", list(pq.iter_chunk_quote_analyses(["«...", "—»‘?…’ Then “Wait"]))[1])
        self.assertNotIn("auto_quote_pauses", list(pq.iter_chunk_quote_analyses(["«...", "—»‘?…’ Left.”", "Next."]))[1])
        self.assertNotIn("auto_quote_pauses", list(pq.iter_chunk_quote_analyses(["«...", "—»‘?…’ Then “", "Next."]))[1])
        self.assertNotIn("auto_quote_pauses", list(pq.iter_chunk_quote_analyses(["«...", "—»‘?…’ Then “Wait “In", "Next."]))[1])
        self.assertNotIn("auto_quote_pauses", list(pq.iter_chunk_quote_analyses(["«...", '—»‘?…’ Then x"Wait', 'here!"']))[1])
        inside_tail = list(pq.iter_chunk_quote_analyses(["«...", "—» Then “Wait ‘?…’", "here!” he said."]))[1]
        self.assertEqual([(-1, 1, "SPOKEN")], inside_tail.get("auto_quote_pauses"))

        # Real paragraph-padded worker + recovery summary with SYSTEM off and on.
        for system in (False, True):
            chunks = [PARA_A + " «...", "—»‘?…’ " + PARA_B + " Then “Wait", "here!” he said. " + PARA_C, PARA_D]
            good = [
                [*narrated(PARA_A), spoken("«...")],
                [spoken("—»"), spoken("‘?…’"), *narrated(PARA_B, "Then"), spoken("“Wait")],
                [spoken("here!”"), *narrated("he said. " + PARA_C)],
            ]
            bad = [good[0], [spoken("—»"), *narrated("‘?…’", PARA_B, "Then"), spoken("“Wait")], good[2]]
            calls = [0, 0, 0]

            def respond(prompt, chunks=chunks, calls=calls, bad=bad, good=good):
                idx = next(i for i, chunk in enumerate(chunks[:3]) if prompt.startswith(chunk))
                calls[idx] += 1
                return (bad if calls[idx] == 1 else good)[idx]

            harness = _Step1CancelHarness("\n\n".join(chunks), state_extra={"model_system": system})
            try:
                _, checkpoint, cancelled = harness.run_and_cancel(respond, cancel_after_chunks=3)
                self.assertTrue(cancelled)
                self.assertEqual([1, 2, 1], calls)
                self.assertEqual(["clean", "clean", "clean"], checkpoint["resolutions"])
                for label, batches, want_refusal in (("good", good, []), ("bad", bad, ["checkpoint.segmented"])):
                    for exact in (False, True):
                        mod = dict(checkpoint, segmented=sum(batches, []),
                                   segment_chunk_counts=list(map(len, batches)))
                        if exact:
                            mod.pop("segment_chunk_counts", None)
                        self.assertEqual(want_refusal, _refusal_fields(harness, mod), (system, label, exact))
            finally:
                harness.close()

    def assert_final_cut_roles(self, chunks, saved):
        from generate_script import build_final_generation_repair

        entries = [dict(row, speaker="ADA" if row["type"] == "SPOKEN" else "NARRATOR")
                   for rows in saved for row in rows]
        final = build_final_generation_repair(entries, "\n\n".join(chunks))
        self.assertFalse(final["unresolved"])
        self.assertEqual(final["entries"], entries)

    def test_possessive_before_cut_preserves_the_open_single_turn(self):
        tail = ["«…", "?!»‘…!’ My lamp went out.", "I left.’ Ada said."]
        for middle in ("I saw Tess’ hands.", "Chris’ coat fell.", "The boys’ room was dark.",
                       "’twas late.", "We don’t know.", "I saw Tess’ hands. It’s late."):
            for prefix in (["‘Listen.", middle], ["‘Listen. " + middle], ["Ada began. ‘Listen.", middle]):
                chunks = [*prefix, *tail]
                analysis = list(pq.iter_chunk_quote_analyses(chunks))[-2]
                self.assertTrue(analysis["chunk_quote_context"]["enclosing_speech"], chunks)
                self.assertNotIn("auto_quote_spans", analysis, chunks)

        chunks = ["‘Listen.", "I saw Tess’ hands.", *tail]
        good = [[spoken("Listen.")], [spoken(chunks[1])], [spoken("«…")],
                [spoken("?!‘…!’ My lamp went out.")], [spoken("I left."), *narrated("Ada said.")]]
        wrong = [spoken("?!"), spoken("‘…!’"), *narrated("My lamp went out.")]
        for system in (False, True):
            with self.subTest(system=system):
                saved, resolutions = self.get_worker_batches(chunks, good, system=system, retry=wrong, retry_index=3)
                self.assertEqual(saved, good)
                self.assert_worker_recovery(chunks, [*good[:3], wrong, good[4]], resolutions, exact=False, counted=False)
                self.assert_worker_recovery(chunks, saved, resolutions, exact=False)
                self.assert_final_cut_roles(chunks, saved)
                retained = [[spoken(chunks[0])], good[1], good[2], [spoken(chunks[3])],
                            [spoken("I left.’"), *narrated("Ada said.")]]
                self.assert_worker_recovery(chunks, retained, resolutions)
                retained[3] = wrong
                self.assert_worker_recovery(chunks, retained, resolutions, exact=False, counted=False)

        for prefix in (["‘Listen.", "I saw Tess’ Ada said."], ["‘Listen. I saw Tess’ she said."]):
            chunks = [*prefix, *tail[:2], "The boys’ coats fell."]
            analysis = list(pq.iter_chunk_quote_analyses(chunks))[-2]
            self.assertFalse(analysis["chunk_quote_context"]["enclosing_speech"], chunks)
            self.assertTrue(worker.validate_segment_for_params(chunks[-2], wrong, self.params, analysis)["passed"])
            narrated_pause = [spoken("?!"), *narrated("‘…!’", "My lamp went out.")]
            result = worker.validate_segment_for_params(chunks[-2], narrated_pause, self.params, analysis)
            self.assertFalse(result["passed"])

    def test_successive_possessives_and_cut_closer_boundaries(self):
        from tests.test_issue_3250_3098_step1_recovery import (
            PARA_A, PARA_B, PARA_C, PARA_D, _Step1CancelHarness, _refusal_fields,
        )

        # Any number of successive possessives (2, 3, 5, mixed contractions/elisions,
        # curly and straight) keep enclosing speech active across a split pause.
        tail = ["«…", "?!»‘…!’ My lamp went out.", "I left.’ Ada said."]
        phrases = (
            "As I stood by the door, I saw Tess’ hands holding Chris’ coat.",
            "As I stood by the door, I saw Tess’ hands holding Chris’ coat and James’ hat.",
            "As I stood by the door, I saw Tess’ hands holding Chris’ coat, James’ hat, Gus’ bag, and Bess’ lamp.",
            "As I don’t know why Tess’ hands held Chris’ coat in rock ’n’ roll near James’ hat, it’s cold.",
        )
        for phrase in phrases:
            for chunks in (["‘Listen.", phrase, *tail], ["‘Listen. " + phrase, *tail],
                           ["Intro.", "Ada began. ‘Listen. " + phrase, *tail]):
                analysis = list(pq.iter_chunk_quote_analyses(chunks))[-2]
                self.assertTrue(analysis["chunk_quote_context"]["enclosing_speech"], chunks)
                self.assertNotIn("auto_quote_spans", analysis, chunks)

        # Possessive after the cut pause and straight single-quote multiple possessives.
        after_poss = ["‘Listen.", "I saw Tess’ hands holding Chris’ coat.", "«…",
                      "?!»‘…!’ My lamp went out in Bess’ hall.", "I left.’ Ada said."]
        self.assertTrue(list(pq.iter_chunk_quote_analyses(after_poss))[3]["chunk_quote_context"]["enclosing_speech"])
        straight_multi = ["'Listen.", "I saw Tess' hands holding Chris' coat and James' hat.",
                          "«…", "?!»‘…!’ My lamp went out.", "I left.' Ada said."]
        self.assertTrue(list(pq.iter_chunk_quote_analyses(straight_multi))[3]["chunk_quote_context"]["enclosing_speech"])

        # Short worker + recovery + final repair for 2 and 5 possessives (SYSTEM off and on).
        wrong = [spoken("?!"), spoken("‘…!’"), *narrated("My lamp went out.")]
        for phrase in (phrases[0], phrases[2]):
            chunks = ["‘Listen.", phrase, *tail]
            good = [[spoken("Listen.")], [spoken(phrase)], [spoken("«…")],
                    [spoken("?!‘…!’ My lamp went out.")], [spoken("I left."), *narrated("Ada said.")]]
            for system in (False, True):
                with self.subTest(phrase=phrase[:45], system=system):
                    saved, resolutions = self.get_worker_batches(chunks, good, system=system, retry=wrong, retry_index=3)
                    self.assertEqual(saved, good)
                    self.assert_worker_recovery(chunks, [*good[:3], wrong, good[4]], resolutions, exact=False, counted=False)
                    self.assert_worker_recovery(chunks, saved, resolutions, exact=False)
                    self.assert_final_cut_roles(chunks, saved)

        # Paragraph-padded admission, cancellation, and counted/exact recovery for 2 possessives.
        for system in (False, True):
            chunks = ["‘" + PARA_A, phrases[0] + " " + PARA_B, PARA_D + " «…",
                      "?!»‘…!’ My lamp went out. " + PARA_C, PARA_A + " I left.’ Ada said.", PARA_D]
            good = [[spoken(PARA_A)], [spoken(chunks[1])], [spoken(PARA_D), spoken("«…")],
                    [spoken("?!‘…!’ My lamp went out. " + PARA_C)], [spoken(PARA_A + " I left."), *narrated("Ada said.")]]
            bad = [*good[:3], [spoken("?!"), spoken("‘…!’"), *narrated("My lamp went out. " + PARA_C)], good[4]]
            calls = [0] * 5

            def respond(prompt, chunks=chunks, calls=calls, bad=bad, good=good):
                idx = next(i for i, chunk in enumerate(chunks[:5]) if prompt.startswith(chunk))
                calls[idx] += 1
                return (bad if calls[idx] == 1 else good)[idx]

            harness = _Step1CancelHarness("\n\n".join(chunks), state_extra={"model_system": system})
            try:
                _, checkpoint, cancelled = harness.run_and_cancel(respond, cancel_after_chunks=5)
                self.assertTrue(cancelled)
                self.assertEqual([1, 1, 1, 2, 1], calls)
                for label, batches, want in (("good", good, []), ("bad", bad, ["checkpoint.segmented"])):
                    for exact in (False, True):
                        mod = dict(checkpoint, segmented=sum(batches, []),
                                   segment_chunk_counts=list(map(len, batches)))
                        if exact:
                            mod.pop("segment_chunk_counts", None)
                        self.assertEqual(want, _refusal_fields(harness, mod), (system, label, exact))
            finally:
                harness.close()

        # True-closer + reporting-tag controls (period closer, 1st possessive tag, 2nd possessive tag).
        for middle in ("I saw Tess.’ Ada said.", "I saw Tess’ Ada said.", "I saw Tess’ hands holding Chris’ Ada said."):
            chunks = ["‘Listen.", middle, *tail[:2], "The boys’ coats fell."]
            analysis = list(pq.iter_chunk_quote_analyses(chunks))[3]
            self.assertFalse(analysis["chunk_quote_context"]["enclosing_speech"], middle)
            self.assertIn("auto_quote_spans", analysis, middle)
        # Second possessive with reporting tag AFTER the cut pause still closes after the pause.
        after_tag = ["‘Listen.", "I saw Tess’ hands.", "«…", "?!»‘…!’ My lamp went out.", "I saw Chris’ Ada said."]
        self.assertTrue(list(pq.iter_chunk_quote_analyses(after_tag))[3]["chunk_quote_context"]["enclosing_speech"])

        # Each possessive asks for a reporting tag at most twice, over any number of them.
        stress = ["‘Listen.", "Tess’ hands " * 50 + "held the coat.", *tail]
        with patch_family(PASS_QUALITY_FAMILY, "_is_mixed_sibling_reporting_tag", wraps=pq._is_mixed_sibling_reporting_tag) as tag_spy:
            stress_analyses = list(pq.iter_chunk_quote_analyses(stress))
        self.assertTrue(stress_analyses[3]["chunk_quote_context"]["enclosing_speech"])
        self.assertLessEqual(tag_spy.call_count, 105)
        deep = ["‘Listen.", "Tess’ hands " * 1200 + "held the coat.", *tail]
        self.assertTrue(list(pq.iter_chunk_quote_analyses(deep))[3]["chunk_quote_context"]["enclosing_speech"])

    def test_cut_pause_and_single_closer_mutation_boundaries(self):
        # Enclosing single speech with a worded paired quote after the cut keeps cut_closer inactive.
        enc_paired = ["‘Listen.", "«…", "?!»‘…!’ “Run!” he cried.", "I left.’ Ada said."]
        enc_analysis = list(pq.iter_chunk_quote_analyses(enc_paired))[2]
        self.assertTrue(enc_analysis["chunk_quote_context"]["enclosing_speech"])
        self.assertEqual("?!", enc_analysis["regions"][0]["text"])

        # 2-char leading cut half puts cut_closer at index 1, affecting guillemet direction and check_cut_word_roles.
        two_char = ["«…", ".»‘?…’ Then «Warte", "hier!»"]
        two_analysis = list(pq.iter_chunk_quote_analyses(two_char))[1]
        self.assertEqual([{"type": "NARRATOR", "text": ".»‘?…’ Then"}, {"type": "SPOKEN", "text": "Warte"}],
                         two_analysis["regions"])
        self.assertEqual(1, two_analysis["final_depth"])
        self.assertTrue(two_analysis.get("check_cut_word_roles"))

        # Closed worded quote after cut has cut_closer >= 0 with depth 0: do not set check_cut_word_roles.
        closed_after = list(pq.iter_chunk_quote_analyses(["«...", "—»‘?…’ Then “I” he said."]))[1]
        self.assertEqual(0, closed_after["final_depth"])
        self.assertNotIn("check_cut_word_roles", closed_after)

        # Reopened single turn: closer at index 0 of next chunk closes cleanly; blank line before closer blocks it.
        idx0 = list(pq.iter_chunk_quote_analyses(["«...", "—»‘?…’ Then ‘Come\n\n‘Right", "’ Ada whispered."]))
        self.assertEqual(1, idx0[1]["final_depth"])
        self.assertTrue(idx0[1].get("check_cut_word_roles"))
        self.assertEqual(0, idx0[2]["final_depth"])
        self.assertEqual([spoken("’"), *narrated("Ada whispered.")], idx0[2]["regions"])
        blank_after = list(pq.iter_chunk_quote_analyses(
            ["«...", "—»‘?…’ Then ‘Come\n\n‘Right", "inside.\n\nOther.’ Ada whispered."]))
        self.assertNotEqual("‘", blank_after[1].get("final_outer_opener"))
        self.assertNotIn("check_cut_word_roles", blank_after[1])
        # Direct carried single turn also stops at blank line in chunk 2.
        carried_blank = pq.analyze_outer_quote_regions(
            "inside.\n\nOther.’ Ada whispered.", initial_depth=1, initial_outer_opener="‘", allow_open_end=True)
        self.assertEqual(1, carried_blank["final_depth"])
        # Single unclosed single quote is not a reopened multi-paragraph turn.
        one_single = list(pq.iter_chunk_quote_analyses(["«...", "—»‘?…’ Then ‘Come", "inside.’ Ada whispered."]))[1]
        self.assertNotEqual("‘", one_single.get("final_outer_opener"))
        self.assertNotIn("check_cut_word_roles", one_single)

        # Non-zero chunk offset: a paired quote in chunk 0 must not bleed into chunk 1's opener offset,
        # and a long chunk with a closer past the 500-char local span limit still closes in the tail slice.
        prior_pair = ["Mara heard “Go!” here.", "Ada said ‘I saw Tess’ as she left.",
                      "The boys’ coats. «…", "?!»‘…!’ The latch fell."]
        self.assertFalse(list(pq.iter_chunk_quote_analyses(prior_pair))[3]["chunk_quote_context"]["enclosing_speech"])
        long_same_chunk = ["Intro.", "‘Listen. I saw Tess’ " + ("a " * 260) + "«…» Done.’ Ada said.",
                           "«…", "?!»‘…!’ The latch fell."]
        sc_analysis = list(pq.iter_chunk_quote_analyses(long_same_chunk))[3]
        self.assertFalse(sc_analysis["chunk_quote_context"]["enclosing_speech"])
        self.assertIn("auto_quote_spans", sc_analysis)

        # Masked `‘…’s` is not an unclosed single-quote opener.
        masked_fail = ["‘…’s odd.", "«...", "—»‘?…’ The latch fell."]
        mf_analysis = list(pq.iter_chunk_quote_analyses(masked_fail))[2]
        self.assertFalse(mf_analysis["chunk_quote_context"]["enclosing_speech"])
        self.assertIn("auto_quote_spans", mf_analysis)

        # Index >= 2 with opener + possessive inside `before` uses exact `offset - len(before) - 1`.
        idx2_before = ["Intro.", "‘Look here. I saw Tess’ hands. «…", "?!»‘…!’ My lamp went out.", "I left.’ Ada said."]
        idx2_analysis = list(pq.iter_chunk_quote_analyses(idx2_before))[2]
        self.assertTrue(idx2_analysis["chunk_quote_context"]["enclosing_speech"])
        self.assertNotIn("auto_quote_spans", idx2_analysis)

        # `word_regions` with empty required pauses (cut half only) still refuses wrong word roles in legacy recovery.
        no_inner = ["«...", "—» Then “Come\n\n“Right", "inside.” Ada whispered."]
        good_no = [[spoken("«...")], [spoken("—»"), *narrated("Then"), spoken("Come"), spoken("Right")],
                   [spoken("inside."), *narrated("Ada whispered.")]]
        bad_no = [good_no[0], [spoken("—»"), *narrated("Then", "Come"), spoken("Right")], good_no[2]]
        for system in (False, True):
            self.params.model_system = system
            decisions = worker.get_step1_quote_decisions(no_inner, self.params)
            res = [d[1] or "clean" for d in decisions]
            self.assert_worker_recovery(no_inner, bad_no, res, exact=False, counted=False)
            self.assert_worker_recovery(no_inner, good_no, res, exact=True, counted=True)

        # Direct _get_pause_mismatch checks for source_label offset and extra words past narration length.
        regions = [{"type": "NARRATOR", "text": "—» Then"}, {"type": "SPOKEN", "text": "Come", "source_label": "Ada"}]
        lbl_rows = [spoken("—»"), *narrated("Then"), {"type": "SPOKEN", "text": "Come", "source_label": "Ada"}]
        self.assertIsNone(pq._get_pause_mismatch(
            "—» Then Ada: “Come", lbl_rows, [(-1, 1, "SPOKEN")], False, regions, word_regions=regions))
        bad_lbl = [spoken("—»"), *narrated("Then"), {"type": "NARRATOR", "text": "Come", "source_label": "Ada"}]
        self.assertEqual(2, pq._get_pause_mismatch(
            "—» Then Ada: “Come", bad_lbl, [(-1, 1, "SPOKEN")], False, regions, word_regions=regions))
        extra_rows = [spoken("?!»"), spoken("My lamp went out extra.")]
        self.assertEqual(1, pq._get_pause_mismatch(
            "?!» My lamp went out.", extra_rows, [(-1, 2, "SPOKEN")], False,
            [spoken("?!» My lamp went out.")], word_regions=[spoken("?!» My lamp went out.")]))

    def test_phase2_survivor_boundaries(self):

        # The turn is found once, whichever chunk holds its opener and its possessives.
        tail = ["«…", "?!»‘…!’ My lamp went out.", "I left.’ Ada said."]
        for chunks in (
            ["‘Listen. " + "Tess’ hands " * 50 + "held the coat.", *tail],
            ["‘First.", "Done.’ ‘Second. " + "Tess’ hands " * 50 + "held the coat.", *tail],
            ["Intro.", "‘Listen. " + "Tess’ hands " * 50 + "«…", "?!»‘…!’ My lamp went out.", "I left.’ Ada said."],
        ):
            with patch_family(PASS_QUALITY_FAMILY, "_is_mixed_sibling_reporting_tag", wraps=pq._is_mixed_sibling_reporting_tag) as tag_spy:
                analyses = list(pq.iter_chunk_quote_analyses(chunks))
            self.assertTrue(analyses[-2]["chunk_quote_context"]["enclosing_speech"], chunks[0][:25])
            self.assertLessEqual(tag_spy.call_count, 160)

        # Non-zero offset AND non-zero start with overlapping bits (24 and 8) for both local spans and failed openers.
        bit_chunk0 = "a" * 23  # next chunk offset == 24 (0b11000)
        bit_failed = [bit_chunk0, "x “Go!” ‘Listen.", "I saw Tess’ as she left. The boys’ coats.",
                      "«…", "?!»‘…!’ The latch fell."]
        self.assertFalse(list(pq.iter_chunk_quote_analyses(bit_failed))[-1]["chunk_quote_context"]["enclosing_speech"])
        bit_span = [bit_chunk0, "x “Go!” ‘I saw Tess’ as she left.", "The boys’ coats. «…", "?!»‘…!’ The latch fell."]
        self.assertFalse(list(pq.iter_chunk_quote_analyses(bit_span))[-1]["chunk_quote_context"]["enclosing_speech"])
        bit_span_open = [bit_chunk0, "x aaaaa ‘I saw Tess’ hands.", "«…", "?!»‘…!’ My lamp went out.", "I left.’ Ada said."]
        self.assertTrue(list(pq.iter_chunk_quote_analyses(bit_span_open))[3]["chunk_quote_context"]["enclosing_speech"])
        nz_open = ["Intro.", "Ada began. ‘Listen.", "I saw Tess’ hands.", *tail]
        self.assertTrue(list(pq.iter_chunk_quote_analyses(nz_open))[-2]["chunk_quote_context"]["enclosing_speech"])
        nz_closed = ["Mara heard “Go!” here.", "Ada began. ‘Listen.", "I saw Tess’ as she left. The boys’ coats.",
                     "«…", "?!»‘…!’ The latch fell."]
        self.assertFalse(list(pq.iter_chunk_quote_analyses(nz_closed))[-1]["chunk_quote_context"]["enclosing_speech"])

        # Reopened single turn: 3 paragraphs (>256 chars), straight-then-curly mismatch, and a closer on either side
        # of `_SINGLE_QUOTE_MAX_SPAN`, which does not limit the search for the end of a carried turn.
        three_para = ["«...", "—»‘?…’ Then ‘One " + ("a " * 130) + "\n\n‘Two\n\n‘Three", "done.’ Ada whispered."]
        tp_analyses = list(pq.iter_chunk_quote_analyses(three_para))
        self.assertTrue(tp_analyses[1].get("check_cut_word_roles"))
        self.assertEqual(1, tp_analyses[1]["final_depth"])
        self.assertEqual(0, tp_analyses[2]["final_depth"])
        mix_dir = list(pq.iter_chunk_quote_analyses(["«...", "—»‘?…’ Then 'Come\n\n‘Right", "inside.' Ada whispered."]))[1]
        self.assertNotIn("check_cut_word_roles", mix_dir)
        at_500 = list(pq.iter_chunk_quote_analyses(["«...", "—»‘?…’ Then ‘Come\n\n‘Right", "a" * 500 + "’"]))
        self.assertTrue(at_500[1].get("check_cut_word_roles"))
        self.assertEqual(0, at_500[2]["final_depth"])
        at_501 = list(pq.iter_chunk_quote_analyses(["«...", "—»‘?…’ Then ‘Come\n\n‘Right", "a" * 501 + "’"]))
        self.assertTrue(at_501[1].get("check_cut_word_roles"))
        self.assertEqual(0, at_501[2]["final_depth"])
        direct_500 = pq.analyze_outer_quote_regions("a" * 500 + "’", initial_depth=1, initial_outer_opener="‘", allow_open_end=True)
        self.assertEqual(0, direct_500["final_depth"])
        direct_501 = pq.analyze_outer_quote_regions("a" * 501 + "’", initial_depth=1, initial_outer_opener="‘", allow_open_end=True)
        self.assertEqual(0, direct_501["final_depth"])
        # initial_depth == 1 guard (0 and 2 must not trigger carried single-quote closer).
        d0_single = pq.analyze_outer_quote_regions("“Hi’", initial_depth=0, initial_outer_opener="‘", allow_open_end=True)
        self.assertEqual(1, d0_single["final_depth"])
        d2_single = pq.analyze_outer_quote_regions("” done.’", initial_depth=2, initial_outer_opener="‘", allow_open_end=True)
        self.assertEqual(1, d2_single["final_depth"])

        # check_cut_word_roles requires non-empty regions and depth == 1 (not depth == 2).
        empty_reg = list(pq.iter_chunk_quote_analyses(["‘Listen.", "«…", "?!» My lamp went out.", "I left.’ Ada said."]))[2]
        self.assertEqual([], empty_reg["regions"])
        self.assertNotIn("check_cut_word_roles", empty_reg)
        depth2 = list(pq.iter_chunk_quote_analyses(["«...", "—»‘?…’ “Hi.” Then “Come «inner", "done.»”"]))[1]
        self.assertEqual(2, depth2["final_depth"])
        self.assertNotIn("check_cut_word_roles", depth2)

        # _get_pause_mismatch: separate_labels `and` vs `or`, 2-word label offset (2 + 2 vs 2 << 2),
        # narrator offset (narration 1..2 where 2-1 != 2^1), and >256-word narrator row (value equality vs `is not`).
        two_lbl_regions = [
            {"type": "NARRATOR", "text": "—» Then she"},
            {"type": "SPOKEN", "text": "Come", "source_label": "Miss Ada"},
            {"type": "SPOKEN", "text": "Stay", "source_label": "Ben"},
            {"type": "NARRATOR", "text": "and waited by the tall iron gate"},
        ]
        two_lbl_rows = [
            spoken("—»"),
            *narrated("Then she"),
            {"type": "SPOKEN", "text": "Come", "source_label": "Miss Ada"},
            spoken("Ben Stay"),
            *narrated("and waited by the tall iron gate"),
        ]
        self.assertIsNone(pq._get_pause_mismatch(
            "—» Then she Miss Ada: “Come” Ben: “Stay” and waited by the tall iron gate",
            two_lbl_rows, [(-1, 1, "SPOKEN")], False, two_lbl_regions, word_regions=two_lbl_regions))
        mid_narr_regions = [
            {"type": "NARRATOR", "text": "—» Wait"},
            {"type": "SPOKEN", "text": "Come"},
            {"type": "NARRATOR", "text": "she"},
            {"type": "SPOKEN", "text": "now"},
        ]
        mid_narr_rows = [spoken("—»"), *narrated("Wait"), spoken("Come"), *narrated("she"), spoken("now")]
        self.assertIsNone(pq._get_pause_mismatch(
            "—» Wait Come she now", mid_narr_rows, [(-1, 1, "SPOKEN")], False, mid_narr_regions,
            word_regions=mid_narr_regions))
        long_narr = " ".join(["word"] * 260)
        self.assertIsNone(pq._get_pause_mismatch(
            "—» " + long_narr, [spoken("—»"), *narrated(long_narr)], [(-1, 1, "SPOKEN")], False,
            narrated("—» " + long_narr), word_regions=narrated("—» " + long_narr)))

    def test_reopened_turn_after_cut_checks_pause_and_neighbor_roles(self):
        for opener, closer in ("“”", "‘’", "''", "«»", "»«", '""', "「」"):
            chunks = ["«...", f"—»‘?…’ Then {opener}Come\n\n{opener}Right", f"inside.{closer} Ada whispered."]
            # Step 1 retains literal single marks and strips paired speech delimiters.
            left, right = (opener, closer) if opener in ("‘", "'") else ("", "")
            middle = [spoken("—»"), spoken("‘?…’"), *narrated("Then"), spoken(left + "Come"), spoken(left + "Right")]
            good = [[spoken("«...")], middle, [spoken("inside." + right), *narrated("Ada whispered.")]]
            _, analysis, ending = pq.iter_chunk_quote_analyses(chunks)
            self.assertEqual([(-1, 1, "SPOKEN"), (2, 5, "SPOKEN")], analysis.get("auto_quote_pauses"))
            self.assertEqual(opener, analysis.get("final_outer_opener"))
            if opener in ("‘", "'"):
                self.assertEqual(middle[-2:], analysis["regions"][-2:])
                self.assertEqual(good[2], ending["regions"])
            self.assertEqual(1, analysis["final_depth"])
            for system in (False, True):
                with self.subTest(opener=opener, system=system):
                    self.params.model_system = system
                    result = worker.validate_segment_for_params(chunks[1], middle, self.params, analysis)
                    self.assertTrue(result["passed"], result["findings"])
                    retry = [middle[0], *narrated("‘?…’"), *middle[2:]]
                    saved, resolutions = self.get_worker_batches(chunks, good, system=system, retry=retry, retry_index=1)
                    self.assertEqual(saved, good)
                    self.assert_worker_recovery(chunks, saved, resolutions)
                    self.assert_final_cut_roles(chunks, saved)
                    for at in range(1, 5):
                        wrong = list(middle)
                        wrong[at] = dict(wrong[at], type="SPOKEN" if at == 2 else "NARRATOR")
                        result = worker.validate_segment_for_params(chunks[1], wrong, self.params, analysis)
                        self.assertFalse(result["passed"], at)
                        self.assert_worker_recovery(chunks, [good[0], wrong, good[2]], resolutions,
                                                    exact=False, counted=False)

        # A printed label can occupy a separate narrator row in an old
        # checkpoint. A literal SYSTEM row keeps its own recovery policy.
        for system in (False, True):
            self.params.model_system = system
            for source, middle, last in (
                ("—»「…！」 Then 「待って", [spoken("—»"), spoken("…！"), *narrated("Then"), spoken("待って")],
                 ("よ！」と叫んだ。", [spoken("よ！"), *narrated("と叫んだ。")])),
                ("—»‘?…’\n\nQuest complete.\n\nThen “Come",
                 [spoken("—»"), spoken("‘?…’"), {"type": "SYSTEM", "text": "Quest complete."},
                  *narrated("Then"), spoken("Come")], ("inside.” Ada said.", [spoken("inside."), *narrated("Ada said.")])),
            ):
                chunks = ["«...", source, last[0]]
                rows = [[spoken("«...")], middle, last[1]]
                decisions = worker.get_step1_quote_decisions(chunks, self.params)
                resolutions = [item[1] or "clean" for item in decisions]
                self.assert_worker_recovery(chunks, rows, resolutions)
                middle[-2] = dict(middle[-2], type="SPOKEN")
                self.assert_worker_recovery(chunks, rows, resolutions, exact=False, counted=False)

    def test_cut_scan_stops_before_the_turn_and_keeps_initial_depth(self):

        chunks = ["«...", "—»‘?…’ Then “Come\n\n“Right", "inside.” Ada whispered."]
        with patch_family(PASS_QUALITY_FAMILY, "get_single_quoted_speech_spans", wraps=pq.get_single_quoted_speech_spans) as scan:
            analysis = list(pq.iter_chunk_quote_analyses(chunks))[1]
        self.assertEqual([(-1, 1, "SPOKEN"), (2, 5, "SPOKEN")], analysis.get("auto_quote_pauses"))
        self.assertIn("«...—»‘?…’ Then ", [call.args[0] for call in scan.call_args_list])
        # A split inside a parent turn can start on the pause itself.
        nested = list(pq.iter_chunk_quote_analyses(
            ["«...", "—»‘?…’ I left.", "Yes.”"], initial_depth=1, initial_outer_opener="“"))
        self.assertTrue(nested[1]["chunk_quote_context"]["enclosing_speech"])
        self.assertNotIn("auto_quote_spans", nested[1])
        self.assertFalse(pq._has_worded_paired_quote("“Come\n\nThen\n\n“Right"))
        for body, after in (("‘Come\n\n‘Right", "No closer."), ("‘Come\n\n'Right", "inside.’"),
                            ("‘Come, Ada said.\n\n‘Right", "inside.’"), ("‘Come\n\nThen\n\n‘Right", "inside.’"),
                            ("“Come\n\nThen\n\n“Right", "inside.”")):
            analysis = list(pq.iter_chunk_quote_analyses(["«...", "—»‘?…’ Then " + body, after]))[1]
            self.assertNotIn("check_cut_word_roles", analysis, body)

    def test_cut_pause_enclosing_and_open_tail_boundaries(self):
        # Direct analyze_outer_quote_regions defaults and guards.
        plain_ctx = pq.analyze_outer_quote_regions("Hello.")["chunk_quote_context"]
        self.assertEqual("", plain_ctx["previous_tail"])
        self.assertEqual("", plain_ctx["next_head"])
        self.assertIs(False, plain_ctx["enclosing_speech"])
        self.assertIs(False, list(pq.iter_chunk_quote_analyses(["Hello."]))[0]["chunk_quote_context"]["enclosing_speech"])
        self.assertIs(
            False,
            list(pq.iter_chunk_quote_analyses(
                ["“Look here.", "«...", "—»‘?…’ And then I left.", "Done.”"], auto_quote_roles=False
            ))[2]["chunk_quote_context"]["enclosing_speech"],
        )
        direct_open = pq.analyze_outer_quote_regions("—»‘?…’ The latch fell.", previous_tail="«...")
        self.assertIn("auto_quote_spans", direct_open)
        self.assertIs(False, direct_open["chunk_quote_context"]["enclosing_speech"])
        self.assertEqual([{"type": "NARRATOR", "text": "—"}, {"type": "SPOKEN", "text": "‘?…’ The latch fell."}],
                         pq._get_original_analysis(direct_open)["regions"])
        unmarked = pq.analyze_outer_quote_regions("Hello.", initial_depth=1, unmarked_start=True)
        self.assertIs(True, unmarked["chunk_quote_context"]["unmarked_start"])
        legacy_off = pq.analyze_outer_quote_regions(
            "—»‘?…’ Then “Wait", previous_tail="«...", next_head="here!” he said.", auto_quote_roles=False)
        self.assertEqual([{"type": "NARRATOR", "text": "—"}, {"type": "SPOKEN", "text": "‘?…’ Then Wait"}],
                         legacy_off["regions"])
        carried_depth = pq.analyze_outer_quote_regions(
            "—»‘?…’ Then “Wait", initial_depth=1, initial_outer_opener="“",
            previous_tail="«...", next_head="here!” he said.")
        self.assertEqual([{"type": "SPOKEN", "text": "—‘?…’ Then Wait"}], carried_depth["regions"])
        non_guil_closer = pq.analyze_outer_quote_regions("—” Then “Wait", previous_tail="“...", next_head="here!”")
        self.assertTrue(any(r["code"] == "ignored_unmatched_close_quote" for r in non_guil_closer["repairs"]))

        # Reversed guillemets, multi-char leading halves, large offsets, closed worded, and paragraph continuations.
        rev_cut = list(pq.iter_chunk_quote_analyses(["»...", "—«‘?…’ Then “Wait", "here!” he said."]))[1]
        self.assertEqual([{"type": "NARRATOR", "text": "—«‘?…’ Then"}, {"type": "SPOKEN", "text": "Wait"}],
                         rev_cut["regions"])
        long_cut = list(pq.iter_chunk_quote_analyses(["«...", "...»«Wait", "here!» he said."]))[1]
        self.assertEqual([{"type": "NARRATOR", "text": "...»"}, {"type": "SPOKEN", "text": "Wait"}], long_cut["regions"])
        big_half = "." * 257 + "»"
        big_cut = list(pq.iter_chunk_quote_analyses(["«...", big_half + "‘?…’ Then »Warte", "hier!« sagte er."]))[1]
        self.assertEqual([{"type": "NARRATOR", "text": big_half + "‘?…’ Then"}, {"type": "SPOKEN", "text": "Warte"}],
                         big_cut["regions"])
        closed_one = list(pq.iter_chunk_quote_analyses(["«...", "—»‘?…’ Then “I” he said."]))[1]
        self.assertEqual([{"type": "NARRATOR", "text": "—»‘?…’ Then"}, {"type": "SPOKEN", "text": "I"},
                          {"type": "NARRATOR", "text": "he said."}], closed_one["regions"])
        cont_worded = list(pq.iter_chunk_quote_analyses(["«...", "—»‘?…’ Then “Run!\n\n“…” “Wait", "here!”"]))[1]
        self.assertEqual({"type": "NARRATOR", "text": "—»‘?…’ Then"}, cont_worded["regions"][0])
        for glued_chunks in (
            ["«...", '—»Then "...""…!"'],
            ["«...", "—»Hey“…”"],
            ["«...", "—»‘?…’ “Run!\n\n“Go!\n\nShe left.” Tail."],
        ):
            self.assertEqual({"type": "NARRATOR", "text": "—"},
                             list(pq.iter_chunk_quote_analyses(glued_chunks))[1]["regions"][0], glued_chunks)
        zero_open = list(pq.iter_chunk_quote_analyses(["«...", '—»"I…', 'here!" he said.']))[1]
        self.assertEqual([{"type": "NARRATOR", "text": "—»"}, {"type": "SPOKEN", "text": "I…"}], zero_open["regions"])

        # Open worded tails: touching leading, 1-letter words, no-word straight/curly tails, broken mid-chunk opener.
        touch_open = list(pq.iter_chunk_quote_analyses(["«...", "—»“Wait", "here!” he said."]))[1]
        self.assertEqual([(-1, 1, "SPOKEN")], touch_open.get("auto_quote_pauses"))
        for chunks in (
            ["«...", "—»‘?…’ Then “I", "here!” he said."],
            ["«...", '—»‘?…’ Then "I', 'here!" he said.'],
        ):
            self.assertEqual([(-1, 1, "SPOKEN"), (2, 5, "SPOKEN")],
                             list(pq.iter_chunk_quote_analyses(chunks))[1].get("auto_quote_pauses"), chunks)
        for bad_chunks in (
            ["«...", '—»‘?…’ Then "…', "Next."],
            ["«...", "—»‘?…’ Then“", "Next."],
            ["«...", "—»‘?…’ “Run!\n\n“Go!\n\nShe left.” Tail.", "Next."],
        ):
            bad_analysis = list(pq.iter_chunk_quote_analyses(bad_chunks))[1]
            self.assertNotIn("auto_quote_pauses", bad_analysis, bad_chunks)
        padded_inside = list(pq.iter_chunk_quote_analyses(["«...", "—» Then “Wait ‘ ?… ’", "here!” he said."]))[1]
        self.assertEqual([(-1, 1, "SPOKEN")], padded_inside.get("auto_quote_pauses"))
        elided_pause = list(pq.iter_chunk_quote_analyses(["«...", "—»\n\nGive ‘em all ‘?…’ “Wait", "\n\nNext.”"]))[1]
        self.assertEqual([(-1, 1, "SPOKEN"), (17, 20, "SPOKEN")], elided_pause.get("auto_quote_pauses"))
        elided_open = list(pq.iter_chunk_quote_analyses(["«...", "—»\n\nGive ‘em all ‘?…’ “Wait ‘a’", "\n\nNext.”"]))[1]
        self.assertEqual([(-1, 1, "SPOKEN")], elided_open.get("auto_quote_pauses"))
        elided_same_para = list(pq.iter_chunk_quote_analyses(["«...", "—» Give ‘em all ‘?…’"]))[1]
        self.assertEqual([(-1, 1, "SPOKEN")], elided_same_para.get("auto_quote_pauses"))
        elided_para_break = list(pq.iter_chunk_quote_analyses(["«...", "—»\n\nGive ‘em all ‘?…’\n\n“Wait", "here!”"]))[1]
        self.assertEqual([(-1, 1, "SPOKEN"), (17, 20, "SPOKEN")], elided_para_break.get("auto_quote_pauses"))
        elided_tail_none = list(pq.iter_chunk_quote_analyses(["«...", "—» ‘a’\n\nGive ‘em all ‘?…’"]))[1]
        self.assertEqual([(-1, 1, "SPOKEN"), (21, 24, "SPOKEN")], elided_tail_none.get("auto_quote_pauses"))
        scene_text = "—» ‘One\n\n***\n\n“?…” Two.’ 'Hi.'"
        self.assertEqual([(-1, 1, "SPOKEN")],
                         pq.analyze_outer_quote_regions(scene_text, previous_tail="«...", mixed_siblings=True)
                         .get("auto_quote_pauses"))
        self.assertEqual([(-1, 1, "SPOKEN"), (14, 17, "SPOKEN")],
                         pq.analyze_outer_quote_regions(scene_text, previous_tail="«...", mixed_siblings=False)
                         .get("auto_quote_pauses"))

        # Single-quote, German, and index-0/large-index enclosing carry boundaries.
        for enclosed_chunks in (
            ["'Look here.", "Still talking.", "«...", "—»‘?…’ And then I left.", "Done.' he said."],
            ["'Look here.", " '?…'", "«...", "—»‘?…’ And then I left.", "Done.' he said."],
            ["‘Look here.", "‘?…’", "«...", "—»‘?…’ And then I left.", "Done.’ he said."],
            ["‘Look here.", "‘He said to ‘Bob’ then left.’", "«...", "—»‘?…’ And then I left.", "Done.’ he said."],
            ["‘Look here.", "Don’t stop.", "«...", "—»‘?…’ And then I left.", "Done.’ he said."],
            ["‘Look here.", "That was all.’‘Next", "«...", "—»‘?…’ And then I left.", "Done.’ he said."],
            ["“«...", "—»‘?…’ And then I left.", "Done.”"],
            ["“Look here.", "Still talking. «...", "—»‘?…’ And then I left.", "Done.” he said."],
            ["„Look here.", "He read “Title” and left. «...", "—»‘?…’ And then I left.", "Done.“"],
        ):
            target = len(enclosed_chunks) - 2
            self.assertNotIn("auto_quote_spans", list(pq.iter_chunk_quote_analyses(enclosed_chunks))[target],
                             enclosed_chunks)
        for open_chunks in (
            ["‘Look here.", "’ he said.", "«...", "—»‘?…’ The latch fell."],
            ["‘Look here.", "‘?…’ That was all.’ he said.", "«...", "—»‘?…’ The latch fell."],
            ["‘Look here.", "‘?…’’ he said.", "«...", "—»‘?…’ The latch fell."],
            ["‘Look here.", "'Open Done.’", "«...", "—»‘?…’ The latch fell."],
            ["„Look here.", "Done.“", "«...", "—»‘?…’ The latch fell."],
        ):
            self.assertIn("auto_quote_spans", list(pq.iter_chunk_quote_analyses(open_chunks))[-1], open_chunks)
        first_with_tail = next(pq.iter_chunk_quote_analyses(["—»‘?…’ The latch fell."], previous_tail="«..."))
        self.assertIn("auto_quote_spans", first_with_tail)
        many_chunks = ["A."] * 256 + ["«...", "—»‘?…’ The latch fell."]
        self.assertIn("auto_quote_spans", list(pq.iter_chunk_quote_analyses(many_chunks))[-1])

    def test_reopened_turn_carries_role_check_through_closing_chunk(self):
        import copy
        import three_pass_generate as worker

        def speak(text):
            return {"type": "SPOKEN", "text": text}

        def narr(text):
            return {"type": "NARRATOR", "text": text}

        def check_batches(chunks, batches, resolutions, *, exact=True, counted=True):
            self.assert_worker_recovery(chunks, batches, resolutions, exact=exact, counted=counted)

        # All six quote conventions: split-pause chunk carries role check to the closing chunk.
        for pair_name, opener, closer in (
            ("curly-double", "“", "”"),
            ("curly-single", "‘", "’"),
            ("straight-double", '"', '"'),
            ("fwd-guil", "«", "»"),
            ("rev-guil", "»", "«"),
            ("cjk", "「", "」"),
        ):
            def conv(text, o=opener, z=closer):
                return text.replace("“", o).replace("”", z)

            chunks = list(map(conv, [
                "«...",
                "—»‘?…’ Then “Wait.\n\n“Come",
                "inside!” Ada whispered.",
                "Afterward the hall was still.",
            ]))
            good = [
                [speak("«...")],
                [speak("—»"), speak("‘?…’"), narr("Then"), speak(conv("“Wait.")), speak(conv("“Come"))],
                [speak(conv("inside!”")), narr("Ada whispered.")],
                [narr("Afterward the hall was still.")],
            ]
            if opener != "‘":
                for row in good[1][-2:]:
                    row["text"] = row["text"][1:]
                good[2][0]["text"] = good[2][0]["text"][:-1]
            analyses = list(pq.iter_chunk_quote_analyses(chunks))
            self.assertTrue(analyses[1].get("check_cut_word_roles"), pair_name)
            self.assertTrue(analyses[1].get("carry_cut_word_roles"), pair_name)
            self.assertTrue(analyses[2].get("check_cut_word_roles"), pair_name)
            self.assertNotIn("carry_cut_word_roles", analyses[2], pair_name)
            self.assertIs(True, analyses[2]["chunk_quote_context"]["carried_cut_word_roles"], pair_name)
            self.assertNotIn("unverified_carried_ranges", analyses[2], pair_name)
            self.assertNotIn("unverified_open_end", analyses[2], pair_name)
            self.assertIs(False, analyses[3]["chunk_quote_context"]["carried_cut_word_roles"], pair_name)
            self.assertNotIn("check_cut_word_roles", analyses[3], pair_name)

            bad_close = copy.deepcopy(good)
            bad_close[2][0]["type"] = "NARRATOR"
            bad_tag = copy.deepcopy(good)
            bad_tag[2][1]["type"] = "SPOKEN"
            decisions = worker.get_step1_quote_decisions(chunks[:3], self.params, analyses[:3])
            resolutions = [item[1] or "clean" for item in decisions]

            for system in (False, True):
                self.params.model_system = system
                self.assertTrue(worker.validate_segment_for_params(chunks[2], good[2], self.params, analyses[2])["passed"], (pair_name, system))
                check_batches(chunks[:3], good[:3], resolutions, exact=True, counted=True)
                for label, bad in (("close", bad_close), ("tag", bad_tag)):
                    report = worker.validate_segment_for_params(chunks[2], bad[2], self.params, analyses[2])
                    self.assertFalse(report["passed"], (pair_name, system, label))
                    check_batches(chunks[:3], bad[:3], resolutions, exact=False, counted=False)
                if opener != "‘":
                    ret_good = copy.deepcopy(good)
                    ret_good[2][0]["text"] += closer
                    ret_bad = copy.deepcopy(ret_good)
                    ret_bad[2][0]["type"] = "NARRATOR"
                    # Live gate rejects a retained closer delimiter, while legacy checkpoint recovery accepts valid roles and refuses flipped ones.
                    check_batches(chunks[:3], ret_good[:3], resolutions, exact=True, counted=True)
                    self.assertFalse(worker.validate_segment_for_params(chunks[2], ret_bad[2], self.params, analyses[2])["passed"], (pair_name, system, "ret-bad"))
                    check_batches(chunks[:3], ret_bad[:3], resolutions, exact=False, counted=False)

        # Multi-chunk continuations propagate carry_cut_word_roles through every intermediate chunk to the closer.
        for pair_name, opener, closer in (
            ("curly-double", "“", "”"),
            ("straight-double", '"', '"'),
            ("fwd-guil", "«", "»"),
            ("rev-guil", "»", "«"),
            ("cjk", "「", "」"),
        ):
            def conv(text, o=opener, z=closer):
                return text.replace("“", o).replace("”", z)

            chunks = list(map(conv, [
                "«...",
                "—»‘?…’ Then “Wait.\n\n“Come",
                "down the stone stair slowly.",
                "quietly past the dark arch.",
                "inside!” Ada said.",
                "Silence followed.",
            ]))
            good = [
                [speak("«...")],
                [speak("—»"), speak("‘?…’"), narr("Then"), speak("Wait."), speak("Come")],
                [speak("down the stone stair slowly.")],
                [speak("quietly past the dark arch.")],
                [speak("inside!"), narr("Ada said.")],
            ]
            analyses = list(pq.iter_chunk_quote_analyses(chunks))
            for idx in (1, 2, 3):
                self.assertTrue(analyses[idx].get("check_cut_word_roles"), (pair_name, idx))
                self.assertTrue(analyses[idx].get("carry_cut_word_roles"), (pair_name, idx))
                self.assertNotIn("unverified_open_end", analyses[idx], (pair_name, idx))
            self.assertTrue(analyses[4].get("check_cut_word_roles"), pair_name)
            self.assertNotIn("carry_cut_word_roles", analyses[4], pair_name)
            self.assertIs(False, analyses[5]["chunk_quote_context"]["carried_cut_word_roles"], pair_name)
            decisions = worker.get_step1_quote_decisions(chunks[:5], self.params, analyses[:5])
            resolutions = [item[1] or "clean" for item in decisions]
            for system in (False, True):
                self.params.model_system = system
                check_batches(chunks[:5], good, resolutions, exact=True, counted=True)
                for flip_idx in (2, 3, 4):
                    bad = copy.deepcopy(good)
                    bad[flip_idx][0]["type"] = "NARRATOR"
                    self.assertFalse(worker.validate_segment_for_params(chunks[flip_idx], bad[flip_idx], self.params, analyses[flip_idx])["passed"], (pair_name, system, flip_idx))
                    check_batches(chunks[:5], bad, resolutions, exact=False, counted=False)

        # model_system=True with an actual SYSTEM notice row keeps carried_cut_word_roles and still refuses a flipped closer.
        sys_chunks = ["«...", "—»‘?…’ Then ‘Wait.\n\n‘Come", "inside!’ [ALERT] Ada said."]
        sys_analyses = list(pq.iter_chunk_quote_analyses(sys_chunks))
        sys_good = [
            [speak("«...")],
            [speak("—»"), speak("‘?…’"), narr("Then"), speak("‘Wait."), speak("‘Come")],
            [speak("inside!’"), {"type": "SYSTEM", "text": "[ALERT]"}, narr("Ada said.")],
        ]
        sys_bad = copy.deepcopy(sys_good)
        sys_bad[2][0]["type"] = "NARRATOR"
        self.params.model_system = True
        sys_decisions = worker.get_step1_quote_decisions(sys_chunks, self.params, sys_analyses)
        sys_labels = [item[1] for item in sys_decisions]
        sys_resolutions = [item[1] or "clean" for item in sys_decisions]
        self.assertTrue(worker.validate_segment_for_params(sys_chunks[2], sys_good[2], self.params, sys_analyses[2])["passed"])
        self.assertFalse(worker.validate_segment_for_params(sys_chunks[2], sys_bad[2], self.params, sys_analyses[2])["passed"])
        for label, batches, want in (("good", sys_good, True), ("bad", sys_bad, False)):
            saved = sum(batches, [])
            for counted in (False, True):
                counts = list(map(len, batches)) if counted else None
                self.assertIs(
                    want,
                    pq.is_completed_prefix_matching(
                        saved, sys_chunks, 3, auto_quote_roles=True, model_system=True,
                        segment_controls=self.params, quote_resolutions=sys_labels,
                        resolutions=sys_resolutions, segment_chunk_counts=counts),
                    (label, counted))
        # Direct control-less legacy prefix match fails closed when a SYSTEM row occupies a checked cut chunk.
        self.assertFalse(pq.is_completed_prefix_matching(sum(sys_bad, []), sys_chunks, 3, auto_quote_roles=True, model_system=True))
        self.params.model_system = False

        # Exact recovery with unverified_carried_ranges or SYSTEM mode boundaries.
        blank_chunks = ["«...", "—»‘?…’ Then “Wait.\n\n“Come", "more words.\n\nUnmarked next paragraph.", "Afterward."]
        blank_analyses = list(pq.iter_chunk_quote_analyses(blank_chunks))
        self.assertTrue(blank_analyses[2].get("check_cut_word_roles"))
        self.assertEqual([(13, len(blank_chunks[2]))], blank_analyses[2].get("unverified_carried_ranges"))
        self.assertNotIn("carry_cut_word_roles", blank_analyses[2])
        self.assertIs(False, blank_analyses[3]["chunk_quote_context"]["carried_cut_word_roles"])
        blank_good = [
            [speak("«...")],
            [speak("—»"), speak("‘?…’"), narr("Then"), speak("Wait."), speak("Come")],
            [speak("more words."), narr("Unmarked next paragraph.")],
        ]
        blank_flip_first = copy.deepcopy(blank_good)
        blank_flip_first[2][0]["type"] = "NARRATOR"
        blank_decisions = worker.get_step1_quote_decisions(blank_chunks[:3], self.params, blank_analyses[:3])
        blank_res = [item[1] or "clean" for item in blank_decisions]
        for system in (False, True):
            self.params.model_system = system
            self.assertFalse(worker.validate_segment_for_params(blank_chunks[2], blank_flip_first[2], self.params, blank_analyses[2])["passed"])
            # Recovery must not reject an unverified carried range as if its role were settled.
            check_batches(blank_chunks[:3], blank_good, blank_res, exact=True, counted=True)
        self.params.model_system = False

        # Stop-carry and direct-API guards: enclosing_speech, auto_quote_roles=False, depth != 1, unverified_open_end.
        poss_chunks = ["‘Listen.", "Tess’ hands held a coat.", "«…", "?!»‘…!’ My lamp went out.", "I left.’ Ada said."]
        poss_analyses = list(pq.iter_chunk_quote_analyses(poss_chunks))
        self.assertTrue(poss_analyses[3].get("check_cut_word_roles"))
        self.assertNotIn("carry_cut_word_roles", poss_analyses[3])
        self.assertIs(False, poss_analyses[4]["chunk_quote_context"]["carried_cut_word_roles"])
        self.assertTrue(worker.validate_segment_for_params(
            poss_chunks[4], [speak("I left."), narr("Ada said.")], self.params, poss_analyses[4])["passed"])

        plain_carried = pq.analyze_outer_quote_regions("inside!” Ada said.", initial_depth=1, initial_outer_opener="“", unmarked_start=True)
        self.assertIs(False, plain_carried["chunk_quote_context"]["carried_cut_word_roles"])
        self.assertNotIn("check_cut_word_roles", plain_carried)
        auto_off = pq.analyze_outer_quote_regions(
            "more words.", initial_depth=1, allow_open_end=True, initial_outer_opener="“", unmarked_start=True,
            auto_quote_roles=False, carried_cut_word_roles=True)
        self.assertNotIn("check_cut_word_roles", auto_off)
        self.assertNotIn("carry_cut_word_roles", auto_off)
        self.assertTrue(auto_off.get("unverified_open_end"))
        self.assertEqual([(0, len("more words."))], auto_off.get("unverified_carried_ranges"))
        depth2 = pq.analyze_outer_quote_regions(
            "more words.", initial_depth=2, allow_open_end=True, initial_outer_opener="“", unmarked_start=True,
            carried_cut_word_roles=True)
        self.assertNotIn("check_cut_word_roles", depth2)
        self.assertNotIn("carry_cut_word_roles", depth2)
        self.assertTrue(depth2.get("unverified_open_end"))
        unver_cont = pq.analyze_outer_quote_regions(
            "more words.", initial_depth=1, allow_open_end=True, initial_outer_opener="“", unmarked_start=True,
            unverified_continuation=True, carried_cut_word_roles=True)
        self.assertTrue(unver_cont.get("check_cut_word_roles"))
        self.assertTrue(unver_cont.get("unverified_open_end"))
        self.assertNotIn("carry_cut_word_roles", unver_cont)
        # Empty regions with carried_roles set carry_cut_word_roles without check_cut_word_roles.
        empty_carry = pq.analyze_outer_quote_regions(
            "   ", initial_depth=1, allow_open_end=True, initial_outer_opener="“", carried_cut_word_roles=True)
        self.assertNotIn("check_cut_word_roles", empty_carry)
        self.assertTrue(empty_carry.get("carry_cut_word_roles"))
        # Marked open turn does not set unverified_open_end; depth == 2 and prior carried_ranges both stop carry.
        marked_open = pq.analyze_outer_quote_regions(
            "Wait", initial_depth=1, allow_open_end=True, initial_outer_opener="“", unmarked_start=False)
        self.assertNotIn("unverified_open_end", marked_open)
        nested_depth2 = pq.analyze_outer_quote_regions(
            "x 「nested", initial_depth=1, allow_open_end=True, initial_outer_opener="“", carried_cut_word_roles=True)
        self.assertEqual(2, nested_depth2["final_depth"])
        self.assertNotIn("carry_cut_word_roles", nested_depth2)
        reopened_after_carried = pq.analyze_outer_quote_regions(
            'more words.\n\nUnmarked!" "Next', initial_depth=1, allow_open_end=True,
            initial_outer_opener='"', unmarked_start=True, carried_cut_word_roles=True)
        self.assertEqual(1, reopened_after_carried["final_depth"])
        self.assertNotIn("unverified_open_end", reopened_after_carried)
        self.assertTrue(reopened_after_carried.get("unverified_carried_ranges"))
        self.assertNotIn("carry_cut_word_roles", reopened_after_carried)

    def test_phase2_round5_survivor_boundaries(self):
        # carried_roles requires `auto_quote_roles is True` and `initial_depth == 1`.
        auto_one = pq.analyze_outer_quote_regions(
            "more words.", initial_depth=1, allow_open_end=True, initial_outer_opener="“", unmarked_start=True,
            auto_quote_roles=1, carried_cut_word_roles=True)
        self.assertNotIn("check_cut_word_roles", auto_one)
        self.assertNotIn("carry_cut_word_roles", auto_one)
        self.assertTrue(auto_one.get("unverified_open_end"))
        depth0 = pq.analyze_outer_quote_regions(
            "“Wait", initial_depth=0, allow_open_end=True, carried_cut_word_roles=True)
        self.assertNotIn("check_cut_word_roles", depth0)
        self.assertNotIn("carry_cut_word_roles", depth0)

        # iter_chunk_quote_analyses starts with carry_cut_roles=False even when initial_depth=1.
        init_analyses = list(pq.iter_chunk_quote_analyses(
            ["Wait.” Ada said."], initial_depth=1, initial_outer_opener="“"))
        self.assertIs(False, init_analyses[0]["chunk_quote_context"]["carried_cut_word_roles"])
        self.assertNotIn("check_cut_word_roles", init_analyses[0])

        # Legacy model_system=True ordinary recovery folds text when checking cut-word roles.
        fold_chunks = ["«...", "—»‘?…’ Then “Wait.\n\n“Come", "inside…!” Ada said."]
        fold_good = [
            {"type": "SPOKEN", "text": "«..."},
            {"type": "SPOKEN", "text": "—»"},
            {"type": "SPOKEN", "text": "‘?…’"},
            {"type": "NARRATOR", "text": "Then"},
            {"type": "SPOKEN", "text": "Wait."},
            {"type": "SPOKEN", "text": "Come"},
            {"type": "SPOKEN", "text": "inside...!”"},
            {"type": "NARRATOR", "text": "Ada said."},
        ]
        fold_bad = [dict(row) for row in fold_good]
        fold_bad[-2]["type"] = "NARRATOR"
        self.assertIs(True, pq.is_completed_prefix_matching(
            fold_good, fold_chunks, 3, auto_quote_roles=True, model_system=True))
        self.assertIs(False, pq.is_completed_prefix_matching(
            fold_bad, fold_chunks, 3, auto_quote_roles=True, model_system=True))

    def test_reopened_single_turn_possessives_and_exact_system_recovery(self):
        import bracket_roles
        import three_pass_generate as worker

        def speak(text):
            return {"type": "SPOKEN", "text": text}

        def narr(text):
            return {"type": "NARRATOR", "text": text}

        # High finding: plural possessives in a reopened single-quoted closing chunk must not
        # end the carried speech early on live gating, worker retries, final repair, or recovery.
        for label, op, cl, chunk3, good_spoken, good_narr, bad_spoken, bad_narr in (
            ("curly-guards-excl", "‘", "’",
             "when the guards’ watch ends!’ Idris whispered.",
             "when the guards’ watch ends!’", "Idris whispered.",
             "when the guards’", "watch ends!’ Idris whispered."),
            ("curly-multi-poss", "‘", "’",
             "when the guards’ watch and the boys’ lanterns and writers’ notes and James’ map fail?’ Idris whispered.",
             "when the guards’ watch and the boys’ lanterns and writers’ notes and James’ map fail?’", "Idris whispered.",
             "when the guards’", "watch and the boys’ lanterns and writers’ notes and James’ map fail?’ Idris whispered."),
            ("straight-multi-poss", "'", "'",
             "when the guards' watch and the boys' lanterns don't hold 'em!' Idris whispered.",
             "when the guards' watch and the boys' lanterns don't hold 'em!'", "Idris whispered.",
             "when the guards'", "watch and the boys' lanterns don't hold 'em!' Idris whispered."),
            ("curly-comma-closer", "‘", "’",
             "when the guards’ captain said,’ Idris whispered.",
             "when the guards’ captain said,’", "Idris whispered.",
             "when the guards’", "captain said,’ Idris whispered."),
        ):
            chunks = ["«…", f"—»‘?…’ Then {op}Stay quiet.\n\n{op}Meet me", chunk3]
            analyses = list(pq.iter_chunk_quote_analyses(chunks))
            self.assertEqual(0, analyses[2]["final_depth"], label)
            self.assertEqual([speak(good_spoken), narr(good_narr)], analyses[2]["regions"], label)
            base_rows = [
                [speak("«…")],
                [speak("—»"), speak("‘?…’"), narr("Then"), speak(op + "Stay quiet."), speak(op + "Meet me")],
            ]
            good = [*base_rows, [speak(good_spoken), narr(good_narr)]]
            bad = [*base_rows, [speak(bad_spoken), narr(bad_narr)]]
            bad_stripped = [*base_rows, [speak(bad_spoken), narr(bad_narr.replace(cl, "", 1))]]
            for system in (False, True):
                with self.subTest(label=label, system=system):
                    self.params.model_system = system
                    decisions = worker.get_step1_quote_decisions(chunks, self.params, analyses)
                    resolutions = [item[1] or "clean" for item in decisions]
                    self.assertTrue(worker.validate_segment_for_params(chunks[2], good[2], self.params, analyses[2])["passed"])
                    self.assertFalse(worker.validate_segment_for_params(chunks[2], bad[2], self.params, analyses[2])["passed"])
                    self.assert_worker_recovery(chunks, good, resolutions, exact=True, counted=True)
                    self.assert_worker_recovery(chunks, bad, resolutions, exact=False, counted=False)
                    self.assert_worker_recovery(chunks, bad_stripped, resolutions, exact=False, counted=False)
                    # Exact-only recovery (both segment_chunk_counts and resolutions absent).
                    quote_res = [item[1] for item in decisions]
                    self.assertTrue(pq.is_completed_prefix_matching(
                        sum(good, []), chunks, 3, auto_quote_roles=self.params.auto_quote_roles,
                        model_system=system, segment_controls=self.params, quote_resolutions=quote_res))
                    self.assertFalse(pq.is_completed_prefix_matching(
                        sum(bad, []), chunks, 3, auto_quote_roles=self.params.auto_quote_roles,
                        model_system=system, segment_controls=self.params, quote_resolutions=quote_res))
                    self.assertFalse(pq.is_completed_prefix_matching(
                        sum(bad_stripped, []), chunks, 3, auto_quote_roles=self.params.auto_quote_roles,
                        model_system=system, segment_controls=self.params, quote_resolutions=quote_res))
                    if label == "curly-guards-excl":
                        saved, _ = self.get_worker_batches(chunks, good, system=system, retry=bad[2], retry_index=2)
                        self.assertEqual(good, saved)
                        self.assert_final_cut_roles(chunks, saved)
        self.params.model_system = False

        # A turn can end at offset 0 (`is None`, not falsy).
        zero_close = list(pq.iter_chunk_quote_analyses(["«…", "—»‘?…’ Then ‘Wait.\n\n‘Come", "’ Idris whispered."]))
        self.assertTrue(zero_close[1].get("check_cut_word_roles"))
        self.assertEqual([speak("’"), narr("Idris whispered.")], zero_close[2]["regions"])
        # Without a closer the chunk keeps main's reading, where a blank line ends a region.
        unclosed = pq.analyze_outer_quote_regions(
            "still talking\n\nNext paragraph", initial_depth=1, initial_outer_opener="‘", allow_open_end=True)
        self.assertEqual(2, len(unclosed["regions"]))

        # Medium finding: exact-only checkpoint recovery accepts a valid saved SYSTEM row after
        # the closer while still rejecting saved NARRATOR or SYSTEM rows on closing spoken words.
        self.params.model_system = True
        for pair_name, op, cl in (
            ("curly-double", "“", "”"),
            ("curly-single", "‘", "’"),
            ("straight-double", '"', '"'),
            ("fwd-guil", "«", "»"),
            ("rev-guil", "»", "«"),
            ("cjk", "「", "」"),
        ):
            chunks = ["«…", f"—»‘?…’ Then {op}Stay quiet.\n\n{op}Meet me", f"through the east gate!{cl} Idris whispered. Silence fell."]
            keep_l, keep_r = (op, cl) if op == "‘" else ("", "")
            base_rows = [
                [speak("«…")],
                [speak("—»"), speak("‘?…’"), narr("Then"), speak(keep_l + "Stay quiet."), speak(keep_l + "Meet me")],
            ]
            sys_after = [*base_rows, [speak("through the east gate!" + keep_r), {"type": "SYSTEM", "text": "Idris whispered."}, narr("Silence fell.")]]
            narr_inside = [*base_rows, [narr("through the east gate!" + keep_r), {"type": "SYSTEM", "text": "Idris whispered."}, narr("Silence fell.")]]
            sys_inside = [*base_rows, [{"type": "SYSTEM", "text": "through the east gate!" + keep_r}, narr("Idris whispered. Silence fell.")]]
            sys_cross = [*base_rows, [{"type": "SYSTEM", "text": f"through the east gate!{cl} Idris whispered."}, narr("Silence fell.")]]
            decisions = worker.get_step1_quote_decisions(chunks, self.params)
            quote_res = [item[1] for item in decisions]
            resolutions = [item[1] or "clean" for item in decisions]
            saved_after = bracket_roles.get_model_system_rows(sum(sys_after, []))
            saved_narr_in = bracket_roles.get_model_system_rows(sum(narr_inside, []))
            saved_sys_in = bracket_roles.get_model_system_rows(sum(sys_inside, []))
            saved_sys_cross = bracket_roles.get_model_system_rows(sum(sys_cross, []))
            with self.subTest(pair_name=pair_name):
                # Counted, uncounted+resolutions, and exact-only ALL accept valid SYSTEM row after closer.
                for res, counts in ((resolutions, list(map(len, sys_after))), (resolutions, None), (None, None)):
                    self.assertTrue(pq.is_completed_prefix_matching(
                        saved_after, chunks, 3, auto_quote_roles=self.params.auto_quote_roles,
                        model_system=True, segment_controls=self.params, quote_resolutions=quote_res,
                        resolutions=res, segment_chunk_counts=counts), (pair_name, res is not None, counts is not None))
                # Exact-only gives the live verdict for NARRATOR or SYSTEM on closing spoken words and
                # for mixed boundary rows (Round 7, Rule 15). Only a SYSTEM row that keeps a closing
                # single quote passes live; every other one is refused.
                analyses = list(pq.iter_chunk_quote_analyses(chunks))
                for bad_label, bad_rows, bad_saved in (("narr-in", narr_inside, saved_narr_in),
                                                       ("sys-in", sys_inside, saved_sys_in),
                                                       ("sys-cross", sys_cross, saved_sys_cross)):
                    live = worker.validate_segment_for_params(chunks[2], bad_rows[2], self.params, analyses[2])["passed"]
                    self.assertEqual(live, op == "‘" and bad_label != "narr-in", (pair_name, bad_label))
                    self.assertEqual(live, pq.is_completed_prefix_matching(
                        bad_saved, chunks, 3, auto_quote_roles=self.params.auto_quote_roles,
                        model_system=True, segment_controls=self.params, quote_resolutions=quote_res,
                        resolutions=None, segment_chunk_counts=None), (pair_name, bad_label))
                # Direct control-less exact prefix match agrees.
                self.assertTrue(pq.is_completed_prefix_matching(saved_after, chunks, 3, auto_quote_roles=True, model_system=True))
                self.assertEqual(op == "‘", pq.is_completed_prefix_matching(
                    saved_sys_in, chunks, 3, auto_quote_roles=True, model_system=True))

        # SYSTEM row after closer containing balanced literal quotes and folded punctuation also passes exact-only.
        lit_chunks = ["«…", "—»‘?…’ Then “Stay quiet.\n\n“Meet me", "through the east gate!” [Alert: guards’ “OK”…] Idris whispered."]
        lit_rows = bracket_roles.get_model_system_rows([
            speak("«…"), speak("—»"), speak("‘?…’"), narr("Then"), speak("Stay quiet."), speak("Meet me"),
            speak("through the east gate!"), {"type": "SYSTEM", "text": "[Alert: guards' “OK”...]"}, narr("Idris whispered."),
        ])
        lit_decisions = worker.get_step1_quote_decisions(lit_chunks, self.params)
        self.assertTrue(pq.is_completed_prefix_matching(
            lit_rows, lit_chunks, 3, auto_quote_roles=self.params.auto_quote_roles, model_system=True,
            segment_controls=self.params, quote_resolutions=[d[1] for d in lit_decisions]))
        self.params.model_system = False

        # Direct boundary guards on _row_matches_slice_role and _are_legacy_region_roles_matching.
        self.assertTrue(pq._row_matches_slice_role(narr("x y"), [None, None], ["x", "y"]))
        self.assertFalse(pq._row_matches_slice_role(narr("x y"), ["SPOKEN", "NARRATOR"]))
        self.assertFalse(pq._row_matches_slice_role(narr("x y"), ["SPOKEN", "NARRATOR"], ["x", "y"]))
        narr_first = [narr("Then"), speak("Hi")]
        self.assertTrue(pq._are_legacy_region_roles_matching(
            [{"type": "SYSTEM", "text": "Then"}, speak("Hi")], "Then “Hi”", narr_first, True,
            skip_system_rows=True))
        self.assertFalse(pq._are_legacy_region_roles_matching(
            [{"type": "SYSTEM", "text": "Then"}, speak("Hi")], "Then “Hi”", narr_first, True,
            skip_system_rows=False))
        self.assertFalse(pq._are_legacy_region_roles_matching(
            [speak("Hi"), speak("Then")], "Hi” Then", [speak("Hi"), narr("Then")], True,
            skip_system_rows=True))
        # Legacy range fallback (retained closing double quote) still rejects mixed boundary rows.
        dbl_chunks = ["«…", "—»‘?…’ Then “Stay quiet.\n\n“Meet me", "through the east gate!” Idris whispered."]
        dbl_bad_cross = [
            speak("«…"), speak("—»"), speak("‘?…’"), narr("Then"), speak("Stay quiet."), speak("Meet me"),
            speak("through the east"), narr("gate!” Idris whispered."),
        ]
        self.assertFalse(pq.is_completed_prefix_matching(dbl_bad_cross, dbl_chunks, 3, auto_quote_roles=True))

        # #3342 question-mark rewording control stays enforced.
        c3342 = ["Ada watched. “Who called…?” “…!” she said."]
        g3342 = [[narr("Ada watched."), speak("Who called…?"), speak("…!"), narr("she said.")]]
        b3342 = [[narr("Ada watched."), speak("Who called…!"), narr("she said.")]]
        d3342 = worker.get_step1_quote_decisions(c3342, self.params)
        r3342 = [item[1] or "clean" for item in d3342]
        self.assert_worker_recovery(c3342, g3342, r3342, exact=True, counted=True)
        self.assert_worker_recovery(c3342, b3342, r3342, exact=False, counted=False)

    def test_phase2_round6_survivor_boundaries(self):
        import bracket_roles
        import three_pass_generate as worker

        def speak(text):
            return {"type": "SPOKEN", "text": text}

        def narr(text):
            return {"type": "NARRATOR", "text": text}

        # L2234: carried single-quote closer requires `auto_quote_roles is True` (not truthy `1`).
        auto_one = pq.analyze_outer_quote_regions(
            "when the guards’ watch ends!’", initial_depth=1, initial_outer_opener="‘",
            allow_open_end=True, auto_quote_roles=1)
        self.assertEqual(1, auto_one["final_depth"])

        # Even without word metadata a single row cannot take both roles.
        mixed_regions = [speak("Hi"), narr("Then")]
        self.assertFalse(pq._row_matches_slice_role(narr("Hi Then"), ["SPOKEN", "NARRATOR"]))
        self.assertEqual((1, False), pq._get_region_checkpoint_match([narr("Hi Then")], 0, mixed_regions))
        self.assertFalse(pq._are_legacy_region_roles_matching([narr("Hi Then")], "Hi” Then", mixed_regions, False))
        self.assertFalse(pq._are_legacy_region_roles_matching(
            [{"type": "SYSTEM", "text": "Then"}, speak("Hi")], "Then “Hi”", [narr("Then"), speak("Hi")], True))

        # Round 7: a skipped SYSTEM row takes no region role, even at the start of a carried turn;
        # `_get_model_system_mismatch` checks its text instead (`_are_exact_system_rows_matching`).
        self.assertTrue(pq._are_legacy_region_roles_matching(
            [{"type": "SYSTEM", "text": "Hi"}, narr("Then")], "Hi” Then",
            [speak("Hi"), narr("Then")], True, skip_system_rows=True))

        # A SYSTEM row after a narrator row is accepted on exact-only recovery.
        self.params.model_system = True
        later_sys_chunks = [
            "«…",
            "—»‘?…’ Then “Stay quiet.\n\n“Meet me",
            "through the east gate!” Idris whispered. [ALERT]",
        ]
        later_sys_rows = bracket_roles.get_model_system_rows([
            speak("«…"), speak("—»"), speak("‘?…’"), narr("Then"), speak("Stay quiet."), speak("Meet me"),
            speak("through the east gate!"), narr("Idris whispered."), {"type": "SYSTEM", "text": "[ALERT]"},
        ])
        later_decisions = worker.get_step1_quote_decisions(later_sys_chunks, self.params)
        self.assertTrue(pq.is_completed_prefix_matching(
            later_sys_rows, later_sys_chunks, 3, auto_quote_roles=self.params.auto_quote_roles,
            model_system=True, segment_controls=self.params, quote_resolutions=[d[1] for d in later_decisions]))
        self.params.model_system = False

        # L7413: _check_legacy_range keeps model_system=False (no ellipsis folding) and respects `end` slice bound.
        self.assertIsNone(pq._check_legacy_range(
            [speak("Wait...!”")], 0, 1, ["“Wait…!”"], [{"checkpoint_regions": [speak("Wait…!")]}]))
        self.assertEqual(1, pq._check_legacy_range(
            [speak("Hi”"), narr("extra")], 0, 1, ["“Hi”"], [{"checkpoint_regions": [speak("Hi")]}]))

    def test_round7_carried_apostrophes_and_system_recovery_parity(self):
        def speak(text):
            return {"type": "SPOKEN", "text": text}

        def narr(text):
            return {"type": "NARRATOR", "text": text}

        def system(text):
            return {"type": "SYSTEM", "text": text}

        def opening(op):
            return ["«…", f"—»‘?…’ Then {op}Stay quiet.\n\n{op}Meet me"]

        def opening_rows(op, keep):
            return [[speak("«…")],
                    [speak("—»"), speak("‘?…’"), narr("Then"), speak(keep + "Stay quiet."), speak(keep + "Meet me")]]

        self.params.auto_quote_roles = worker.get_auto_quote_policy(worker.NATIVE_AUTO_QUOTE_PLAN)

        # High: a listed dialect elision or a plural possessive before punctuation does not end
        # a reopened single-quoted turn; the turn runs on to the real closer.
        for label, op, closing, early in (
            ("goin-curly", "‘", "when we’re goin’ past the east gate!’", "when we’re goin’"),
            ("goin-straight", "'", "when we're goin' past the east gate!'", "when we're goin'"),
            ("ol-curly", "‘", "past the ol’ east gate!’", "past the ol’"),
            ("comma-curly", "‘", "not the guards’, the captain’s watch ends!’", "not the guards’"),
            ("emdash-curly", "‘", "the guards’—no, the captain’s watch ends!’", "the guards’"),
            ("doin-straight", "'", "we were doin' fine by the east gate!'", "we were doin'"),
            ("nothin-capital", "‘", "Nothin’ waits past the east gate!’", "Nothin’"),
            ("an-curly", "‘", "bread an’ salt by the east gate!’", "bread an’"),
            ("o-curly", "‘", "a cup o’ tea by the east gate!’", "a cup o’"),
            ("wi-curly", "‘", "come wi’ me to the east gate!’", "come wi’"),
            ("th-straight", "'", "past th' east gate!'", "past th'"),
            ("semicolon-curly", "‘", "not the guards’; the captain’s watch ends!’", "not the guards’"),
            ("colon-curly", "‘", "ask the guards’: the captain’s watch ends!’", "ask the guards’"),
            ("paren-curly", "‘", "ask (the guards’) captain at the gate!’", "ask (the guards’"),
            ("ellipsis-curly", "‘", "the guards’… no, the captain’s watch ends!’", "the guards’"),
        ):
            chunks = [*opening(op), closing + " Idris whispered."]
            analyses = list(pq.iter_chunk_quote_analyses(chunks))
            with self.subTest(label=label):
                self.assertEqual([speak(closing), narr("Idris whispered.")], analyses[2]["regions"])
                good = [*opening_rows(op, op), [speak(closing), narr("Idris whispered.")]]
                bad = [*opening_rows(op, op),
                       [speak(early), narr(closing[len(early):].lstrip() + " Idris whispered.")]]
                self.params.model_system = False
                self.assertTrue(worker.validate_segment_for_params(chunks[2], good[2], self.params, analyses[2])["passed"])
                self.assertFalse(worker.validate_segment_for_params(chunks[2], bad[2], self.params, analyses[2])["passed"])
                decisions = worker.get_step1_quote_decisions(chunks, self.params, analyses)
                resolutions = [item[1] or "clean" for item in decisions]
                self.assert_worker_recovery(chunks, good, resolutions, exact=True, counted=True)
                self.assert_worker_recovery(chunks, bad, resolutions, exact=False, counted=False)
                if label in ("goin-curly", "comma-curly"):
                    saved, _ = self.get_worker_batches(chunks, good, system=False, retry=bad[2], retry_index=2)
                    self.assertEqual(good, saved)

        # Medium: counted, uncounted and exact-only recovery give the live model_system verdict
        # in both directions, including SYSTEM rows inside the carried turn.
        self.params.model_system = True

        def verdicts(chunks, rows):
            analyses = list(pq.iter_chunk_quote_analyses(chunks))
            for chunk, prior, analysis in zip(chunks[:-1], rows[:-1], analyses[:-1], strict=True):
                self.assertTrue(worker.validate_segment_for_params(chunk, prior, self.params, analysis)["passed"])
            live = worker.validate_segment_for_params(chunks[-1], rows[-1], self.params, analyses[-1])["passed"]
            decisions = worker.get_step1_quote_decisions(chunks, self.params, analyses)
            quote_res = [item[1] for item in decisions]
            resolutions = [item[1] or "clean" for item in decisions]
            saved = bracket_roles.get_model_system_rows(sum(rows, []))
            return live, [pq.is_completed_prefix_matching(
                saved, chunks, len(chunks), auto_quote_roles=True, model_system=True,
                segment_controls=self.params, quote_resolutions=quote_res, resolutions=res,
                segment_chunk_counts=counts)
                for res, counts in ((resolutions, list(map(len, rows))), (resolutions, None), (None, None))]

        for quote, op, cl in (("double", "“", "”"), ("single", "‘", "’")):
            keep = cl if quote == "single" else ""
            lead = op if quote == "single" else ""
            base = opening_rows(op, lead)
            cases = (
                ("lv-start", f"[Level Up!] through the east gate!{cl} Idris whispered.",
                 [system("[Level Up!]"), speak("through the east gate!" + keep), narr("Idris whispered.")], True),
                ("lv-middle", f"through [Level Up!] the east gate!{cl} Idris whispered.",
                 [speak("through"), system("[Level Up!]"), speak("the east gate!" + keep), narr("Idris whispered.")],
                 True),
                ("lv-after", f"through the east gate!{cl} [Level Up!] Idris whispered.",
                 [speak("through the east gate!" + keep), system("[Level Up!]"), narr("Idris whispered.")], True),
                ("sys-tag", f"through the east gate!{cl} Idris whispered.",
                 [speak("through the east gate!" + keep), system("Idris whispered.")], True),
                ("sys-close-keep", f"through the east gate!{cl} Idris whispered.",
                 [system("through the east gate!" + cl), narr("Idris whispered.")], quote == "single"),
                ("sys-close-strip", f"through the east gate!{cl} Idris whispered.",
                 [system("through the east gate!"), narr("Idris whispered.")], False),
                ("narr-close", f"through the east gate!{cl} Idris whispered.",
                 [narr("through the east gate!" + keep), narr("Idris whispered.")], False),
                ("lv-narr", f"[Level Up!] through the east gate!{cl} Idris whispered.",
                 [narr("[Level Up!] through the east gate!" + keep), narr("Idris whispered.")], False),
            )
            for label, chunk3, row3, expected in cases:
                with self.subTest(quote=quote, label=label):
                    live, got = verdicts([*opening(op), chunk3], [*base, row3])
                    self.assertEqual(expected, live)
                    self.assertEqual([live] * 3, got)
            # SYSTEM on paragraph 1 or 2 of a carried middle chunk (a reopened double quote) and
            # of the reopening chunk.
            middle = [*opening(op), f"at midnight.\n\n{op}Wait by the gate"]
            mid_cases = () if quote == "single" else (
                ("mid-p2-strip", [*base, [speak("at midnight."), system("Wait by the gate")]], False),
                ("mid-p2-keep", [*base, [speak("at midnight."), system(op + "Wait by the gate")]], True),
                ("mid-p1", [*base, [system("at midnight."), speak("Wait by the gate")]], True),
            )
            for label, rows, expected in (
                *mid_cases,
                ("open-p1-strip", [base[0], [speak("—»"), speak("‘?…’"), narr("Then"), system("Stay quiet."),
                                             speak(lead + "Meet me")]], False),
                ("open-p2-strip", [base[0], [speak("—»"), speak("‘?…’"), narr("Then"), speak(lead + "Stay quiet."),
                                             system("Meet me")]], False),
                ("open-p2-keep", [base[0], [speak("—»"), speak("‘?…’"), narr("Then"), speak(lead + "Stay quiet."),
                                            system(op + "Meet me")]], True),
            ):
                with self.subTest(quote=quote, label=label):
                    live, got = verdicts(middle[:len(rows)], rows)
                    self.assertEqual(expected, live)
                    self.assertEqual([live] * 3, got)

        # The real worker saves the LitRPG reply on its first call and every recovery format offers it.
        lv_chunks = [*opening("“"), "[Level Up!] through the east gate!” Idris whispered."]
        lv_rows = [*opening_rows("“", ""),
                   [system("[Level Up!]"), speak("through the east gate!"), narr("Idris whispered.")]]
        saved, resolutions = self.get_worker_batches(lv_chunks, lv_rows, system=True)
        self.assertEqual(lv_rows[2], saved[2])
        self.assert_worker_recovery(lv_chunks, [bracket_roles.get_model_system_rows(rows) for rows in saved],
                                    resolutions, exact=True, counted=True)
        self.params.model_system = False

        # Without SYSTEM rows the exact check keeps the region roles alone; with
        # `check_roles` off only the SYSTEM text is checked.
        plain = pq.analyze_outer_quote_regions("Hi” Then", initial_depth=1, initial_outer_opener="“")
        self.assertTrue(pq._are_exact_system_rows_matching(
            [speak("Hi"), narr("Then")], "Hi” Then", plain, True, check_roles=True))
        self.assertFalse(pq._are_exact_system_rows_matching(
            [narr("Hi"), narr("Then")], "Hi” Then", plain, True, check_roles=True))
        self.assertTrue(pq._are_exact_system_rows_matching(
            [narr("Hi"), narr("Then")], "Hi” Then", plain, True, check_roles=False))
        self.assertFalse(pq._are_exact_system_rows_matching(
            [system("Hi"), narr("Then")], "Hi” Then", plain, True, check_roles=False))
        self.assertTrue(pq._are_exact_system_rows_matching(
            [system("Hi”"), narr("Then")], "Hi” Then", plain, True, check_roles=False))
        # Without a SYSTEM row the helper leaves the text to the caller's exact word walk.
        self.assertTrue(pq._are_exact_system_rows_matching(
            [narr("Something else")], "Hi” Then", plain, True, check_roles=False))
        # The roles are read with the SYSTEM row's stray mark hidden: unmasked, `“` would
        # open speech over the narration after it.
        stray = "[Alert “]\n\nBob nodded."
        stray_plain = pq.analyze_outer_quote_regions(stray)
        stray_rows = [system("[Alert “]"), narr("Bob nodded.")]
        self.assertFalse(pq._are_legacy_region_roles_matching(
            stray_rows, stray, stray_plain["regions"], True, skip_system_rows=True))
        self.assertTrue(pq._are_exact_system_rows_matching(stray_rows, stray, stray_plain, True, check_roles=True))
        # Every smallest mask must pass (#3130 ties fail closed): here only the second
        # reading puts `Bob nodded.` inside a quote.
        tie = "Skill „Mill\"Mill\"„“» done\n\nBob nodded."
        tie_rows = [system("Skill „Mill\"Mill\"„“» done"), narr("Bob nodded.")]
        tie_plain = pq.analyze_outer_quote_regions(tie)
        views = pq.get_system_mask_views(pq.get_system_quote_analysis(tie, tie_rows, tie_plain, auto_quote_roles=True))
        self.assertEqual([True, False], [pq._are_legacy_region_roles_matching(
            tie_rows, tie, view["regions"], True, skip_system_rows=True) for view in views])
        self.assertFalse(pq._are_exact_system_rows_matching(tie_rows, tie, tie_plain, True, check_roles=True))
        self.assertTrue(pq._are_exact_system_rows_matching(tie_rows, tie, tie_plain, True, check_roles=False))

    def test_phase2_round7_survivor_boundaries(self):
        def speak(text):
            return {"type": "SPOKEN", "text": text}

        def narr(text):
            return {"type": "NARRATOR", "text": text}

        def system(text):
            return {"type": "SYSTEM", "text": text}

        # L7313: `_are_exact_system_rows_matching` must forward `auto_quote_roles`
        # to `get_system_quote_analysis` when `analysis` is not yet masked; here
        # only `auto_quote_roles=True` closes the carried single quote before
        # `Idris whispered.` after masking the stray mark in `[Alert “x]`.
        chunks = [
            "«…",
            "—»‘?…’ Then ‘Stay quiet.\n\n‘Meet me",
            "through the [Alert “x] east gate!’ Idris whispered.",
        ]
        good = [
            speak("through the"),
            system("[Alert “x]"),
            speak("east gate!’"),
            narr("Idris whispered."),
        ]
        bad = [
            speak("through the"),
            system("[Alert “x]"),
            speak("east gate!’"),
            speak("Idris whispered."),
        ]
        analysis = list(pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=True))[2]
        self.assertNotIn("system_masked_source", analysis)
        self.params.model_system = True
        try:
            self.assertTrue(worker.validate_segment_for_params(
                chunks[2], good, self.params, quote_analysis=analysis)["passed"])
            self.assertFalse(worker.validate_segment_for_params(
                chunks[2], bad, self.params, quote_analysis=analysis)["passed"])
        finally:
            self.params.model_system = False
        self.assertIs(True, pq._are_exact_system_rows_matching(good, chunks[2], analysis, True, check_roles=True))
        self.assertIs(False, pq._are_exact_system_rows_matching(good, chunks[2], analysis, False, check_roles=True))
        self.assertIs(False, pq._are_exact_system_rows_matching(good, chunks[2], analysis, None, check_roles=True))
        self.assertIs(False, pq._are_exact_system_rows_matching(bad, chunks[2], analysis, True, check_roles=True))
        self.assertIs(True, pq._are_exact_system_rows_matching(bad, chunks[2], analysis, False, check_roles=True))
        self.assertIs(True, pq._are_exact_system_rows_matching(bad, chunks[2], analysis, None, check_roles=True))
        prefix = [
            speak("«…"), speak("—»"), speak("‘?…’"), narr("Then"),
            speak("‘Stay quiet."), speak("‘Meet me"),
        ]
        self.assertTrue(pq.is_completed_prefix_matching(
            bracket_roles.get_model_system_rows(prefix + good), chunks, 3,
            auto_quote_roles=True, model_system=True))
        self.assertFalse(pq.is_completed_prefix_matching(
            bracket_roles.get_model_system_rows(prefix + bad), chunks, 3,
            auto_quote_roles=True, model_system=True))

    def test_round8_carried_closer_ranking_and_multimask_parity(self):
        def speak(text):
            return {"type": "SPOKEN", "text": text}

        def narr(text):
            return {"type": "NARRATOR", "text": text}

        def system(text):
            return {"type": "SYSTEM", "text": text}

        def opening(op):
            return ["«…", f"—»‘?…’ Then {op}Stay quiet.\n\n{op}Meet me"]

        def opening_rows(op):
            return [[speak("«…")],
                    [speak("—»"), speak("‘?…’"), narr("Then"), speak(op + "Stay quiet."), speak(op + "Meet me")]]

        self.params.auto_quote_roles = worker.get_auto_quote_policy(worker.NATIVE_AUTO_QUOTE_PLAN)
        self.params.model_system = False

        # High 1: local elisions, mid-phrase elisions, punctuation-ranked candidates, and ties.
        for label, op, chunk3, good3, bad3 in (
            ("goin-give-em", "‘", "when we’re goin’ to give ‘em a hand at the gate!’ Idris whispered.",
             [speak("when we’re goin’ to give ‘em a hand at the gate!’"), narr("Idris whispered.")],
             [speak("when we’re goin’"), narr("to give ‘em a hand at the gate!’ Idris whispered.")]),
            ("guards-give-em", "‘", "when the guards’ men give ‘em a hand at the gate!’ Idris whispered.",
             [speak("when the guards’ men give ‘em a hand at the gate!’"), narr("Idris whispered.")],
             [speak("when the guards’"), narr("men give ‘em a hand at the gate!’ Idris whispered.")]),
            ("goin-rock-n", "‘", "when we’re goin’ to rock ‘n roll at the gate!’ Idris whispered.",
             [speak("when we’re goin’ to rock ‘n roll at the gate!’"), narr("Idris whispered.")],
             [speak("when we’re goin’"), narr("to rock ‘n roll at the gate!’ Idris whispered.")]),
            ("stairs-comma-boys", "‘", "by the stairs’, he nodded, passing the boys’ tower.",
             [speak("by the stairs’"), narr(", he nodded, passing the boys’ tower.")],
             [speak("by the stairs’, he nodded, passing the boys’"), narr("tower.")]),
            ("guards-bang-boys", "‘", "to the guards’! He walked past the boys’ tower.",
             [speak("to the guards’"), narr("! He walked past the boys’ tower.")],
             [speak("to the guards’! He walked past the boys’"), narr("tower.")]),
            ("stairs-comma-ol", "‘", "by the stairs’, he nodded, passing the ol’ bridge.",
             [speak("by the stairs’"), narr(", he nodded, passing the ol’ bridge.")],
             [speak("by the stairs’, he nodded, passing the ol’"), narr("bridge.")]),
            ("goin-bang-boys", "‘", "and I’m goin’! He walked past the boys’ tower.",
             [speak("and I’m goin’"), narr("! He walked past the boys’ tower.")],
             [speak("and I’m goin’! He walked past the boys’"), narr("tower.")]),
            ("straight-stairs-comma-boys", "'", "by the stairs', he nodded, passing the boys' tower.",
             [speak("by the stairs'"), narr(", he nodded, passing the boys' tower.")],
             [speak("by the stairs', he nodded, passing the boys'"), narr("tower.")]),
            ("stairs-emdash-boys", "‘", "by the stairs’—he turned past the boys’ tower.",
             [speak("by the stairs’"), narr("—he turned past the boys’ tower.")],
             [speak("by the stairs’—he turned past the boys’"), narr("tower.")]),
            ("stairs-spaced-emdash-boys", "‘", "by the stairs’\u00a0— he turned past the boys’ tower.",
             [speak("by the stairs’"), narr("— he turned past the boys’ tower.")],
             [speak("by the stairs’\u00a0— he turned past the boys’"), narr("tower.")]),
            ("stairs-semi-boys", "‘", "by the stairs’; he turned past the boys’ tower.",
             [speak("by the stairs’"), narr("; he turned past the boys’ tower.")],
             [speak("by the stairs’; he turned past the boys’"), narr("tower.")]),
            ("stairs-colon-boys", "‘", "by the stairs’: he turned past the boys’ tower.",
             [speak("by the stairs’"), narr(": he turned past the boys’ tower.")],
             [speak("by the stairs’: he turned past the boys’"), narr("tower.")]),
            ("stairs-period-boys", "‘", "by the stairs’. He turned past the boys’ tower.",
             [speak("by the stairs’"), narr(". He turned past the boys’ tower.")],
             [speak("by the stairs’. He turned past the boys’"), narr("tower.")]),
            ("stairs-qmark-boys", "‘", "by the stairs’? He turned past the boys’ tower.",
             [speak("by the stairs’"), narr("? He turned past the boys’ tower.")],
             [speak("by the stairs’? He turned past the boys’"), narr("tower.")]),
            ("stairs-ellipsis-boys", "‘", "by the stairs’… He turned past the boys’ tower.",
             [speak("by the stairs’"), narr("… He turned past the boys’ tower.")],
             [speak("by the stairs’… He turned past the boys’"), narr("tower.")]),
            ("stairs-newline-boys", "‘", "by the stairs’, he nodded, passing the boys’\ntower.",
             [speak("by the stairs’"), narr(", he nodded, passing the boys’\ntower.")],
             [speak("by the stairs’, he nodded, passing the boys’"), narr("tower.")]),
            ("stairs-multi-mid", "‘", "by the stairs’, he crossed o’ th’ ol’ bridge wi’ bread an’ salt.",
             [speak("by the stairs’"), narr(", he crossed o’ th’ ol’ bridge wi’ bread an’ salt.")],
             [speak("by the stairs’, he crossed o’ th’ ol’ bridge wi’ bread an’"), narr("salt.")]),
            ("guards-bang-dq-elision", "‘", "to the guards’! He muttered, “We’re goin’ now.”",
             [speak("to the guards’"), narr("! He muttered,"), speak("We’re goin’ now.")],
             [speak("to the guards’! He muttered, “We’re goin’"), narr("now.”")]),
            ("guards-bang-boys-comma", "‘", "to the guards’! He passed the boys’, who waved.",
             [speak("to the guards’"), narr("! He passed the boys’, who waved.")],
             [speak("to the guards’! He passed the boys’"), narr(", who waved.")]),
            ("comma-then-tag", "‘", "not the guards’, the captain’s watch ends’ Idris whispered.",
             [speak("not the guards’, the captain’s watch ends’"), narr("Idris whispered.")],
             [speak("not the guards’"), narr(", the captain’s watch ends’ Idris whispered.")]),
            ("two-comma-then-tag", "‘", "not the guards’, the boys’, the captain’s watch ends’ Idris whispered.",
             [speak("not the guards’, the boys’, the captain’s watch ends’"), narr("Idris whispered.")],
             [speak("not the guards’, the boys’"), narr(", the captain’s watch ends’ Idris whispered.")]),
        ):
            chunks = [*opening(op), chunk3]
            analyses = list(pq.iter_chunk_quote_analyses(chunks))
            good = [*opening_rows(op), good3]
            bad = [*opening_rows(op), bad3]
            with self.subTest(label=label):
                self.assertIsNone(analyses[2].get("unverified_carried_ranges"))
                self.assertTrue(worker.validate_segment_for_params(chunks[2], good[2], self.params, analyses[2])["passed"])
                self.assertFalse(worker.validate_segment_for_params(chunks[2], bad[2], self.params, analyses[2])["passed"])
                decisions = worker.get_step1_quote_decisions(chunks, self.params, analyses)
                resolutions = [item[1] or "clean" for item in decisions]
                self.assert_worker_recovery(chunks, good, resolutions, exact=True, counted=True)
                self.assert_worker_recovery(chunks, bad, resolutions, exact=False, counted=False)
                if label in ("goin-give-em", "stairs-comma-boys", "guards-bang-boys"):
                    saved, _ = self.get_worker_batches(chunks, good, system=False, retry=bad[2], retry_index=2)
                    self.assertEqual(good, saved)

        # Untagged rank-1 tie marks the paragraph unverified; `good` passes live, counted, uncounted,
        # exact-only, and direct `expected=None` recovery (with retained single-quote closer before `,`).
        tie_chunks = [*opening("‘"), "by the stairs’, he passed the boys’, the guards’ tower."]
        tie_an = list(pq.iter_chunk_quote_analyses(tie_chunks))
        self.assertEqual([(0, len(tie_chunks[2]))], tie_an[2].get("unverified_carried_ranges"))
        tie_good = [*opening_rows("‘"), [speak("by the stairs’"), narr(", he passed the boys’, the guards’ tower.")]]
        self.assertTrue(worker.validate_segment_for_params(tie_chunks[2], tie_good[2], self.params, tie_an[2])["passed"])
        tie_dec = worker.get_step1_quote_decisions(tie_chunks, self.params, tie_an)
        tie_res = [item[1] or "clean" for item in tie_dec]
        self.assert_worker_recovery(tie_chunks, tie_good, tie_res, exact=True, counted=True)
        self.assertTrue(pq.is_completed_prefix_matching(sum(tie_good, []), tie_chunks, 3, auto_quote_roles=True))
        # `_get_single_closer_checkpoint_words` allows the `’` / `,` split without dropping punctuation.
        self.assertIn(pq._get_single_closer_checkpoint_words,
                      [pair[0] for pair in pq._iter_checkpoint_word_variants(tie_chunks[2])])
        self.assertFalse(pq.is_completed_prefix_matching(
            sum([*opening_rows("‘"), [speak("by the stairs’"), narr("x he passed the boys’, the guards’ tower.")]], []),
            tie_chunks, 3, auto_quote_roles=True))

        # Medium 2: per-view `check_cut_word_roles`, `unverified_carried_ranges`, and `system_unverified_rows`.
        self.params.model_system = True
        try:
            pad1 = " ".join(["The wind swept over the stone wall and rattled the shutters along the lane."] * 3)
            mid_c = " ".join(["Rowan carried the lantern into the courtyard and counted each stone."] * 3)
            tie = 'Skill „Mill"Mill"„“» done'
            ch3 = f"through the east gate!’ {pad1} {tie}\n\nIdris whispered. {mid_c}"
            mm_chunks = [*opening("‘"), ch3]
            r3_good = [speak("through the east gate!’"), narr(pad1), system(tie), narr(f"Idris whispered. {mid_c}")]
            r3_bad_early = [narr("through the east gate!’"), narr(pad1), system(tie), narr(f"Idris whispered. {mid_c}")]
            r3_bad_tail = [speak("through the east gate!’"), narr(pad1), system(tie), speak(f"Idris whispered. {mid_c}")]
            mm_an = list(pq.iter_chunk_quote_analyses(mm_chunks, auto_quote_roles=True))
            mm_sa = pq.get_system_quote_analysis(ch3, r3_good, mm_an[2], auto_quote_roles=True)
            v0, v1 = pq.get_system_mask_views(mm_sa)
            self.assertIsNone(v0.get("unverified_carried_ranges"))
            self.assertTrue(v1.get("unverified_carried_ranges"))
            self.assertTrue(worker.validate_segment_for_params(ch3, r3_good, self.params, mm_an[2])["passed"])
            self.assertFalse(worker.validate_segment_for_params(ch3, r3_bad_early, self.params, mm_an[2])["passed"])
            self.assertFalse(worker.validate_segment_for_params(ch3, r3_bad_tail, self.params, mm_an[2])["passed"])
            mm_dec = worker.get_step1_quote_decisions(mm_chunks, self.params, mm_an)
            mm_q = [item[1] for item in mm_dec]
            mm_r = [item[1] or "clean" for item in mm_dec]
            for label, r3, want in (("good", r3_good, True), ("bad-early", r3_bad_early, False), ("bad-tail", r3_bad_tail, False)):
                saved = bracket_roles.get_model_system_rows(sum([*opening_rows("‘"), r3], []))
                for res, counts in ((mm_r, [1, 5, len(r3)]), (mm_r, None), (None, None)):
                    with self.subTest(label=label, has_res=res is not None, has_counts=counts is not None):
                        self.assertIs(want, pq.is_completed_prefix_matching(
                            saved, mm_chunks, 3, auto_quote_roles=True, model_system=True,
                            segment_controls=self.params, quote_resolutions=mm_q,
                            resolutions=res, segment_chunk_counts=counts))
            # Direct `v1` still rejects `r3_bad_early` (outside `v1`'s unverified range).
            v1_only = {**v1, "system_mask_alternatives": ()}
            self.assertTrue(pq._are_exact_system_rows_matching(r3_good, ch3, v1_only, True))
            self.assertFalse(pq._are_exact_system_rows_matching(r3_bad_early, ch3, v1_only, True))
            # Reversed view order where view 0 has `unverified_carried_ranges` and `check_cut_word_roles=False`.
            rev_sa = {**v1, "check_cut_word_roles": False, "system_mask_alternatives": (v0,)}
            self.assertTrue(pq._are_exact_system_rows_matching(r3_good, ch3, rev_sa, True))
            self.assertFalse(pq._are_exact_system_rows_matching(r3_bad_tail, ch3, rev_sa, True))
            # `skip_rows` exempts only the specified 1-based row number.
            self.assertTrue(pq._are_legacy_region_roles_matching(
                [speak("Hi"), speak("Then")], "Hi” Then", [speak("Hi"), narr("Then")], True,
                skip_system_rows=True, skip_rows={2}))
            self.assertFalse(pq._are_legacy_region_roles_matching(
                [narr("Hi"), speak("Then")], "Hi” Then", [speak("Hi"), narr("Then")], True,
                skip_system_rows=True, skip_rows={2}))
            # `system_unverified_rows` fails closed on exact-only, uncounted, and counted recovery.
            unv_text = "Skill " + '„Mill"Mill"„“» ' * 4 + "done"
            unv_chunks = [*opening("“"), f"through the east gate!” {unv_text} Idris whispered."]
            unv_r3 = [speak("through the east gate!"), system(unv_text), narr("Idris whispered.")]
            unv_an = list(pq.iter_chunk_quote_analyses(unv_chunks, auto_quote_roles=True))
            unv_sa = pq.get_system_quote_analysis(unv_chunks[2], unv_r3, unv_an[2], auto_quote_roles=True)
            self.assertTrue(unv_sa.get("system_unverified_rows"))
            self.assertFalse(worker.validate_segment_for_params(unv_chunks[2], unv_r3, self.params, unv_an[2])["passed"])
            self.assertFalse(pq._are_exact_system_rows_matching(unv_r3, unv_chunks[2], unv_an[2], True))
            unv_dec = worker.get_step1_quote_decisions(unv_chunks, self.params, unv_an)
            unv_base = [[speak("«…")], [speak("—»"), speak("‘?…’"), narr("Then"), speak("Stay quiet."), speak("Meet me")]]
            unv_saved = bracket_roles.get_model_system_rows(sum([*unv_base, unv_r3], []))
            unv_q = [item[1] for item in unv_dec]
            unv_r = [item[1] or "clean" for item in unv_dec]
            for res, counts in ((unv_r, [1, 5, len(unv_r3)]), (unv_r, None), (None, None)):
                self.assertFalse(pq.is_completed_prefix_matching(
                    unv_saved, unv_chunks, 3, auto_quote_roles=True, model_system=True,
                    segment_controls=self.params, quote_resolutions=unv_q,
                    resolutions=res, segment_chunk_counts=counts))

            # Low 3 (L7628): trailing 0-token SYSTEM row after newline stays unmasked in line 7555
            # (`first=start`) and is masked in line 7312 (`first=None`); forwarding `auto_quote_roles`
            # keeps exact-only recovery aligned with the live gate.
            z_chunks = [*opening("‘"), "through the east gate!’ Idris whispered.\n[“]"]
            z_base = sum(opening_rows("‘"), [])
            z_good = z_base + [speak("through the east gate!’"), narr("Idris whispered."), system("[“]")]
            z_bad = z_base + [speak("through the east gate!’"), speak("Idris whispered."), system("[“]")]
            z_an = list(pq.iter_chunk_quote_analyses(z_chunks, auto_quote_roles=True))
            z_saved_good = bracket_roles.get_model_system_rows(z_good)
            z_saved_bad = bracket_roles.get_model_system_rows(z_bad)
            z_conv = [{**row, "type": pq.SYSTEM_SPEAKER} if pq.is_bracket_system_row(row) else row for row in z_saved_good]
            z_a7555 = pq.get_system_quote_analysis(z_chunks[2], z_conv, z_an[2], auto_quote_roles=True, first=len(z_base))
            self.assertNotIn("system_masked_source", z_a7555)
            self.assertTrue(worker.validate_segment_for_params(z_chunks[2], z_good[len(z_base):], self.params, z_an[2])["passed"])
            self.assertFalse(worker.validate_segment_for_params(z_chunks[2], z_bad[len(z_base):], self.params, z_an[2])["passed"])
            self.assertTrue(pq.is_completed_prefix_matching(z_saved_good, z_chunks, 3, auto_quote_roles=True, model_system=True))
            self.assertFalse(pq.is_completed_prefix_matching(z_saved_bad, z_chunks, 3, auto_quote_roles=True, model_system=True))
            # Carried restart at mark 0 inside `_are_exact_system_rows_matching` runs `_get_carried_paragraph_reading`.
            restart_ch = '“Wait.” Idris whispered.'
            restart_rows = [speak("Wait."), narr("Idris whispered.")]
            restart_an = {
                "regions": [narr(restart_ch)],
                "check_cut_word_roles": True,
                "unverified_carried_ranges": [(0, len(restart_ch))],
                "carried_speech_restart": (0, 0),
                "system_masked_source": restart_ch,
            }
            self.assertTrue(pq._are_exact_system_rows_matching(restart_rows, restart_ch, restart_an, True))
            self.assertFalse(pq._are_exact_system_rows_matching(
                [narr("Wait."), narr("Idris whispered.")], restart_ch, restart_an, True))
        finally:
            self.params.model_system = False

    def test_the_joined_text_settles_where_each_single_quoted_turn_ends(self):

        join = pq._get_single_turn_source
        # A walk that does not move on runs out of its budget.
        with patch_family(PASS_QUALITY_FAMILY, "_get_single_turn_source", lambda *args: BoundedText(join(*args), [6000])):
            for opener, rows in SINGLE_TURNS.items():
                for row in rows:
                    with self.subTest(opener=opener, row=row):
                        chunks, turns = read_marked_turns(row, opener)
                        self.assertEqual(turns, get_outcome(pq._get_single_turns, chunks, opener=opener))

    def test_a_carried_turn_is_checked_up_to_its_end_from_the_worker_to_a_resume(self):
        first = ("«…", ("+«…",))
        openings = ((REOPENED_TURN[1], ("+—»", "-Then", "+‘Stay quiet.", "+‘Meet me")),
                    ("—»‘?…’ Then ‘Stay quiet.\n\n‘Meet me", ("+—»", "+‘?…’", "-Then", "+‘Stay quiet.", "+‘Meet me")))
        far = "at the gate, " + "and the boats come home one by one. " * 20 + "Go!’"
        # Each book goes on after the opening. Then come wrong replies, by chunk.
        for tail, wrongs in (
            # A second speech in the closing chunk is no narration.
            ([("at the gate!’ Idris whispered. ‘Come in,’ he said.",
               ("+at the gate!’", "-Idris whispered.", "+Come in,", "-he said."))],
             [(2, ("+at the gate!’", "-Idris whispered. ‘Come in,’ he said.")),
              (2, ("+at the gate!’", "-Idris whispered.", "-‘Come in,’", "-he said.")),
              (2, ("+at the gate!’ Idris whispered.", "+‘Come in,’", "-he said."))]),
            ([("at the gate!’ Idris whispered. “Come in,” he said.",
               ("+at the gate!’", "-Idris whispered.", "+Come in,", "-he said."))],
             [(2, ("+at the gate!’", "-Idris whispered. Come in, he said.")),
              (2, ("+at the gate!’", "-Idris whispered.", "-Come in,", "-he said."))]),
            # A chunk that holds only the middle of the turn.
            ([("by the guards’ gate", ("+by the guards’ gate",)), ("and the boys’ boats", ("+and the boys’ boats",)),
              ("before the bells’ last stroke!’ Idris nodded.", ("+before the bells’ last stroke!’", "-Idris nodded."))],
             [(2, ("-by the guards’ gate",)), (2, ("+by the guards’", "-gate")), (3, ("+and the boys’", "-boats")),
              (4, ("+before the bells’", "-last stroke!’ Idris nodded."))]),
            # Two carried turns in one book, the second one after a cut pause of its own.
            ([("at the gate!’ Idris said. «…", ("+at the gate!’", "-Idris said.", "+«…")),
              ("?!» Then ‘Look out.\n\n‘The rocks", ("+?!»", "-Then", "+‘Look out.", "+‘The rocks")),
              ("are close!’ Dara cried.", ("+are close!’", "-Dara cried."))],
             [(2, ("+at the gate!’ Idris said.", "+«…")), (3, ("+?!»", "+Then", "+‘Look out.", "+‘The rocks")),
              (4, ("-are close!’", "-Dara cried.")), (4, ("+are close!’ Dara cried.",))]),
            # `_SINGLE_QUOTE_MAX_SPAN` does not limit the search.
            ([(far + " Idris said.", ("+" + far, "-Idris said."))], [(2, ("-" + far + " Idris said.",))]),
            # The punctuation after a possessive closer is no word of either role.
            ([("at the gate of the guards’. Idris nodded.", ("+at the gate of the guards’.", "-Idris nodded."))],
             [(2, ("-at the gate of the guards’.", "-Idris nodded."))]),
        ):
            for opening, style in itertools.product(openings, ("curly", "straight", "bare")):
                def spell(text, _style=style):
                    return text.replace("‘", "'").replace("’", "'") if _style == "straight" else text

                def answer(rows, _style=style):
                    # A bare reply drops the outer single marks of its speech, as the prompt allows.
                    rows = [spell(row) for row in rows]
                    return read_reply(*(row if _style != "bare" or "…" in row else row[0] + row[1:].strip("‘’")
                                        for row in rows))

                chunks = [spell(chunk) for chunk, _ in (first, opening, *tail)]
                good = [answer(rows) for _, rows in (first, opening, *tail)]
                with self.subTest(chunk=chunks[2], opening=opening[0], style=style):
                    at, rows = wrongs[0]
                    saved, resolutions = self.get_worker_batches(
                        chunks, good, system=style == "straight", retry=answer(rows), retry_index=at)
                    self.assertEqual(good, saved)
                    # A single-quoted speech is saved without its marks (#3786), so only its run controls can vouch for it.
                    self.assert_worker_recovery(chunks, saved, resolutions,
                                                exact=style != "bare" and "‘Come in" not in tail[0][0])
                    analyses = list(pq.iter_chunk_quote_analyses(chunks))
                    for at, rows in wrongs:
                        wrong = answer(rows)
                        self.assertFalse(worker.validate_segment_for_params(
                            chunks[at], wrong, self.params, analyses[at])["passed"], rows)
                        self.assert_worker_recovery(chunks, [*good[:at], wrong, *good[at + 1:]], resolutions,
                                                    exact=False, counted=False)

    def get_book_verdict(self, chunks, batches, *, system=False):
        """-> `o` accepted, `X` refused: the live gate of each chunk, then the resume without controls, without counts, whole."""
        self.params.model_system = system
        self.params.auto_quote_roles = worker.get_auto_quote_policy(worker.NATIVE_AUTO_QUOTE_PLAN)
        live = [worker.validate_segment_for_params(chunk, rows, self.params, analysis)["passed"]
                for chunk, rows, analysis in zip(chunks, batches, pq.iter_chunk_quote_analyses(chunks), strict=True)]
        labels = [decision[1] for decision in worker.get_step1_quote_decisions(chunks, self.params)]
        saved = sum(batches, [])
        if system:
            saved = bracket_roles.get_model_system_rows(saved)
        controls = dict(segment_controls=self.params, quote_resolutions=labels,
                        resolutions=[label or "clean" for label in labels])
        resumed = [pq.is_completed_prefix_matching(
            saved, chunks, len(chunks), auto_quote_roles=True, model_system=system, **options)
            for options in ({}, controls, dict(controls, segment_chunk_counts=list(map(len, batches))))]
        return "/".join("".join("oX"[not passed] for passed in part) for part in (live, resumed))

    def assert_book(self, book, verdict, *wrongs, system=False):
        """`book` holds a chunk and its right rows, again and again. Each wrong reply names its chunk, its verdict and its rows."""
        chunks, good = [chunk for chunk, *_ in book], [read_reply(*rows) for _, *rows in book]
        with self.subTest(chunks=chunks):
            self.assertEqual(verdict, self.get_book_verdict(chunks, good, system=system))
        for at, refused, *rows in wrongs:
            with self.subTest(chunks=chunks, rows=rows):
                self.assertEqual(refused, self.get_book_verdict(
                    chunks, [*good[:at], read_reply(*rows), *good[at + 1:]], system=system))

    def test_the_opening_chunk_of_a_carried_turn_is_checked_around_the_turn(self):
        turn, turn_rows = "‘Stay quiet.\n\n‘Meet me", ("+‘Stay quiet.", "+‘Meet me")
        end = ("at the gate!’ Idris whispered.", "+at the gate!’", "-Idris whispered.")
        for opening, rows, verdict, wrongs in (
            (f"—» ‘Go,’ Dara said. {turn}", ("+‘Go,’", "-Dara said.", *turn_rows), "ooo/ooo", (
                ("-‘Go,’", "-Dara said.", *turn_rows), ("+‘Go,’ Dara said.", *turn_rows),
                ("+‘Go,’", "-Dara said. ‘Stay quiet.", "+‘Meet me"))),
            (f"—» “Go,” Dara said. {turn}", ("+Go,", "-Dara said.", *turn_rows), "ooo/ooo", (
                ("-Go,", "-Dara said.", *turn_rows), ("+Go,", "+Dara said.", *turn_rows))),
            (f"—» Dara saw the “Old Mill” sign. {turn}", ("-Dara saw the “Old Mill” sign.", *turn_rows), "ooo/ooo", (
                ("+Dara saw the “Old Mill” sign.", *turn_rows), ("-Dara saw the", "+Old Mill", "-sign.", *turn_rows))),
            (f"—» Dara ran. ‘Go.’ The gulls cried. {turn}", ("-Dara ran.", "+‘Go.’", "-The gulls cried.", *turn_rows),
             "ooo/ooo", (("+Dara ran.", "+‘Go.’", "-The gulls cried.", *turn_rows),
                         ("-Dara ran.", "+‘Go.’", "+The gulls cried.", *turn_rows),
                         ("-Dara ran. ‘Go.’ The gulls cried.", *turn_rows))),
            ("—» Then ‘Hold the “Old Mill” lamp.\n\n‘Meet me", ("-Then", "+‘Hold the “Old Mill” lamp.", "+‘Meet me"),
             "ooo/ooo", (("-Then", "-‘Hold the “Old Mill” lamp.", "+‘Meet me"),
                         ("-Then", "+‘Hold the", "-Old Mill", "+lamp.", "+‘Meet me"))),
            (f"—»\n\n{turn}", turn_rows, "ooo/ooo", (("-‘Stay quiet.", "+‘Meet me"),)),
            # A printed speaker label is narration at its own place (#4221), and its speech is not.
            (f"—»\n\nAda: “Come in.” She waved.\n\n{turn}", ("-Ada:", "+Come in.", "-She waved.", *turn_rows),
             "ooo/ooo", (("-Ada:", "-Come in.", "-She waved.", *turn_rows), ("+Ada:", "+Come in.", "-She waved.", *turn_rows))),
        ):
            self.assert_book([("«…", "+«…"), (opening, "+—»", *rows), end], verdict,
                             *((1, "oXo/XXX", "+—»", *wrong) for wrong in wrongs))
        # The possessive can end the turn, so the words after it stay with the reply.
        self.assert_book(
            [("«…", "+«…"), ("—» Then ‘Wait by the guards’ gate.\n\n‘Meet me", "+—»", "-Then",
                             "+‘Wait by the guards’ gate.", "+‘Meet me"), end], "ooo/ooo",
            (1, "ooo/ooo", "+—»", "-Then", "+‘Wait by the guards’", "-gate.", "+‘Meet me"),
            (1, "oXo/XXX", "+—»", "-Then", "-‘Wait by the guards’ gate.", "+‘Meet me"))

    def test_the_closing_chunk_of_a_carried_turn_is_checked_after_the_turn(self):
        opening = [("«…", "+«…"), (REOPENED_TURN[1], "+—»", "-Then", "+‘Stay quiet.", "+‘Meet me")]
        end, rest = ("+at the gate!’", "-Idris whispered."), ("?!» The gulls cried.", "+?!»", "-The gulls cried.")
        speech, spoken_rows = "at the gate!’ Idris whispered. “Come in,” he said.", (*end, "+Come in,", "-he said.")
        for tail, verdict, wrongs in (
            # A quoted pause after a possessive shows that the turn has ended there.
            ([("by the guards’ «…» The gulls cried.", "+by the guards’", "+«…»", "-The gulls cried.")], "ooo/ooo", (
                (2, "ooX/XXX", "-by the guards’", "+«…»", "-The gulls cried."),
                (2, "ooX/XXX", "+by the guards’", "+«…»", "+The gulls cried."))),
            ([("by the guards’ «…", "+by the guards’", "+«…"), rest], "oooo/ooo", (
                (2, "ooXo/XXX", "-by the guards’", "+«…"),)),
            # A title there does not. Main refuses all three replies live.
            ([("by the guards’ “Old Mill” gate.", "+by the guards’", "-“Old Mill” gate.")], "ooX/ooo", (
                (2, "ooX/ooo", "+by the guards’ “Old Mill” gate."), (2, "ooX/ooo", "-by the guards’ “Old Mill” gate."))),
            ([(speech + " «…", *spoken_rows, "+«…"), rest], "oooo/ooo", (
                (2, "ooXo/XXX", *end, "+Come in,", "+he said.", "+«…"), (2, "ooXo/XXX", *end, "-Come in,", "-he said.", "+«…"),
                (2, "ooXo/XXX", "-at the gate!’", "-Idris whispered.", "+Come in,", "-he said.", "+«…"))),
            ([(speech + " “…", *spoken_rows, "+…"), ("?!” The gulls cried.", "+?!", "-The gulls cried.")], "oooo/ooo", (
                (2, "ooXo/XXX", *end, "+Come in,", "+he said.", "+…"),
                (2, "ooXo/XXX", "-at the gate!’", "-Idris whispered.", "+Come in,", "-he said.", "+…"),
                (3, "oooX/XXX", "+?!", "+The gulls cried."))),
            # Dots without a word can go to either row, but no row joins words of two roles.
            ([("at the gate!’ … Idris whispered.", "+at the gate!’", "-… Idris whispered.")], "ooo/ooo", (
                (2, "ooo/ooo", "+at the gate!’", "+…", "-Idris whispered."),
                (2, "ooo/ooo", "+at the gate!’ …", "-Idris whispered."),
                (2, "ooX/XXX", "+at the gate!’ … Idris", "-whispered."))),
            ([("at the gate!’ Idris whispered.\n\nAda: “Come in.” She waved.", *end, "-Ada:", "+Come in.", "-She waved.")],
             "ooo/ooo", (  # The label is narration at its own place (#4221), and its speech is not.
                 (2, "ooX/XXX", *end, "-Ada:", "-Come in.", "-She waved."), (2, "ooX/ooo", *end, "+Ada:", "+Come in.", "-She waved."))),
        ):
            self.assert_book([*opening, *tail], verdict, *wrongs)
        # The chunk is read once more without the mark that the SYSTEM row holds.
        title = ("-Idris read", "-the", "*[‘Skill up]", "-sign", "-and sighed.", "+Look there and")
        self.assert_book(
            [*opening, ("at the gate!’ Idris read “the [‘Skill up] sign” and sighed. “Look there and", "+at the gate!’", *title),
             ("wait,” she said.", "+wait,", "-she said.")], "oooo/ooo",  # The next chunk ends the open speech (#4269).
            (2, "ooXo/XXX", "-at the gate!’", *title), (2, "ooXo/ooo", "+at the gate!’", *title[:-1], "-Look there and"), system=True)

    def test_a_carried_double_quoted_turn_keeps_mains_checks_around_the_single_one(self):
        cut = ("«…", "+«…")
        for left, right in ("“”", '""', "«»", "»«"):
            quote = f"{left}{{}}{right}".format
            opening = (f"—» Then {left}Stay quiet.\n\n{left}Meet me", "+—»", "-Then", "+Stay quiet.", "+Meet me")
            said = ("+at the gate!", "-Idris said.")
            title = f"Idris hummed {quote('The Old Mill')} and sighed."
            for tail, verdict, wrongs in (
                ([(f"at the gate!{right} {title}", "+at the gate!", "-" + title)], "ooo/ooo", (
                    (2, "ooo/ooo", "+at the gate!", "-Idris hummed", "+The Old Mill", "-and sighed."),
                    (2, "ooX/XXX", "-at the gate!", "-" + title), (2, "ooX/XXX", "+at the gate!", "+" + title))),
                ([(f"at the gate!{right} Idris said. {quote('Come in,')} he added.", *said, "+Come in,", "-he added.")],
                 "ooo/ooo", ((2, "ooX/XXX", *said, "-Come in,", "-he added."), (2, "ooX/XXX", *said, "+Come in,", "+he added."),
                             (2, "ooX/XXX", "-at the gate!", "-Idris said.", "+Come in,", "-he added."))),
                # Without a tag the marks do not tell a speech from a title, so a resume takes either.
                ([(f"at the gate!{right} Idris said. {quote('Come in.')} The gulls cried.", *said, "+Come in.", "-The gulls cried.")],
                 "ooo/ooo", ((2, "ooX/ooo", *said, "-Come in.", "-The gulls cried."),
                             (2, "ooX/XXX", "-at the gate!", "-Idris said.", "+Come in.", "-The gulls cried."))),
                ([(f"at the gate!{right} Idris said. ‘Come in,’ he added.", *said, "+‘Come in,’", "-he added.")], "ooX/ooo", (
                    (2, "ooX/ooo", *said, "-‘Come in,’ he added."),
                    (2, "ooX/XXX", "-at the gate!", "-Idris said.", "+‘Come in,’", "-he added."))),
                *(([(f"at the gate!{right} Idris said. {half}", *said, "+" + half), (f"{rest} The gulls cried.", "+" + rest, "-The gulls cried.")],
                   "oooo/ooo", ((2, "ooXo/XXX", "+at the gate!", "+Idris said.", "+" + half),
                                (2, "ooXo/XXX", "-at the gate!", "-Idris said.", "+" + half)))
                  for half, rest in (("‘…", "?!’"), ("«…", "?!»"))),
            ):
                self.assert_book([cut, opening, *tail], verdict, *wrongs)
            sign = f"Dara saw the {quote('Old Mill')} sign."
            self.assert_book(
                [cut, (f"—» {sign} {left}Stay quiet.\n\n{left}Meet me", "+—»", "-" + sign, "+Stay quiet.", "+Meet me"),
                 (f"at the gate!{right} Idris said.", *said)], "oXo/ooo",
                (1, "ooo/ooo", "+—»", "-Dara saw the", "+Old Mill", "-sign.", "+Stay quiet.", "+Meet me"),
                (1, "oXo/XXX", "+—»", "-" + sign, "-Stay quiet.", "+Meet me"))

    def test_a_cut_pause_inside_an_open_double_quoted_speech_is_no_looser_than_main(self):
        gulls = ("The gulls cried.", "-The gulls cried.")
        # A single-quoted pause keeps the speech's own marks apart, so its words are checked on a resume too.
        for left, right in ("“”", "«»", "»«"):
            first, second = f"{left}Come in ‘…", f"?!’ and wait!{right} Idris said."
            wrongs = ((1, "oXo/XXX", "-?!’ and wait!", "-Idris said."), (1, "oXo/XXX", "+?!’ and wait!", "+Idris said."),
                      (1, "oXo/XXX", "+?!’ and wait! Idris said."))
            self.assert_book([(first, "+Come in ‘…"), (second, "+?!’ and wait!", "-Idris said."), gulls], "ooo/ooo", *wrongs)
            self.assert_book([(first, "+Come in", "+‘…"), (second, "+?!’", "+and wait!", "-Idris said."), gulls], "ooo/ooo",
                             (1, "oXo/XXX", "+?!’", "-and wait!", "-Idris said."), (1, "oXo/XXX", "+?!’", "+and wait!", "+Idris said."))
            self.assert_book([(first, "+Come in ‘…"), (f"{second} {left}Sit,{right} he added.", "+?!’ and wait!", "-Idris said.",
                                                      "+Sit,", "-he added."), gulls], "ooo/ooo",
                             (1, "oXo/XXX", "+?!’ and wait!", "-Idris said.", "-Sit,", "-he added."))
        # Main reads two kinds of double marks as one, so it cannot tell where the speech ends. It resumes the right
        # replies, or with low marks refuses them where it saw no controls.
        for first, second, rows, verdict, wrongs in (
            ("“Come in \"…", "?!\" and wait!” Idris said.", ("+Come in \"…", "+?!\" and wait!", "-Idris said."), "ooo/ooo", ()),
            ("“Come in \"…", "?!\" and wait!” Idris said.", ("+Come in …", "+?! and wait!", "-Idris said."), "ooo/ooo", ()),
            ("«Come in “…", "?!” and wait!» Idris said.", ("+Come in “…", "+?!” and wait!", "-Idris said."), "XXo/ooo",
             ((1, "XXo/Xoo", "+?!” and wait!", "+Idris said."),)),
            ("«Come in “…", "?!” and wait!» Idris said.", ("+Come in …", "+?! and wait!", "-Idris said."), "oXo/ooo",
             ((1, "oXo/Xoo", "+?! and wait!", "+Idris said."),)),
            ("„Come in «…", "?!» and wait!“ Idris said.", ("+Come in «…", "+?!» and wait!", "-Idris said."), "oXo/Xoo", ()),
            ("「Come in «…", "?!» and wait!」 Idris said.", ("+Come in «…", "+?!» and wait!", "-Idris said."), "oXo/ooo", ()),
        ):
            self.assert_book([(first, rows[0]), (second, *rows[1:]), gulls], verdict, *wrongs)

    def test_the_mark_that_opened_the_carried_speech_settles_the_guillemets(self):
        for left, right in ("«»", "»«"):
            # As many marks point one way as the other, so a count of them settles nothing.
            text = f"at the gate!{right} Idris said. {left}…"
            for carried, enclosing in ((True, None), (False, True)):
                with self.subTest(text=text, carried=carried):
                    analysis = pq.analyze_outer_quote_regions(
                        text, initial_depth=1, initial_outer_opener=left, allow_open_end=True,
                        carried_cut_word_roles=carried, enclosing_speech=enclosing, next_head=f"?!{right} The gulls cried.")
                    self.assertEqual(read_reply("+at the gate!", "-Idris said.", "+…"), analysis["regions"])
            # Without a cut pause the count still decides, as on main.
            plain = pq.analyze_outer_quote_regions(text, initial_depth=1, initial_outer_opener=left, allow_open_end=True)
            self.assertEqual(read_reply("+at the gate! Idris said. …"), plain["regions"])
            # Any other opener leaves them to their own count.
            single = f"at the gate! {left}Old Mill{right} stood there."
            self.assertEqual(
                pq._get_guillemet_direction(single), (left, right))
            other = pq.analyze_outer_quote_regions(
                f"at the gate!” Idris said. {left}Come in,{right} he added.", initial_depth=1, initial_outer_opener="“",
                carried_cut_word_roles=True)
            self.assertEqual(read_reply("+at the gate!", "-Idris said.", "+Come in,", "-he added."), other["regions"])

    def test_each_half_of_a_split_chunk_reads_the_turn_that_runs_into_the_chunk(self):
        # The worker splits a chunk whose replies keep failing. Each half then starts from the state of the whole chunk.
        self.params.auto_quote_roles = worker.get_auto_quote_policy(worker.NATIVE_AUTO_QUOTE_PLAN)
        for before, halves in (
            (REOPENED_TURN[1], (
                ("By the old gate.", ("+By the old gate.",), ("-By the old gate.",)),
                ("Wait for me!’ Idris nodded.", ("+Wait for me!’", "-Idris nodded."), ("-Wait for me!’", "-Idris nodded.")))),
            # The closing half of a cut pause does not end the turn around it.
            ("‘Come in ‘…", (
                ("?!’ and wait!’ Idris nodded.", ("+?!’ and wait!’", "-Idris nodded."), ("+?!’", "-and wait!’ Idris nodded.")),
                ("“Look!” Dara said.", ("+Look!", "-Dara said."), ("+Look!", "+Dara said.")))),
            ("‘Come in «…", (
                ("?!» and wait!’ Idris nodded.", ("+?!» and wait!’", "-Idris nodded."), ("+?!»", "-and wait!’ Idris nodded.")),
                ("“Look!” Dara said.", ("+Look!", "-Dara said."), ("+Look!", "+Dara said.")))),
            # Nor does a mark that stands before the cut.
            ("‘Then the guards’ «…", (
                ("?!» and wait!’ Idris nodded.", ("+?!» and wait!’", "-Idris nodded."), ("+?!»", "-and wait!’ Idris nodded.")),
                ("“Look!” Dara said.", ("+Look!", "-Dara said."), ("+Look!", "+Dara said.")))),
        ):
            analyses = pq.iter_chunk_quote_analyses(
                [half for half, *_ in halves], initial_depth=1, initial_outer_opener="‘", previous_tail=before,
                after_pause=True)
            for (half, right, wrong), analysis in zip(halves, analyses, strict=True):
                for rows, passed in ((right, True), (wrong, False)):
                    with self.subTest(before=before, half=half, rows=rows):
                        self.assertIs(passed, worker.validate_segment_for_params(
                            half, read_reply(*rows), self.params, analysis)["passed"])
        # Where the whole chunk ended inside the turn, a possessive at the end of the second half settles nothing.
        for open_end, sure in ((True, False), (False, True)):
            second = list(pq.iter_chunk_quote_analyses(
                ["By the old gate.", "Wait for the guards’ lamp and for the boys’!"], initial_depth=1,
                initial_outer_opener="‘", allow_open_end=open_end, after_pause=True))[1]
            with self.subTest(open_end=open_end):
                self.assertEqual(sure, second["chunk_quote_context"]["single_turns"][0][3])

    def test_a_story_that_no_cut_pause_leads_into_is_read_as_before(self):
        # A character speaks for several paragraphs, and a chunk edge stands between two of them. Nothing here is a pause.
        self.params.auto_quote_roles = worker.get_auto_quote_policy(worker.NATIVE_AUTO_QUOTE_PLAN)
        first = "‘She said, “Stay here.” “Put the boys’ lamp down.”"
        for middle, last, settled, passes in (
            ("‘The feast was over.", "‘Then the door shut.’ He looked up.", None, True),
            ("‘The witches’ feast was over.", "‘Then the door shut.’ He looked up.", None, True),
            # The marks of the inner quotations do not settle this chunk. The narrator would get the whole story.
            ("‘I opened the door for the others.\n\n‘“Look there,” she said. “It is gone.”\n\n‘“Yes,” said I. “I see.”",
             "‘Is it gone?’ He looked up.", None, False),
        ):
            # A turn after a cut pause that has ended does not change what comes later.
            for lead in ([], ["He stopped. «…", "—» Mara left."]):
                chunks = [*lead, first, middle, last]
                for system in (False, True):
                    self.params.model_system = system
                    with self.subTest(middle=middle, lead=lead, system=system):
                        decision = worker.get_step1_quote_decisions(chunks, self.params)[len(lead) + 1]
                        self.assertEqual(None if system else settled, decision[1])
                        paragraphs = middle.split("\n\n")
                        # The reading of a book with a clear style knows the inner quotations.
                        for style, mark, passed in (("", "+", passes), ("", "-", False), ("‘’", "+", True), ("‘’", "-", False)):
                            analysis = list(pq.iter_chunk_quote_analyses(chunks, style=style))[len(lead) + 1]
                            with self.subTest(style=style, mark=mark):
                                self.assertIs(passed, worker.validate_segment_for_params(
                                    middle, read_reply(*(mark + text for text in paragraphs)), self.params, analysis)["passed"])

    def test_narration_after_a_misread_inner_quotation_is_read_as_before(self):
        # The missing ” in the first line leaves a turn open in the reading, although the speech ends there.
        self.params.auto_quote_roles = worker.get_auto_quote_policy(worker.NATIVE_AUTO_QUOTE_PLAN)
        chunk = "Mara opened the gate. ‘Good morning,’ she said."
        chunks = ["‘He says, “Tom stole it. I knew him sin’ he came.’", chunk]
        analysis = list(pq.iter_chunk_quote_analyses(chunks))[1]
        self.assertEqual(1, analysis["initial_depth"])
        for speech in ("+Good morning,", "+‘Good morning,’"):
            with self.subTest(speech=speech):
                self.assertTrue(worker.validate_segment_for_params(
                    chunk, read_reply("-Mara opened the gate.", speech, "-she said."), self.params, analysis)["passed"])

    def test_a_system_row_in_a_story_that_no_cut_pause_leads_into_is_read_as_before(self):
        self.params.auto_quote_roles = worker.get_auto_quote_policy(worker.NATIVE_AUTO_QUOTE_PLAN)
        self.params.model_system = True
        speech = "‘The witches’ feast was over."
        # The gate hides the unpaired mark of the second notice and reads the chunk again.
        for notice in ("[Skill “Dash” acquired.]", "[Skill “Dash]"):
            chunk = f"{speech}\n\n{notice}"
            chunks = ["‘She said, “Stay here.” “Put the boys’ lamp down.”", chunk, "‘Then the door shut.’ He looked up."]
            analysis = list(pq.iter_chunk_quote_analyses(chunks))[1]
            # Nothing closes the first paragraph for certain, so the reply decides its role, but not its words (#3784).
            for row, passed in (("+" + speech[1:], True), ("-" + speech, True), ("+The witches’ feast", False)):
                with self.subTest(notice=notice, row=row):
                    self.assertIs(passed, worker.validate_segment_for_params(
                        chunk, read_reply(row, "*" + notice), self.params, analysis)["passed"])

    def test_a_split_chunk_tells_its_halves_whether_a_cut_pause_leads_into_the_turn(self):
        from unittest.mock import patch

        self.params.auto_quote_roles = worker.get_auto_quote_policy(worker.NATIVE_AUTO_QUOTE_PLAN)
        long_turn = "Wait for me by the old gate. " * 16
        chunk = f"{long_turn.strip()}\n\n‘{long_turn.strip()}’ Idris nodded."
        for before, after_pause in ((list(REOPENED_TURN), True),
                                    (["‘He says, “Tom stole it. I knew him sin’ he came.’"], False)):
            chunks = [*before, chunk]
            analysis = list(pq.iter_chunk_quote_analyses(chunks))[-1]
            client = Mock()
            client.chat.completions.create.return_value = SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content="[]"), finish_reason="stop")], usage=None)
            with (self.subTest(after_pause=after_pause),
                  patch_family(THREE_PASS_FAMILY, "iter_chunk_quote_analyses", wraps=pq.iter_chunk_quote_analyses) as split):
                self.assertEqual(1, analysis["initial_depth"])
                worker.segment_chunk_adaptively(client, "mock", chunk, self.params, quote_analysis=analysis)
                self.assertIs(after_pause, split.call_args_list[0].kwargs["after_pause"])

    def test_system_marks_that_no_search_settles_cost_one_search_for_each_check(self):

        notice = "Skill " + '„Mill"Mill"„“» ' * 4 + "done"
        for before, rows in (("", ()), ("at the gate!” ", ("+at the gate!",))):
            chunks = ["«…", "—» Then “Stay quiet.\n\n“Meet me", f"{before}{notice}\n\nIdris whispered."]
            good = [read_reply("+«…"), read_reply("+—»", "-Then", "+Stay quiet.", "+Meet me"),
                    read_reply(*rows, "*" + notice, "-Idris whispered.")]
            self.params.model_system = True
            analysis = list(pq.iter_chunk_quote_analyses(chunks))[2]
            saved = bracket_roles.get_model_system_rows(sum(good, []))
            for live in (True, False):
                with self.subTest(before=before, live=live), patch_family(
                        PASS_QUALITY_FAMILY, "get_system_stray_marks", wraps=pq.get_system_stray_marks) as search:
                    self.assertFalse(
                        worker.validate_segment_for_params(chunks[2], good[2], self.params, analysis)["passed"] if live
                        else pq.is_completed_prefix_matching(saved, chunks, 3, auto_quote_roles=True, model_system=True))
                    self.assertEqual(1, sum(notice[:12] in found.args[0] for found in search.call_args_list))

    def test_the_words_that_a_resume_compares_leave_out_what_the_reply_settles(self):
        for text, turns, want in (
            ("at the gate!’ Idris hummed “The Old Mill” and sighed.", "‘", ("+at the gate!’", "-Idris hummed", None, "-and sighed.")),
            ("at the gate!’ ‘The Old Mill’ stood there.", "‘", ("+at the gate!’", None, "-stood there.")),
            # Auto takes a quotation at the start of a sentence for speech, as in a chunk that no turn runs into.
            ("at the gate!’ “The Old Mill” stood there.", "‘", ("+at the gate!’", "+The Old Mill", "-stood there.")),
            ("at the gate!’ Idris hummed “The Old Mill”", "‘", ("+at the gate!’", "-Idris hummed", None)),
            ("at the gate!” Idris hummed “The Old Mill” and sighed.", "“", ("+at the gate!", "-Idris hummed", None, "-and sighed.")),
        ):
            opening = ["«…", f"—» Then {turns}Stay quiet.\n\n{turns}Meet me"]
            analysis = list(pq.iter_chunk_quote_analyses([*opening, text]))[2]
            regions = pq._get_cut_word_regions(text, analysis)
            with self.subTest(text=text):
                self.assertTrue(all(region["by_word"] for region in regions))
                self.assertEqual(want, tuple(
                    None if region["type"] is None else ("+" if region["type"] == "SPOKEN" else "-") + region["text"].strip()
                    for region in regions if region["text"].strip()))
        # Without the word check a resume compares main's own regions.
        plain = pq.analyze_outer_quote_regions("Idris hummed “The Old Mill” and sighed.")
        self.assertEqual([dict(region, by_word=True) for region in plain["regions"]],
                         pq._get_cut_word_regions("Idris hummed “The Old Mill” and sighed.", plain))

    def test_only_punctuation_and_a_reporting_tag_together_tell_a_speech_from_a_title(self):
        for rows in (("+Come in,", "-he added."), ("+Come in!", "-Idris said."), ("+Come in.", "-said Mara, and left.")):
            with self.subTest(rows=rows):
                self.assertTrue(pq._is_tagged_speech(read_reply(*rows), 0))
        for rows in (("+The Old Mill", "-he added."), ("+Come in.", "-The gulls cried."), ("+Come in,",),
                     ("+Come in,", "+he added.")):
            with self.subTest(rows=rows):
                self.assertFalse(pq._is_tagged_speech(read_reply(*rows), 0))

    def test_a_resume_compares_words_where_the_word_check_gave_a_region(self):
        speech, narration = spoken("Hi …"), narrated("Then he left.")[0]
        for by_word in (False, True):
            regions = [dict(speech, by_word=by_word), narration]
            source = "“Hi …” Then he left."
            for rows, want in (
                ([speech, narration], True), ([dict(speech, type="NARRATOR"), narration], False),
                # A row that joins two roles, and a mark in a row of its own.
                ([spoken("Hi … Then he left.")], False), (narrated("Hi … Then he left."), False),
                ([spoken("Hi"), *narrated("…"), narration], by_word),
                ([spoken("Hi"), *narrated("… Then he left.")], True), ([spoken("Hi"), spoken("… Then he left.")], False),
            ):
                with self.subTest(by_word=by_word, rows=rows):
                    self.assertIs(want, pq._are_legacy_region_roles_matching(rows, source, regions, False))
                    self.assertEqual((len(rows), want), pq._get_region_checkpoint_match(rows, 0, regions))

    def test_a_turn_that_lost_its_closer_refuses_no_reading(self):
        # `O` and `C` are the turn's marks. The reply can end the turn anywhere after the chunk edge, or not at all.
        # A resume does not check the roles in a chunk that such a turn can run into. Main does not either.
        for left, right in ("“”", '""', "«»", "「」", "‘’", "''"):
            single = left in "‘'"

            def put(text, keep=True, left=left, right=right):
                return re.sub(r"O(?=[A-Z])", left if keep else "", re.sub(r"(?<=[!,.])C", right if keep else "", text))

            def book(*parts, single=single):
                return [(put(chunk), *(put(row, single) for row in rows)) for chunk, *rows in parts]

            lead, opened = ("«…", "+«…"), ("—» Then OStay quiet.\n\nOMeet me", "+—»", "-Then", "+OStay quiet.", "+OMeet me")
            inside = ("—» Then OStay quiet.\n\nOMeet me there. Idris nodded.", "+—»", "-Then", "+OStay quiet.",
                      "+OMeet me there.", "-Idris nodded.")
            look, tail = ("OLook,C she said.", "+OLook,C", "-she said."), ("The gulls cried.", "-The gulls cried.")
            for name, parts, verdict, *wrongs in (
                ("the next chunk opens a speech", (lead, opened, (
                    "by the old gate. Idris nodded.", "+by the old gate.", "-Idris nodded."), look), "oooo/ooo",
                    (2, "oooo/ooo", "+by the old gate. Idris nodded."), (3, "oooX/ooo", "+OLook,C", "+she said.")),
                ("the next paragraph opens a speech", (lead, opened, (
                    "by the old gate. Idris nodded.\n\nOLook,C she said.", "+by the old gate.", "-Idris nodded.",
                    "+OLook,C", "-she said."), tail), "oooo/ooo",
                    (2, "oooo/ooo", "+by the old gate. Idris nodded.", "+OLook,C", "-she said."),
                    (2, "ooXo/ooo", "+by the old gate.", "-Idris nodded.", "+OLook,C", "+she said.")),
                # Main refuses narration in the chunk that opens a double-quoted turn, but resumes it.
                ("the chunk that opens the turn", (lead, inside, ("The door shut.", "-The door shut."), look),
                 "oooo/ooo" if single else "oXoo/ooo",
                 (1, "oooo/ooo", *inside[1:4], "+OMeet me there. Idris nodded."),
                 (2, "oooo/ooo" if single else "oXoo/ooo", "+The door shut."),
                 (1, "oXoo/XXX" if single else "oXoo/ooo", *inside[1:4], "-OMeet me there.", "-Idris nodded.")),
                # The rest of a clause that the edge cuts is speech, and so is all text before a closer.
                ("one clause", (lead, opened, ("by the old gate.\n\nOLook,C she said.", "+by the old gate.", "+OLook,C",
                                               "-she said."), tail), "oooo/ooo",
                 (2, "ooXo/XXX", "-by the old gate.", "+OLook,C", "-she said.")),
                ("a closer", (lead, opened, ("by the gate. Wait there!C Idris nodded.",
                                             "+by the gate. Wait there!" + right * single, "-Idris nodded."), tail), "oooo/ooo",
                 (2, "ooXo/XXX", "+by the gate.", "-Wait there!" + right * single, "-Idris nodded.")),
            ):
                with self.subTest(marks=left + right, name=name):
                    self.assert_book(book(*parts), verdict, *((at, refused, *(put(row, single) for row in rows))
                                                              for at, refused, *rows in wrongs))

    def test_a_worker_saves_and_resumes_a_turn_that_lost_its_closer(self):
        for left, right in ("‘’", "“”"):
            keep = left if left == "‘" else ""
            chunks = ["«…", f"—» Then {left}Stay quiet.\n\n{left}Meet me", "by the old gate. Idris nodded.", f"{left}Look,{right} she said."]
            for rows in (("+by the old gate.", "-Idris nodded."), ("+by the old gate. Idris nodded.",)):
                replies = [read_reply("+«…"), read_reply("+—»", "-Then", f"+{keep}Stay quiet.", f"+{keep}Meet me"), read_reply(*rows),
                           read_reply("+Look,", "-she said.")]
                for system in (False, True):
                    with self.subTest(left=left, rows=rows, system=system):
                        saved, resolutions = self.get_worker_batches(chunks, replies, system=system)
                        self.assertEqual(replies, saved)
                        self.assert_worker_recovery(chunks, saved, resolutions, exact=not keep)

    def test_marks_that_show_where_a_speech_over_a_chunk_edge_ends(self):
        # `|` is a chunk edge. With a closer in its paragraph, or with only the rest of a clause, the end is certain.
        for text, clause, certain in (
            ("“Meet me| by the gate.", True, True), ("“Meet me|", True, True), ("“Room 9| or 10.", True, True),
            ("“Meet me| By the gate.", False, False), ("“Meet me.| by the gate.", False, False),
            ("“Meet me,| by the gate.", False, False), ("“Meet me| by the gate, Idris said.", False, False),
            ("“Meet me| by the gate. Idris nodded.", False, False), ("“Meet me| by the gate|s of the mill.", False, False),
            ("“Meet me| there.” Idris nodded.", False, True), ("“Meet me.| Wait there.” Idris nodded.", False, True),
            ('"Meet me| there." Idris nodded.', False, True), ('"Meet me| there. Idris nodded. "Look," she said.', False, False),
            ("“Meet me| there. Idris nodded.\n\n“Look,” she said.", False, False),
            ("“Meet me| there.\n\n“Look,” she said.", False, True), ("“One.” “Two| there.” Then “Three.”", False, True),
            ("“Go,” he said.| Idris nodded.", False, False), ("Then he| ran.", True, False),
            # Only a straight mark can open a speech where it looks like a closer. A curly one says which it is.
            ("“Meet me| there. ”Idris nodded.", False, True),
        ):
            with self.subTest(text=text):
                source = text.replace("|", pq._CHUNK_EDGE)
                at = source.index(pq._CHUNK_EDGE)
                self.assertIs(clause, bool(pq._is_cut_clause(source, at, len(source))))
                self.assertIs(certain, pq._has_certain_double_end(source, at, *pq._get_double_quoted_ranges(source)))

    def test_the_first_place_where_a_turn_can_have_lost_its_closer(self):
        # `^` is that place. Without one, the marks alone end the turn.
        for left, right in ("‘’", "''"):
            for text, sure in (
                ("‘Meet me^| there. Idris nodded.\n\n‘Look,’ she said.", False),
                ("‘Meet me^. Go on.| Idris nodded.\n\n‘Look,’ she said.", False),
                ("‘Meet me^.|‘Look,’ she said.", False),
                ("‘Meet the girls^’| at the gate. Idris nodded.\n\n‘Look,’ she said.", False),
                ("‘Meet me| there.\n\n‘Look^| there. Idris nodded.\n\n‘Go,’ she said.", False),
                ("‘Meet me| there.\n\n‘Look,’ she said.", True), ("‘Meet me|\n\n‘Look,’ she said.", True),
                ("‘Meet me there. Idris nodded.\n\n‘Look,’ she said.", True),
                ("‘Meet me| there. Idris nodded.’ She left.", True),
            ):
                with self.subTest(text=text, mark=left):
                    chunks = text.replace("^", "").replace("‘", left).replace("’", right).split("|")
                    joined = "|".join(chunks)
                    last = joined.index(right + " she") if " she " in joined else joined.index(right + " She")
                    self.assertEqual((0, last if sure else text.index("^"), last, sure), pq._get_single_turns(chunks)[0])

    def test_a_chunk_read_without_its_plan_searches_its_neighbours(self):
        # A masked SYSTEM reading has only the chunk and the text beside it. The last column is `enclosing_speech`.
        for text, before, after, last, reading, ranges, depth, enclosing in (
            ("at the gate’ Idris said.", "‘Meet me", "", True, ("+at the gate’", "-Idris said."), None, 0, False),
            ("by the guards’, gate", "‘Meet me", "", True, ("+by the guards’", "-, gate"), None, 0, False),
            # More text follows, so a comma does not settle the end.
            ("by the guards’, gate", "‘Meet me", "and wait.", False, (), [(0, 20)], 1, False),
            ("by the guards’", "‘Meet me", "gate!’ Idris said.", False, ("+by the guards’",), None, 1, False),
            ("by the guards’", "‘Meet me", "Idris said.", False, ("+by the guards’",), None, 0, False),
            ("by the old gate", "‘Meet me", "and wait.", False, ("+by the old gate",), None, 1, False),
            ("?!» now,’ Dara said.", "‘Go «…", "", True, (), None, 0, True),
            ("?!» now. The gulls cried.", "Then «…", "", True, (), None, 0, False),
        ):
            with self.subTest(text=text, after=after):
                carried = before == "‘Meet me"
                analysis = pq.analyze_outer_quote_regions(
                    text, initial_depth=int(carried), initial_outer_opener="‘" if carried else None,
                    previous_tail=before, next_head=after, allow_open_end=not last)
                self.assertEqual(read_reply(*reading), analysis["regions"])
                self.assertEqual(ranges, analysis.get("unverified_carried_ranges"))
                self.assertEqual(depth, analysis["final_depth"])
                self.assertIs(enclosing, analysis["chunk_quote_context"]["enclosing_speech"])

    def test_each_single_quote_mark_opens_closes_or_can_be_an_apostrophe(self):
        # `|` is a chunk edge. The last column lists the ends no turn passes.
        for text, kinds, stops in (
            ("‘Go’ ", {0: "reopen", 3: "letter"}, [5]), ("Then ‘Go|on.’", {5: "open", 12: "close"}, [13]),
            ("Then|‘Go on.’", {5: "edge", 12: "close"}, [13]), ("Then.\n\n‘Go on.’", {7: "reopen", 14: "close"}, [15]),
            ("Then.\n\nGo.", {}, [5, 10]), ("‘Go.\n\n", {0: "reopen"}, [4, 6]),
            ("‘Go.’‘Run!’", {0: "reopen", 4: "close", 5: "open", 10: "close"}, [11]), ("‘Go.’‘ now", {0: "reopen", 4: "close"}, [10]),
            ("Stay.‘ Go", {}, [9]), ("‘Tess’ hands", {0: "reopen", 5: "letter"}, [12]),
            # A tag ends the turn, also without a closer, and then the next mark opens another one.
            ("‘Go home he said.|‘Run!’", {0: "reopen", 18: "open", 23: "close"}, [17, 24]),
            ("‘Go home he said.\n\n‘Run!’", {0: "reopen", 19: "open", 24: "close"}, [17, 17, 25]),
            ("‘Go home,’ he said. ‘Run!’", {0: "reopen", 9: "close", 20: "open", 25: "close"}, [26]),
            ("'Go,' he said.", {0: "reopen", 4: "close"}, [14]),
            ("He said:'Go.'", {8: "open", 12: "close"}, [13]),
            # An elided word can also be the first one of a speech, but not right after a letter or another mark.
            ("He ran, 'round it.", {8: "word"}, [18]), ("He ran 'round it.", {}, [17]), ("on'round it", {}, [11]), ("‘'round it", {}, [10]),
            ("hold 'em!", {}, [9]), ("Go—'round it", {3: "word"}, [12]),
        ):
            with self.subTest(text=text):
                source = text.replace("|", pq._CHUNK_EDGE)
                self.assertEqual(([*kinds.items()], stops), pq._get_single_turn_marks(
                    source, "'" if "'" in text else "‘", list(pq._iter_single_quote_paragraph_ends(source)), []))
        # The marks inside double-quoted speech are not read, and those at its edges and after it are.
        text = "‘a’ “‘b’” ‘c’ “d’” ‘e’"
        self.assertEqual([0, 2, 10, 12, 19, 21], [at for at, _ in pq._get_single_turn_marks(text, "‘", [], [(4, 8), (14, 17)])[0]])

    def test_what_follows_a_mark_says_whether_a_turn_ends_there(self):
        for after, level in (("", 3), ("  ", 3), (".", 2), (" !", 2), (", he", 1), (" —", 1), (" “…” he", 1), ("|He", 3), (" |He", 3),
                             ("|he", 0), (" he", 0), (" He", 0), ("\n, he", 0), ("\n|He", 0)):
            with self.subTest(after=after):
                source = "a’" + after.replace("|", pq._CHUNK_EDGE)
                self.assertEqual(level, pq._get_single_closer_level(source, 1, len(source)))
        # A turn can go on over a possessive, an elision or a number, but not over a plain word with a mark after it.
        for text, first, last in (
            ("by the guards’.\n\n‘Look,’ she said.", "guards’", "Look,’"), ("just goin’ on\n\n‘Look,’ she said.", "goin’", "Look,’"),
            ("by pier 9’ on\n\n‘Look,’ she said.", "9’", "Look,’"), ("by the gate’ on\n\n‘Look,’ she said.", "gate’", "gate’"),
            ("by the guards’ ‘Look,’ she said.", "guards’", "guards’"),
            # `'round` can open a speech of its own, so the later mark may belong to that one.
            ("by the guards' gate, 'round the bend!' 'Look,' she said.", "guards'", "bend!'"),
        ):
            with self.subTest(text=text):
                turn = pq._get_single_turns([text], opener="'" if "'" in text else "‘")[0]
                self.assertEqual((-1, *(text.index(word) + len(word) - 1 for word in (first, last)), False), turn)

    def test_regions_that_do_not_show_the_open_turn_check_no_words(self):
        opening = (REOPENED_TURN[0], "+«…"), (REOPENED_TURN[1], "+—»", "-Then", "+‘Stay quiet.", "+‘Meet me")
        for book, verdict in (
            # Main's walk repairs `»'…!'` and gives its words to the wrong side.
            ((("«…", "+«…"), ("—»'?…' Then 'Stay quiet.\n\n'Meet me", "+—»", "+'?…'", "-Then", "+'Stay quiet.", "+'Meet me"),
             ("by the guards' Idris whispered. «…", "+by the guards'", "-Idris whispered.", "+«…"),
             ("?!»'…!' The latch fell.", "+?!»", "+'…!'", "-The latch fell.")), "oooo/ooo"),
            # The reopened turn never closes. Its next chunk takes no check from the pause before it.
            ((("«…", "+«…"), ("—»‘?…’ Then ‘Stay quiet.\n\n‘Meet me", "+—»", "+‘?…’", "-Then", "+‘Stay quiet.", "+‘Meet me"),
              ("at the gate. Idris nodded.", "+at the gate.", "-Idris nodded."), ("The gulls cried.", "-The gulls cried.")), "oXoo/ooo"),
            # Nothing opens the speech before `”`, so main narrates it. No row of the chunk is held to that.
            ((("«…", "+«…"), ("?!» «Wait!» Idris whispered. Come now!” Tom said. «…", "+?!»", "+«Wait!»", "-Idris whispered.",
                              "+Come now!”", "-Tom said.", "+«…"),
              ("?!» The latch fell.", "+?!»", "-The latch fell.")), "oXo/ooo"),
            # Main narrates the words after the cut pause, and resumes the book all the same.
            ((("‘Come in “…", "+‘Come in “…"), ("?!” and wait!’ Idris called. ‘…", "+?!” and wait!’", "-Idris called.", "+‘…"),
              ("?!’ The gulls cried.", "+?!’", "-The gulls cried.")), "XXo/ooo"),
            # The turn goes on past the second pause, and its regions cannot show where it ends.
            ((*opening, ("at the gate!’ Idris whispered. ‘Come in “…", "+at the gate!’", "-Idris whispered.", "+‘Come in", "+“…"),
              ("?!”‘…!’ and wait!’ Idris nodded.", "+?!”", "+‘…!’", "+and wait!’", "-Idris nodded.")), "oooX/ooo"),
        ):
            self.assert_book(book, verdict)

    def test_a_blank_line_after_the_chunk_edge_ends_the_open_turn(self):
        for blank_ends, blank_starts in (("", "\n\n"), ("\n\n", ""), ("\n", "\n")):
            chunks = ["«…", f"—» Then ‘Stay quiet.\n\n‘Meet me there.{blank_ends}", f"{blank_starts}Idris nodded. ‘Look,’ she said."]
            with self.subTest(chunks=chunks):
                analysis = list(pq.iter_chunk_quote_analyses(chunks))[-1]
                self.assertEqual(pq.analyze_outer_quote_regions(chunks[-1])["regions"], analysis["regions"])
                self.assertNotIn("check_cut_word_roles", analysis)

    def test_a_carried_turn_checks_the_words_beside_a_short_single_quotation(self):
        # Base, too, refuses the right row of the middle chunk live. The words beside the open turn are checked on resume.
        self.assert_book(
            (("«…", "+«…"),
             ("—» The word ‘go’ hung there. ‘Run!’ «Bring it",
              "+—»", "-The word ‘go’ hung there.", "+‘Run!’", "+«Bring it"),
             ("to the mill!» Petra called.", "+to the mill!»", "-Petra called.")), "oXo/ooo",
            (1, "oXo/XXX", "+—»", "-The word ‘go’ hung there.", "+‘Run!’", "-Bring it"),
            (2, "oXX/XXX", "-to the mill!", "-Petra called."))

    def test_a_middle_chunk_that_a_turn_may_not_reach_is_read_as_a_plain_chunk(self):
        # The turn can have ended before the third chunk, or run on into the last one. Main's own reading still holds there.
        chunks = ["«…", "—» Then ‘Stay quiet.\n\n‘Meet me there. Idris nodded.", "The door shut. ‘Come in,’ he said.",
                  "‘Look,’ she said."]
        inside = list(pq.iter_chunk_quote_analyses(chunks))[2]
        alone = pq.analyze_outer_quote_regions(chunks[2], earlier_reading=False)
        self.assertTrue(alone["auto_quote_spans"])
        self.assertEqual((1, "‘"), (inside["final_depth"], inside.get("final_outer_opener")))
        state = {"chunk_quote_context", "final_depth", "final_outer_opener"}
        self.assertEqual({key: value for key, value in alone.items() if key not in state},
                         {key: value for key, value in inside.items() if key not in state})

    def test_what_the_marks_after_a_possible_closer_say_about_it(self):
        # `|` is a chunk edge. Offsets count the edge as one character.
        inside, cut = {"opener": "‘"}, {"opener": "‘", "complete": False}
        for text, options, turns in (
            # The second `’` has no opener. It speaks against the tag in its own chunk only.
            ("‘Meet me by the guards’ Idris said.|The gulls cried.’ Then he left.", {}, [(0, 22, 22, True)]),
            ("‘Meet me by the guards’ Idris said. The gulls cried.’ Then he left.", {}, [(0, 22, 52, False)]),
            # After a possessive the next quotation can stand inside the turn.
            ("Wait for the guards’ ‘Run,’ he said.", cut, [(-1, 19, 36, False)]),
            ("Wait for the guards’|‘Come in,’ he said.", inside, [(-1, 19, 30, False)]),
            ("Wait for the guards’|‘Come in", cut, [(-1, 19, 19, True), (21, None, 29, False)]),
            ("Wait, and the guards’ hats, and the boys’|‘Come in", inside, [(-1, 20, 40, False), (42, None, 50, False)]),
            ("Wait for the guards’, the boys’, ‘Run", cut, [(-1, 19, 30, False), (33, None, 37, False)]),
            # The paragraph is complete, although the text is not.
            ("Wait for the guards’. The gulls cried.\n\nIdris nodded.", cut, [(-1, 19, 19, True)]),
            ("‘Tell the guards ‘Run!’ and ‘Wait!’ now,’ Idris said.’ Then.", {}, [(0, 40, 40, True)]),
            ("Look, Idris said. ‘Come in,’ he said.", inside, [(-1, None, 37, False)]),
            ("\n\n‘Come in,’ he said.", inside, [(-1, None, 0, False), (2, 11, 11, True)]),
            ("Idris said '…now,' and left.", {}, [(11, 17, 17, True)]),
            ("At six o‘clock he left.", {}, []), ("‘Go.’'Run!' Idris said.", {}, [(0, 4, 4, True)]),
            ("Go!’‘Run!’ Idris said.", inside, [(-1, 3, 3, True), (4, 9, 9, True)]),
            ("Wait for|the guards’ ‘Run,’ he said.", inside, [(-1, 19, 19, False), (21, 26, 26, True)]),
            # The turn can have lost its closer at the end of the first chunk, or at its own opening pause.
            ("Look there.|‘Come in,’ Idris said.’ He left.", inside, [(-1, 10, 34, False)]),
            ("‘…look there.|‘Come in!’ and wait,’ Idris said.", {}, [(0, 1, 34, False)]),
            # An elided word opens a speech only when a closer of its paragraph needs one, and the end is certain.
            ("'Round the gate!' Idris said. 'Run!' he said.", {}, [(0, 16, 16, True), (30, 35, 35, True)]),
            ("'Round the gate' Idris said.\n\nHe left.' Then.", {}, []),
            ("'Round the gate.|'Come in!' and wait!' Idris said.", {}, [(17, 26, 26, True)]),
            # Each quotation inside the turn takes its own closer.
            ("‘Tell him ‘the sign says ‘stop!’ there’ now,’ Idris said.", {}, [(0, 44, 44, True)]),
            ("Wait for the guards’ ‘the sign says ‘stop!’ there’ now,’ Idris said.", inside, [(-1, 19, 55, False)]),
            ("‘Tell him ‘the sign says ‘stop!’ on it,’ Idris said.", {}, [(0, None, 52, False)]),
            ("‘Stay.\n\n‘Go!’ Idris said. The gulls cried.’", {}, [(0, 12, 12, True)]),
            # The possible ends stop at the first speech after them that shows its own end.
            ("Wait for the guards’\n\n‘Come in!’ he said.", cut, [(-1, 19, 31, False)]),
            ("Wait for the guards’|‘Come in,’ he said. ‘Run to the boys’ gate!’ Idris said.", inside,
             [(-1, 19, 30, False), (41, 64, 64, True)]),
            ("‘Come in|‘Go!’ to the guards’ ‘Run,’ he said.", {}, [(0, 13, 28, False), (30, 35, 35, True)]),
            # A closer without an opener leaves the tag before it open, whichever chunk the turn starts in.
            ("Meet me by the guards’ Idris said. ‘Run!’ he called. The gulls cried.’", inside, [(-1, 21, 69, False)]),
            ("‘Look there.|‘Run!’ Idris said.|Then he left,’ she said.", {}, [(0, 11, 45, False)]),
            ("‘Wait.|Meet me by the guards’ Idris said. The gulls cried.’ Then he left.", {}, [(0, 28, 58, False)]),
            ("‘Meet me by the guards’ Idris said. The gulls cried.’|Then he left.", {}, [(0, 22, 52, False)]),
            ("“Come in, he said.", inside, [(-1, None, 18, False)]),
            ("“Wait.\n\n“Look, ‘come in!’ he said.", {}, [(15, 24, 24, False)]),
        ):
            with self.subTest(text=text, options=options):
                self.assertEqual(turns, pq._get_single_turns(text.split("|"), **options))

    def test_the_model_reads_a_closing_chunk_that_holds_more_marks(self):
        # Without a second quotation the marks have nothing left to pair, so the reason is another one.
        opening = ["«…", "—» Then ‘Stay quiet.\n\n‘Meet me"]
        for text, reason in (("to the “Old Swan” mill!’", "auto_quote_unverified"),
                             ("to the mill!’ Idris said. “Stay,” she said.", "auto_quote_unverified"),
                             ("to the mill!’ Idris said.", "no_quote_boundaries")):
            with self.subTest(text=text):
                self.assertEqual((None, None, reason),
                                 worker.get_step1_quote_decisions([*opening, text], self.params)[2])

    def test_a_speech_before_an_open_turn_is_listed_without_its_double_marks(self):
        chunks = ["«…", "—»‘?…’ “Go,” Idris said. ‘Stay quiet.\n\n‘Meet me", "by the gate!’ Petra called."]
        analysis = list(pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=True))[1]
        texts = [region["text"] for region in analysis["regions"] if region["type"] == "SPOKEN"]
        self.assertEqual(["Go,", "‘Stay quiet.", "‘Meet me"], texts)

    def test_an_uncertain_end_of_a_carried_turn_refuses_no_reply(self):
        opening = [read_reply("+«…"), read_reply("+—»", "-Then", "+‘Stay quiet.", "+‘Meet me")]
        tail = "The gulls cried."
        for text, replies in (
            # Either possessive can end the turn, or neither.
            ("by the guards’ gate and the boys’ room. Idris nodded.", (
                ("+by the guards’", "-gate and the boys’ room. Idris nodded."),
                ("+by the guards’ gate and the boys’", "-room. Idris nodded."),
                ("+by the guards’ gate and the boys’ room.", "-Idris nodded."))),
            # No mark ends the turn, so the chunk is read as main reads it.
            ("by the old gate. Idris nodded.", (("+by the old gate.", "-Idris nodded."),
                                                ("-by the old gate. Idris nodded.",))),
        ):
            chunks = [*REOPENED_TURN, text, tail]
            for system, rows in itertools.product((False, True), replies):
                with self.subTest(system=system, rows=rows):
                    saved, resolutions = self.get_worker_batches(
                        chunks, [*opening, read_reply(*rows), narrated(tail)], system=system)
                    self.assertEqual(read_reply(*rows), saved[2])
                    # Read as main reads it, the opening keeps no marks (#3786), so only its run controls vouch for it.
                    self.assert_worker_recovery(chunks, saved, resolutions, exact="boys" in text)
        self.params.model_system = False
        # What Auto settles after the last possible end is still checked.
        text = "by the guards’ gate and the boys’ room. “Come in,” Idris said."
        analysis = list(pq.iter_chunk_quote_analyses([*REOPENED_TURN, text]))[2]
        self.assertEqual([(0, text.rindex("’") + 1)], analysis["unverified_carried_ranges"])
        for speech, passed in (("+Come in,", True), ("-Come in,", False)):
            rows = read_reply("+by the guards’", "-gate and the boys’ room.", speech, "-Idris said.")
            self.assertIs(passed, worker.validate_segment_for_params(text, rows, self.params, analysis)["passed"])

    def test_the_rest_of_a_closing_chunk_is_read_as_a_chunk_of_its_own(self):
        # `|` is a chunk edge. The last column lists the text whose rows are not checked.
        for text, reading, unchecked in (
            ("at the gate!’ Idris hummed “The Old Grey Mare” and sighed.",
             ("+at the gate!’", "-Idris hummed “The Old Grey Mare” and sighed."), ["“The Old Grey Mare”"]),
            ("at the gate!’ Idris read the sign ‘No Landing’ and sighed.",
             ("+at the gate!’", "-Idris read the sign ‘No Landing’ and sighed."), ["‘No Landing’"]),
            # Auto leaves a speech without a reporting tag to the reply.
            ("at the gate!’ Idris said. ‘Look there.’ Dara turned. ‘Where?’ she asked.",
             ("+at the gate!’", "-Idris said. ‘Look there.’ Dara turned.", "+‘Where?’", "-she asked."), ["‘Look there.’"]),
            ("at the gate!’ Idris said. ‘Look there.\n\n‘The gulls|are back!’ Dara cried.",
             ("+at the gate!’", "-Idris said. ‘Look there.\n\n‘The gulls"), ["‘Look there.\n\n‘The gulls"]),
            ("at the gate!’ Idris said. ‘Come in.\n\n‘Sit down,’ he said.",
             ("+at the gate!’", "-Idris said.", "+‘Come in.", "+‘Sit down,’", "-he said."), []),
            ("at the gate!’ Idris said. “Look there.\n\n“The gulls|are back!” Dara cried.",
             ("+at the gate!’", "-Idris said.", "+Look there.", "+The gulls"), []),
            ("at the gate.\n\n‘Bring a lamp!’ Idris said.\n\nThe tide turned.",
             ("+at the gate.", "+‘Bring a lamp!’", "-Idris said.\n\nThe tide turned."), []),
            ("at the “cold and cruel” gate!’ Idris said.", ("+at the “cold and cruel” gate!’", "-Idris said."), []),
            ("at the gate!’", ("+at the gate!’",), []),
            ("’ Idris whispered.", ("+’", "-Idris whispered."), []),
            # The end is not certain beside a double mark that nothing closes.
            ("at the “gate!’ Idris nodded.", ("-at the", "+gate!’ Idris nodded."), ["at the “gate!’"]),
        ):
            with self.subTest(text=text):
                text, *after = text.split("|")
                analysis = list(pq.iter_chunk_quote_analyses([*REOPENED_TURN, text, *after]))[2]
                self.assertEqual(read_reply(*reading), analysis["regions"])
                ranges = analysis.get("unverified_carried_ranges", ())
                self.assertEqual(unchecked, [text[start:end] for start, end in ranges])
                # A certain end keeps the word check, except for the words that the reply settles.
                self.assertIs(not text.startswith(tuple(unchecked)), analysis.get("check_cut_word_roles", False))
                self.assertEqual(unchecked if analysis.get("check_cut_word_roles") else [], [
                    region["text"] for region in pq._get_cut_word_regions(text, analysis) if region["type"] is None])
                self.assertTrue(analysis["unverified_quote_split"])
        labelled = list(pq.iter_chunk_quote_analyses(
            [*REOPENED_TURN, "at the gate!’ Idris left.\n\nAda: “Come in.” She waved."]))[2]
        self.assertEqual([*read_reply("+at the gate!’", "-Idris left."), dict(spoken("Come in."), source_label="Ada"),
                          *read_reply("-She waved.")], labelled["regions"])

    def test_a_resume_takes_either_role_for_a_title_that_auto_cannot_settle(self):
        # The live gate takes the title as narration beside a speech that the chunk edge cuts (#4269). It refuses the title beside
        # an odd mark, but resumes a book that holds it.
        self.params.auto_quote_roles = worker.get_auto_quote_policy(worker.NATIVE_AUTO_QUOTE_PLAN)
        opening = [read_reply("+«…"), read_reply("+—»", "-Then", "+‘Stay quiet.", "+‘Meet me")]
        for tail, tail_rows, after, after_rows, live in (
            # Auto reads the text beside a cut pause without that half.
            (" «…", ("+«…",), "?!» The gulls cried.", ("+?!»", "-The gulls cried."), "1"),
            (" “Look there and", ("+Look there and",), "wait,” she said.", ("+wait,", "-she said."), "1"),
            (" “Look there. The gulls cried.", ("+Look there.", "-The gulls cried."), "Dara waved.", ("-Dara waved.",), "0"),
        ):
            chunks = [*REOPENED_TURN, "at the gate!’ Idris hummed “The Old Grey Mare” and sighed." + tail, after]
            for system, (first, title, resumed) in itertools.product((False, True), (
                    ("+at the gate!’", "-Idris hummed “The Old Grey Mare” and sighed.", True),
                    ("-at the gate!’", "-Idris hummed “The Old Grey Mare” and sighed.", False),
                    ("+at the gate!’", "+Idris hummed “The Old Grey Mare” and sighed.", False))):
                with self.subTest(tail=tail, system=system, first=first, title=title):
                    batches = [*opening, read_reply(first, title, *tail_rows), read_reply(*after_rows)]
                    self.assertEqual(live + "1111" if resumed else "00000", self.get_recovery_bits(chunks, batches, 2, system))

    def test_a_resume_takes_either_role_for_a_title_at_the_end_of_the_closing_chunk(self):
        # Only a turn that runs out of the chunk settles its last words.
        self.assert_book(
            (("«…", "+«…"), ("—» Then “Stay quiet.\n\n“Meet me", "+—»", "-Then", "+Stay quiet.", "+Meet me"),
             ("there.” Idris hummed “The Old Grey Mare”", "+there.", "-Idris hummed", "+The Old Grey Mare")), "ooo/ooo",
            (2, "ooo/ooo", "+there.", "-Idris hummed “The Old Grey Mare”"),
            (2, "ooX/XXX", "-there.", "-Idris hummed", "+The Old Grey Mare"))

    def test_the_word_check_goes_on_with_the_turn_and_over_a_cut_pause_only(self):
        for tail, want in (
            (("by the gate", "and wait!’ Idris said."), (True, True)),
            (("at the gate!’ Idris said. «…", "?!» The gulls cried. “Look!” she said."), (True, True)),
            (("at the gate!’ Idris said.", "The gulls cried."), (True, None)),
            (("at the gate!’ Idris said. “Look there.\n\n“The gulls", "are back!” Dara cried."), (True, None)),
        ):
            with self.subTest(tail=tail):
                analyses = list(pq.iter_chunk_quote_analyses([*REOPENED_TURN, *tail]))[2:]
                self.assertEqual(want, tuple(analysis.get("check_cut_word_roles") for analysis in analyses))

    def test_a_turn_search_counts_from_the_first_chunk_and_knows_what_surrounds_it(self):
        before, text = "Ada began. ‘Listen. «…", "?!» I left.’ Ada said."
        end = text.index("’")
        self.assertEqual([(before.index("‘") - len(before) - 1, end, end, True)], pq._get_single_turns([text], before=before))
        self.assertEqual([(-1, end, end, True)], pq._get_single_turns([text], before=before, opener="‘"))
        # Where more text follows, a turn without a certain end can go on.
        for text, whole, cut in (
            ("by the guards’ gate", (13, 13, False), (13, 19, False)),
            ("by the guards’", (13, 13, True), (13, 13, True)),
            ("by the guards’ gate and the boys’!", (32, 32, True), (13, 34, False)),
            ("by the gate", (None, 11, False), (None, 11, False)),
            ("by the gate!’ Idris said.", (12, 12, True), (12, 12, True)),
            ("by the guards’ gate.\n\nIdris left.", (13, 13, False), (13, 13, False)),
        ):
            with self.subTest(text=text):
                self.assertEqual([(-1, *whole)], pq._get_single_turns([text], opener="‘"))
                self.assertEqual([(-1, *cut)], pq._get_single_turns([text], opener="‘", complete=False))

        turns = [(0, 4, 4, True), (6, 12, 12, True), (14, None, 20, False)]
        for offset, size, want in (
            (0, 7, [(0, 4, 4, True), (6, 12, 12, True)]), (0, 6, [(0, 4, 4, True)]),
            (4, 2, [(-4, 0, 0, True)]), (5, 1, []), (5, 3, [(1, 7, 7, True)]), (12, 2, [(-6, 0, 0, True)]),
            (13, 9, [(1, None, 7, False)]), (20, 1, [(-6, None, 0, False)]), (21, 5, []),
        ):
            with self.subTest(offset=offset, size=size):
                self.assertEqual(tuple(want), pq._get_chunk_turns(turns, offset, size))

    def test_the_single_turn_search_takes_linear_time_and_leaves_the_span_limit_alone(self):
        for unit in ("Tess’ hands ", "‘Go,’ ", "‘one ", "‘a ’ ", "'round ’ ‘", "“a ‘b’ ", "“a” ‘b ", "‘…’ ", "Go!’ ", "‘a\n\n",
                     "\n\n‘a’ b ", "’‘", "'' ", "Tess’, ", "goin’ ‘x"):
            with self.subTest(unit=unit):
                small, large = (count_lines(pq._get_single_turns, [unit * count, "end.’ Idris said."], opener="‘")
                                for count in (100, 400))
                self.assertLess(large, 4.3 * small)
        limit = pq._SINGLE_QUOTE_MAX_SPAN
        self.assertEqual(500, limit)
        for size in (limit + 1, 10 * limit):
            text = "a" * size + ".’"
            self.assertEqual([(-1, size + 1, size + 1, True)], pq._get_single_turns([text], opener="‘"))
            self.assertEqual([], pq.get_single_quoted_speech_spans("‘" + text))

    def test_a_reporting_tag_settles_a_possessive_closer_only_inside_its_window(self):
        window = pq._ATTRIBUTION_WINDOW - len("Idris said")
        # The closer sits at an even and at an odd offset.
        for turn in ("‘We met “Old Tom” by the steps’", "‘Who met “Old Tom” by the steps’"):
            mark = turn.index("’")
            for gap, settled in ((window, True), (window + 1, False)):
                text = f"{turn}{' ' * gap}Idris said. Then the boys’ room."
                with self.subTest(mark=mark, gap=gap):
                    last = mark if settled else text.rindex("’")
                    self.assertEqual([(0, mark, last, settled)], pq._get_single_turns([text]))
        # A noun right after a possessive is no tag, although it is spelled like a reporting verb.
        text = "over the guards’ shouts Mara, still calm, shut the boys’ gate"
        self.assertEqual([(-1, text.index("’"), text.rindex("’"), False)], pq._get_single_turns([text], opener="‘"))

    def test_a_carried_closer_at_the_paragraph_end_outranks_punctuation(self):
        # The long rows put the marks past offset 256.
        long = "we walked along the wall and waited in the rain " * 6
        for text, word in (
            ("not the guards’! The captain’s watch ends’", "ends’"),
            (long + "for the guards’, then for the captains’", "captains’"),
            (long + "for the guards’, then for the captains’\n\nShe left.", "captains’"),
            # The search stops at the paragraph's end, and reads the mark right after a skipped elision.
            ("past the ol’ bridge\n\nShe read the guards’", None),
            ("past the good ol’’ Idris said.", "ol’’"),
        ):
            with self.subTest(text=text[-50:]):
                closer = None if word is None else text.index(word) + len(word) - 1
                last = text.index("\n\n") if word is None else closer
                self.assertEqual([(-1, closer, last, word is not None)], get_outcome(
                    pq._get_single_turns, [text], opener="‘"))

    def test_a_repeated_single_opener_reopens_only_an_unfinished_chunk_end(self):
        for text, after, want in (
            ("‘Come\n\n‘Right", "inside.’ Idris nodded.", 0),
            ("Then ‘Go.’ He left. ‘Come\n\n‘Right", "inside.’ Idris nodded.", 20),
            ("‘Come\n\n‘Right\n\nShe left.", "inside.’ Idris nodded.", None),
            ("'Come\n\n‘Right", "inside.’ Idris nodded.", None), ("'Come\n\n‘Right", "inside.' Idris nodded.", None),
            # The turn needs a second paragraph and a closer.
            ("‘Come in and", "wait.’ Idris nodded.", None), ("‘Come\n\n‘Right", "inside. Idris nodded.", None),
            # A turn that runs in is not one that opens here, and one that ends at the chunk's last mark does not run on.
            ("in.\n\n‘Right.’", "Idris nodded.", None), ("‘Come\n\n‘Right.’", "Idris nodded.", None),
        ):
            with self.subTest(text=text, after=after):
                turns = pq._get_single_turns([text, after], opener="‘" if text.startswith("in.") else None)
                self.assertEqual(want, pq._get_reopened_turn_start(text, turns))

    def test_a_straight_mark_without_words_after_it_is_no_open_tail(self):
        # The mark sits at an odd and at an even offset.
        for text in ('He said"…', 'She said"…'):
            with self.subTest(text=text):
                self.assertFalse(pq._is_open_worded_cut_tail(text, text.index('"')))
        self.assertTrue(pq._is_open_worded_cut_tail('He said "Wait', 8))

    def test_an_open_single_quoted_turn_reaches_the_next_cut_until_its_own_closer(self):
        def get_flags(chunks, **state):
            return [analysis["chunk_quote_context"]["enclosing_speech"]
                    for analysis in pq.iter_chunk_quote_analyses(chunks, **state)]

        for chunks, flags in (
            # A particle after a closed pair does not reopen it.
            (["민수는 ‘…’라고 했다. «…", "?!» 문이 닫혔다."], [False, False]),
            # The possessive is read at its own place in the joined chunks.
            (["The old watch rang twice.", "‘The guards’ watch «…", "?!» ended.’ Idris nodded."], [False, False, True]),
            # The closing half of a cut pause does not end the turn around it.
            (["‘Come in and wait ‘…", "…’ by the door «…", "?!» now.’ Idris nodded."], [False, True, True]),
            # The turn goes on past the possessive and ends at `there!’`.
            (["So ‘Meet me by the “old” captains’ gate\n\nand wait there!’ Idris nodded. «…", "?!» She left."],
             [False, False]),
        ):
            with self.subTest(chunks=chunks):
                self.assertEqual(flags, get_outcome(get_flags, chunks))
        # A chunk analysed alone with its previous tail reads the turn as the whole list does.
        for before, after, inside in (("‘Wait there, “…", "?” now.’ Idris nodded.", True),
                                      ("He asked for the ‘old guards’ again. «…", "?!» She left.", False)):
            with self.subTest(before=before):
                self.assertEqual([False, inside], get_outcome(get_flags, [before, after]))
                first = next(pq.iter_chunk_quote_analyses([before, after]))
                self.assertEqual([inside], get_outcome(
                    get_flags, [after], previous_tail=before, initial_depth=first["final_depth"],
                    initial_outer_opener=first.get("final_outer_opener")))
        # Only Auto roles carry the turn. Any other truthy value is not Auto.
        for roles in (True, 1):
            with self.subTest(roles=roles):
                self.assertEqual([False, roles is True], get_outcome(
                    get_flags, ["‘Wait there. «…", "?!» now.’ Idris nodded."], auto_quote_roles=roles))

    def test_a_reopened_double_quoted_turn_is_one_open_turn_only_on_request(self):
        for text, options, turns in (
            ("“Come in.\n\n“Wait there", {}, [(0, 11), (11, 22)]),
            ("“Come in.\n\n“Wait there", {"keep_open_turn": True}, [(0, 22)]),
            # An inner turn still open keeps every stretch separate.
            ("「Come in.\n\n「Wait 『there", {"keep_open_turn": True}, [(0, 11), (11, 17), (17, 23)]),
            # One paragraph alone reopens nothing, so main's stretch ends at the inner mark.
            ("„Come 『in』 now", {"keep_open_turn": True}, [(0, 6)]),
            # More than 256 paragraphs.
            ("“x" + "\n\n“x" * 257, {"keep_open_turn": True}, [(0, 1030)]),
        ):
            with self.subTest(text=text[:30], options=options):
                unpaired = []
                pq._paired_quote_intervals(text, 0, len(text), [], unpaired, **options)
                self.assertEqual(turns, unpaired)

    def test_a_cut_pause_keeps_the_callers_choice_on_mixed_siblings(self):
        text = "—» ‘One\n\n***\n\n“?…” Two.’ 'Hi.'"
        for mixed, want in (
            (True, [*narrated("—»"), spoken("One\n\n***\n\n?… Two."), *narrated("'Hi.'")]),
            (False, [*narrated("—» ‘One\n\n***"), spoken("?…"), *narrated("Two.’ 'Hi.'")]),
        ):
            with self.subTest(mixed=mixed):
                regions = pq.analyze_outer_quote_regions(text, previous_tail="«…", mixed_siblings=mixed)["regions"]
                self.assertEqual(want, [{"type": region["type"], "text": region["text"]} for region in regions])

    def test_the_cut_word_check_reads_roles_only_where_a_row_has_words(self):
        def get_mismatch(source, rows, regions, start, end):
            return get_outcome(pq._get_pause_mismatch, source, rows, [(start, end, "SPOKEN")], False, regions,
                               word_regions=regions)

        # The row holds no words after its speaker label.
        cue = {"text": "?!", "source_label": "Ada"}
        self.assertIsNone(get_mismatch(
            "?!» Then Ada: “?!” She left.",
            [spoken("?!»"), *narrated("Then"), {"type": "NARRATOR", **cue}, *narrated("She left.")],
            [*narrated("?!» Then"), {"type": "SPOKEN", **cue}, *narrated("She left.")], -1, 2))
        # The pause alone follows a notice of 2 or 260 words.
        for notice in ("He waited.", "He waited. " * 130):
            source = f"{notice} «."
            self.assertIsNone(get_mismatch(
                source, [{"type": "SYSTEM", "text": notice}, spoken(".")], [], len(source) - 2, len(source)))
        # Words past the source's end fail at their own row.
        self.assertEqual(1, get_mismatch("?!» She left.", [spoken("?!»"), *narrated("She left right now.")],
                                         narrated("?!» She left."), -1, 2))

    def test_exact_system_rows_must_pass_every_mask_view(self):
        view = {"regions": narrated("She left."), "system_masked_source": "She left."}
        stray = {**view, "system_unverified_rows": [1]}
        for kind, text, analysis, want in (
            ("SYSTEM", "She left.", view, True), ("SYSTEM", "She went.", view, False),
            ("SYSTEM", "She left.", stray, False),
            ("SYSTEM", "She left.", {**view, "system_mask_alternatives": (stray,)}, False),
            # Stray marks concern a SYSTEM row only.
            ("NARRATOR", "She left.", stray, True),
        ):
            for check_roles in (None, True, False):
                with self.subTest(kind=kind, text=text, analysis=analysis, check_roles=check_roles):
                    self.assertIs(want, pq._are_exact_system_rows_matching(
                        [{"type": kind, "text": text}], "She left.", analysis, True, check_roles=check_roles))

    def test_exact_only_recovery_checks_words_after_a_settled_restart_beside_a_notice(self):
        # `„New turn,“` settles the quote direction, so the last paragraph is narration in both gates.
        chunks = ["„Come in, ‘…", "?!’ now.“ Idris nodded. „Go home\n\nShe left. „New turn,“ he said."
                  "\n\nShe took [Skill up] home."]
        self.params.model_system = True
        analysis = list(pq.iter_chunk_quote_analyses(chunks))[1]
        for kind, want in (("NARRATOR", True), ("SPOKEN", False)):
            rows = [spoken("?!’"), spoken("now."), *narrated("Idris nodded."), spoken("Go home"), *narrated("She left."),
                    spoken("New turn,"), *narrated("he said."), {"type": kind, "text": "She took"},
                    {"type": "SYSTEM", "text": "[Skill up]"}, *narrated("home.")]
            with self.subTest(kind=kind):
                self.assertIs(want, worker.validate_segment_for_params(chunks[1], rows, self.params, analysis)["passed"])
                self.assertIs(want, pq._are_exact_system_rows_matching(rows, chunks[1], analysis, True))
                saved = bracket_roles.get_model_system_rows([spoken("Come in,"), spoken("‘…"), *rows])
                self.assertIs(want, pq.is_completed_prefix_matching(
                    saved, chunks, 2, auto_quote_roles=True, model_system=True))

    def test_exact_only_recovery_keeps_the_tag_apart_from_a_carried_turn(self):
        chunks = ["“Come in", "now,” she said."]
        for tag, want in ((narrated("she said."), True), ([spoken("she said.")], False)):
            for roles in (True, False):
                with self.subTest(tag=tag, roles=roles):
                    self.assertIs(want, pq.is_completed_prefix_matching(
                        [spoken("Come in"), spoken("now,"), *tag], chunks, 2, auto_quote_roles=roles))

    def test_a_pause_reading_needs_a_turn_that_ends_after_the_cut_half(self):
        # `’s` leaves the second mark open, so its words stay with the ordinary gate.
        for tail, spans in (("?’ ‘…’ It was late.", [(-1, 1, "SPOKEN"), (3, 5, "SPOKEN")]),
                            ("?’‘…’s odd to hear.", None)):
            with self.subTest(tail=tail):
                analyses = list(pq.iter_chunk_quote_analyses(["She sighed. ‘…", tail]))
                self.assertEqual(spans, analyses[1].get("auto_quote_spans"))

    def test_dense_pauses_index_the_reply_once(self):

        for turns in (4, 240):
            source = " ".join(["The mast creaked. “–...”"] * turns)
            rows = [row for _ in range(turns) for row in
                    (*narrated("The mast creaked."), {"type": "SPOKEN", "text": "–..."})]
            analysis = next(pq.iter_chunk_quote_analyses([source]))
            self.params.model_system = True
            with patch_family(PASS_QUALITY_FAMILY, "tokens", wraps=pq.tokens) as calls:
                report = worker.validate_segment_for_params(source, rows, self.params, analysis)
            self.assertTrue(report["passed"], report["findings"])
            with self.subTest(turns=turns):
                self.assertLessEqual(calls.call_count, 12)
        self.assert_split_recovery([source], [rows], 0, True, True)
        rows[turns - 1] = narrated("–...")[0]
        self.assert_split_recovery([source], [rows], 0, False, True)

        # Keep the raw combining mark in the source sequence, even when
        # the tokenizer composes the word. The printed separators count too.
        lead = "Mina read _ and __."
        word = "cafe\u0301"
        source = f"{lead} 「{word}…」「…?」，「?…」「…–」「{word}」 then turned."
        rows = [*narrated(lead), {"type": "SPOKEN", "text": word + "……?"}, *narrated("，"),
                {"type": "SPOKEN", "text": "?……–" + word}, *narrated("then turned.")]
        self.assert_split_recovery([source], [rows], 0, True, True)

    def test_retained_cut_does_not_waive_another_chunks_exact_text(self):
        chunks = ["“—…", "？ ”\n\n“Ready ready…” murmured the diver.\n\n“—…", "？ ”"]
        first = [{"type": "SPOKEN", "text": chunks[0]}]
        last = [{"type": "SPOKEN", "text": chunks[-1]}]
        for word in ("Ready ready…", "Ready ready"):
            middle = [{"type": "SPOKEN", "text": "？"}, {"type": "SPOKEN", "text": word},
                      *narrated("murmured the diver."), {"type": "SPOKEN", "text": "—…"}]
            self.assert_split_recovery(chunks, [first, middle, last], 1, True, True,
                                       exact=word.endswith("…"), counted=word.endswith("…"))

        # A pair of single cuts changes the routing of the middle chunk itself.
        chunks = ["‘–.", "..’\n\n“Ready ready…” murmured the diver.\n\n‘–.", "..’"]
        first = [{"type": "SPOKEN", "text": chunks[0]}]
        last = [{"type": "SPOKEN", "text": chunks[-1]}]
        for word in ("Ready ready…", "Ready ready"):
            middle = [{"type": "SPOKEN", "text": ".."}, {"type": "SPOKEN", "text": word},
                      *narrated("murmured the diver."), {"type": "SPOKEN", "text": "–."}]
            self.assert_split_recovery(chunks, [first, middle, last], 1, word.endswith("…"), False)

    def test_swapped_complete_pauses_are_refused_everywhere(self):
        # #3359. Live and counted recovery accepted the swap, and exact recovery refused it.
        for first, second in (("…—", "?…"), ("…?", "…!"), ("…—", "…?"), ("?…", "…?"), ("—…", "…—"), ("……？", "……！"),
                              ("……", "……？")):
            for gap in ("", " "):
                chunk = gap.join(f"“{text}”" for text in ("Tap tap…", first, second, "…Pull!"))
                for system in (False, True):
                    for pair in ((first, second), (second, first)):
                        for texts in (pair, (" ".join(pair),)):
                            rows = [*map(spoken, ("Tap tap…", *texts, "…Pull!"))]
                            self.assert_split_recovery([chunk], [rows], 0, pair[0] == first, system)

    def test_swapped_pauses_with_different_lengths_are_refused(self):
        for first, second in (("…?", "……?"), ("…", "……"), ("...", "....."), ("……—", "…—")):
            chunk = f"Dana looked around. “Wait…” “{first}” “{second}” Mira answered."
            lead, tag = narrated("Dana looked around."), narrated("Mira answered.")
            for system in (False, True):
                for pair in ((first, second), (second, first)):
                    rows = [*lead, *map(spoken, ("Wait…", *pair)), *tag]
                    self.assert_split_recovery([chunk], [rows], 0, pair[0] == first, system)
        for turns, reply, accepted in (
                # A dropped sign or another respelled turn does not hide the swap.
                (("…", "……!"), ("……", "…"), False), (("…?", "……?"), ("……", "…?"), False),
                (("…", "……", "………"), ("……", "…", "…"), False), (("⋯", "……"), ("⋯⋯", "..."), False),
                # Each turn can have another length when that is not the length of its neighbour, and another spelling.
                (("…", "……"), ("…", "…"), True), (("…", "……"), ("……", "……"), True), (("....", "…"), ("...", "…"), True),
                (("……", "……"), ("……", "…"), True), (("…", "……", "…"), ("…", "…", "…"), True),
                (("…", "...", "⋯"), ("...", "⋯", "…"), True), (("・・", "…"), ("…", "…"), True)):
            chunk = " ".join(["Tom looked over.", *(f"“{turn}”" for turn in turns), "he said."])
            for system in (False, True):
                self.assert_pause_reply(chunk, [*narrated("Tom looked over."), *map(spoken, reply), *narrated("he said.")],
                                        accepted, system=system, exact=False, counted=accepted and system)
        # The finding has the row that gained the length of its neighbour.
        rows = [*narrated("Tom looked over."), *map(spoken, ("……", "………")), *narrated("he said.")]
        self.assert_pause_reply("Tom looked over. “…” “……” he said.", rows, False, entry=2)
        # No reply mark fits `・・` or `。。`, so the marks beside it do not show which turn has which sign or length.
        rows = [*({"type": "SYSTEM", "text": text} for text in ("・・", "—…", "“?…”")), spoken("Yes…?"), spoken("……")]
        self.assert_pause_reply("“・・” “—…” “?…” “Yes…?” “……”", rows, True)
        rows = [*narrated("Tom looked over."), spoken("Wait…"), {"type": "SYSTEM", "text": "«。。?»"}, spoken("‥"),
                {"type": "SYSTEM", "text": "“…—”"}, spoken("Wait…"), *narrated("he said.")]
        self.assert_pause_reply("Tom looked over.“Wait…” «。。?»“‥” “…—”“Wait…” he said.", rows, True)

    def test_pause_keeps_its_own_sign_beside_a_plain_pause(self):
        # #3359. A plain pause agrees with any sign, so only the whole sequence shows that a sign moved.
        lead, tag = narrated("Tom looked over."), narrated("he said.")
        for turns, reply, accepted in ((("…", "…?"), ("…?", "…"), False), (("…?", "…"), ("…", "…?"), False),
                                       (("…", "…", "…!"), ("…!", "…", "…"), False),
                                       (("…!", "…", "…?"), ("…!", "…?", "…"), False), (("…—", "…"), ("…", "…–"), False),
                                       # A dropped, added or turned sign passes, as it does beside words.
                                       (("…", "…?"), ("…", "…"), True), (("…!", "…", "…?"), ("…!", "…", "…"), True),
                                       (("…?!", "…?"), ("…?", "…"), True), (("…", "…"), ("…?", "…"), True),
                                       (("…?", "…!"), ("?…", "…!"), True)):
            chunk = " ".join(["Tom looked over.", *(f"“{turn}”" for turn in turns), "he said."])
            for system in (False, True):
                self.assert_pause_reply(chunk, [*lead, *map(spoken, turns), *tag], True, system=system)
                self.assert_pause_reply(chunk, [*lead, *map(spoken, reply), *tag], accepted, system=system,
                                        exact=False, counted=accepted and system)
        for system in (False, True):
            # Narration between the pauses does not hide the swap.
            for first, second in (("…", "…?"), ("…?", "…")):
                self.assert_pause_reply("Tom looked over. “…” … “…?” he said.",
                                        [*lead, spoken(first), *narrated("…"), spoken(second), *tag], first == "…",
                                        system=system)
            # The sign in front of a pause can be the stop of the words in the same row.
            for first in ("Ready! …", "Ready!…"):
                self.assert_pause_reply("Tom looked over. “Ready!” “…” “…!” he said.",
                                        [*lead, spoken(first), spoken("…"), *tag], True, system=system, exact=False,
                                        counted=system)
            # The next words can have the dash in the last row.
            self.assert_pause_reply("Tom looked over. “…—” “…” “—Go on” he said.",
                                    [*lead, spoken("…"), spoken("… —Go on"), *tag], True, system=system, exact=False,
                                    counted=system)

    def test_padded_pause_preserves_the_neighbouring_command(self):
        chunk = "Tom looked over. ‘ …? ’ “Stop now!”"
        for system in (False, True):
            for role in ("SPOKEN", "NARRATOR"):
                rows = [*narrated("Tom looked over."), {"type": "SPOKEN", "text": "…?"},
                        {"type": role, "text": "Stop now!"}]
                self.assert_pause_reply(chunk, rows, role == "SPOKEN", system=system)

    def test_marks_at_one_position_belong_to_their_turns(self):
        for lead, first, pause, tag, chunk in (
                ("Tom looked over.", "Wait…", "…", "he said.", "Tom looked over. “Wait…” “…” he said."),
                ("トムは見た。", "待って……", "……？", "と彼は言った。", "トムは見た。「待って……」「……？」と彼は言った。")):
            start = [*narrated(lead), {"type": "SPOKEN", "text": first}]
            self.assert_pause_reply(chunk, start + narrated(tag), False)
            self.assert_pause_reply(chunk, start + narrated(pause, tag), False)
            self.assert_pause_reply(chunk, [*start, {"type": "SPOKEN", "text": pause}, *narrated(tag)], True)
        chunk = "He paused… “…!” “…? Wait.”"
        for lead in ("He paused.", "He paused…"):
            rows = [*narrated(lead), {"type": "SPOKEN", "text": "…!"}, {"type": "SPOKEN", "text": "…? Wait."}]
            self.assert_pause_reply(chunk, rows, True, exact=lead.endswith("…"))
            self.assert_pause_reply(chunk, rows[:1] + rows[2:], False)

    def test_one_dot_run_cannot_supply_two_pauses(self):
        chunk = "Tom looked over. “…” “…” he said."
        for marks in (".. . .", ". . ..", ".. ..", "……", "…...", "...…", "… …"):
            rows = [*narrated("Tom looked over."), {"type": "SPOKEN", "text": marks}, *narrated("he said.")]
            self.assert_pause_reply(chunk, rows, marks == "… …")
        self.assert_pause_reply(chunk, [*narrated("Tom looked over."), {"type": "SPOKEN", "text": ".."},
                                        {"type": "SPOKEN", "text": ".."}, *narrated("he said.")], True, exact=False)

    def test_pause_row_cannot_borrow_later_spoken_words(self):
        chunk = "Tom looked over. “…!” he said. “…?” she said. “he said.”"
        lead = narrated("Tom looked over.")
        end = [*narrated("she said."), {"type": "SPOKEN", "text": "he said."}]
        for system in (False, True):
            self.assert_pause_reply(chunk, [*lead, {"type": "SPOKEN", "text": "…! he said. …?"}, *end],
                                    False, system=system)
            self.assert_pause_reply(chunk, [*lead, {"type": "SPOKEN", "text": "…!"}, *narrated("he said."),
                                            {"type": "SPOKEN", "text": "…?"}, *end], True, system=system)

    def test_closed_and_split_pauses_each_need_their_own_marks(self):
        half = {"type": "SPOKEN", "text": "…"}
        closed = {"type": "SPOKEN", "text": "…!"}
        for opener, closer in (*pq._PAIRED, ("‘", "’")):
            for leading in (False, True):
                if leading:
                    chunk = f"…{closer} “…!” she said."
                    before = (f"He left. {opener}?", [*narrated("He left."), {"type": "SPOKEN", "text": "?"}])
                    after = None
                else:
                    chunk = f"He waited. “…!” {opener}…"
                    before, after = None, f"?{closer} He left."
                for marks, accepted in (([closed, half], True), ([half], False), ([closed], False),
                                        ([*narrated("…!"), half], False), ([closed, *narrated("…")], False),
                                        ([dict(half, text="… …!" if leading else "…! …")], True)):
                    rows = marks[::-1] + narrated("she said.") if leading else narrated("He waited.") + marks
                    self.assert_pause_reply(chunk, rows, accepted, system=False, before=before, after=after)

        # A joined legacy row still has to own both marks as speech.
        chunks = ["“...", "—”‘?…’ The latch fell."]
        replies = [[{"type": "SPOKEN", "text": "“..."}],
                   [{"type": "SPOKEN", "text": "—”"}, {"type": "SPOKEN", "text": "‘?…’"},
                    *narrated("The latch fell.")]]
        saved, resolutions = self.get_worker_batches(chunks, replies, system=True)
        wrong = [*narrated(saved[1][0]["text"] + "”" + saved[1][1]["text"]), saved[1][2]]
        analysis = list(pq.iter_chunk_quote_analyses(chunks))[1]
        self.assertFalse(worker.validate_segment_for_params(chunks[1], wrong, self.params, analysis)["passed"])
        self.assert_worker_recovery(chunks, [saved[0], wrong], resolutions, exact=False, counted=False)

        # A split half competes for a worded neighbour's mark too.
        for separate in (False, True):
            turn = dict(half, text="Wait… …" if separate else "Wait…")
            self.assert_pause_reply("Tom looked over. “Wait…” “…", [*narrated("Tom looked over."), turn],
                                    separate, system=False, after="?” he said.")
            turn = dict(half, text="… … Wait." if separate else "… Wait.")
            self.assert_pause_reply("…” “… Wait.” he said.", [turn, *narrated("he said.")], separate,
                                    system=False, before=("He left. “?", [*narrated("He left."), dict(half, text="?")]))

    def test_pause_punctuation_and_neighbouring_rows(self):
        lead, tag = narrated("Tom looked over."), narrated("he said.")
        pause = {"type": "SPOKEN", "text": "…"}
        chunk = "Tom looked over. “…?” he said."
        for mark in ("… !", "…-!", "… ?", "…-?"):
            self.assert_pause_reply(chunk, [*lead, dict(pause, text=mark), *tag], mark.endswith("?"), exact=False)
        for text in ("?", "\u2060"):
            self.assert_pause_reply(chunk, [*lead, pause, *narrated(text), *tag], text != "?", exact=False)
        for mark in ("…?!", "…!"):
            self.assert_pause_reply("Tom looked over. “…?” ? he said.",
                                    [*lead, dict(pause, text=mark), *narrated("?"), *tag], mark == "…?!", exact=False)
        for middle in ([], narrated("…")):
            self.assert_pause_reply("Tom looked over. “…” “…” he said.",
                                    [*lead, pause, *middle, pause, *tag], not middle)
        for role in ("SPOKEN", "NARRATOR"):
            self.assert_pause_reply("…’. “…!” she said.", [dict(pause, type=role), *narrated("."),
                                    dict(pause, text="…!"), *narrated("she said.")], role == "SPOKEN",
                                    system=False, before=("He left. ‘?", [*narrated("He left."), dict(pause, text="?")]))

    def test_retry_names_the_narrated_mark_or_the_missing_row(self):
        chunk = "He looked over… “…” he said."
        self.assert_pause_reply(chunk, narrated("He looked over… …", "he said."), False, entry=1)
        self.assert_pause_reply(chunk, narrated("He looked over…", "he said."), False, entry=2)
        self.assert_pause_reply(chunk, [*narrated("He looked over…"), {"type": "SPOKEN", "text": "…"},
                                        *narrated("he said.")], True)

    def test_missing_pause_names_the_row_before_the_tag(self):
        chunk = "Tom looked over. “……” he said. “…?” she asked."
        rows = [*narrated("Tom looked over."), {"type": "SPOKEN", "text": "…"}, *narrated("he said."),
                {"type": "SPOKEN", "text": "…?"}, *narrated("she asked.")]
        self.assertTrue(worker.validate_segment_for_params(chunk, rows, self.params)["passed"])
        for index in (1, 3):
            for replacement in ([], [{"type": "SPOKEN", "text": "."}], narrated("...")):
                with self.subTest(index=index, replacement=replacement):
                    reply = rows[:index] + replacement + rows[index + 1:]
                    report = worker.validate_segment_for_params(chunk, reply, self.params)
                    self.assertIn(("quote_region_misclassified", index + 1),
                                  [(f["code"], f["entry_number"]) for f in report["findings"]])

        # Both rows match the last narration region. Only the first lost a pause.
        chunk = "He waited. “…” She left. He waited. She left."
        rows = narrated("He waited. She left.", "He waited. She left.")
        report = worker.validate_segment_for_params(chunk, rows, self.params)
        self.assertIn(("quote_region_misclassified", 1),
                      [(f["code"], f.get("entry_number")) for f in report["findings"]])

        for original, expected in (("Tom stopped.", 1), ("Tom stopped…", 2)):
            chunk = original + " “…” he said."
            report = worker.validate_segment_for_params(chunk, narrated("Tom stopped…", "he said."), self.params)
            self.assertIn(("quote_region_misclassified", expected),
                          [(f["code"], f.get("entry_number")) for f in report["findings"]])

    def test_labelled_pause_resume_requires_all_original_rows(self):
        chunk = "Intro.\n\nMara「…？」\n\nShe left."
        rows = next(pq.iter_chunk_quote_analyses([chunk]))["regions"]
        self.assert_resume([chunk], [3], rows, True)
        for changed in ([*rows[:2], *narrated("She stayed.")], [*rows[:2], *narrated("")],
                        [dict(rows[0], type="SPOKEN"), *rows[1:]], rows[:-1]):
            with self.subTest(changed=changed):
                self.assert_resume([chunk], [len(changed)], changed, False)

    def test_label_marks_and_truncated_replies_do_not_supply_a_pause(self):
        for label in ("Mara", "Mara…"):
            chunk = f"Intro.\n\n{label}「…？」\n\nShe left."
            rows = next(pq.iter_chunk_quote_analyses([chunk]))["regions"]
            with self.subTest(label=label):
                self.assert_resume([chunk], [3], rows, True)
                retained = [rows[0], {"type": "SPOKEN", "text": label + "…？"}, rows[2]]
                self.assert_resume([chunk], [3], retained, True)
                self.assert_resume([chunk], [3], [rows[0], dict(rows[1], type="NARRATOR"), rows[2]], False)
                report = worker.validate_segment_for_params(chunk, rows[:1], self.params)
                self.assertIn("quote_region_misclassified", [f["code"] for f in report["findings"]])

    def test_system_pause_resume_requires_opt_in(self):
        chunk = "Tom looked over. “…?” he asked."
        rows = [*narrated("Tom looked over."), {"type": "SYSTEM", "text": "…?"}, *narrated("he asked.")]
        self.assert_resume([chunk], [3], rows, False)
        self.assertTrue(pq.is_completed_prefix_matching(rows, [chunk], 1, auto_quote_roles=True, model_system=True))

    def test_bare_first_chunk_keeps_ordinary_resume(self):
        chunks = ["“…” he said. Then", "she left."]
        first = next(pq.iter_chunk_quote_analyses(chunks))
        self.assertNotIn("auto_quote_pauses", first)
        self.assertTrue(pq.is_completed_prefix_matching(
            narrated("… he said. Then she left."), chunks, 2, auto_quote_roles=True))
        self.assert_resume([chunks[0]], [1], narrated("… he said. Then"), False)

    def test_split_pause_folds_width_and_doubled_dots(self):
        chunks = ["He looked up. 「……", "？」 She left."]
        left, right = pq.iter_chunk_quote_analyses(chunks)
        for role in ("SPOKEN", "NARRATOR"):
            for chunk, analysis, rows in (
                    (chunks[0], left, [*narrated("He looked up."), {"type": role, "text": "..."}]),
                    (chunks[1], right, [{"type": role, "text": "?"}, *narrated("She left.")])):
                with self.subTest(chunk=chunk, role=role):
                    report = worker.validate_segment_for_params(chunk, rows, self.params, analysis)
                    self.assertEqual(role == "SPOKEN", report["passed"], report["findings"])

    def test_split_pause_accepts_folded_marks_but_needs_the_actual_half(self):
        chunks = ["He looked up. “…", "?” “Stay,” he said."]
        left, right = pq.iter_chunk_quote_analyses(chunks)
        self.params.model_system = True
        for role in ("SPOKEN", "SYSTEM", "NARRATOR"):
            rows = [*narrated("He looked up."), {"type": role, "text": "..."}]
            report = worker.validate_segment_for_params(chunks[0], rows, self.params, left)
            # The independent SYSTEM text check still rejects this split on main.
            expected = {"SPOKEN": [], "SYSTEM": ["segment_text_mismatch"], "NARRATOR": ["quote_region_misclassified"]}
            self.assertEqual(expected[role], [f["code"] for f in report["findings"]])
        rows = [{"type": "SPOKEN", "text": "Stay,"}, *narrated("he said.")]
        report = worker.validate_segment_for_params(chunks[1], rows, self.params, right)
        self.assertEqual(["quote_region_misclassified"], [f["code"] for f in report["findings"]])

    def test_each_literal_pause_needs_its_own_spoken_marks(self):
        lead = "He waited…? Then he stopped."
        chunk = lead + " “…?” he asked. “…?” she said."
        self.params.model_system = True
        for first, second, accepted in (("SPOKEN", "SYSTEM", True), ("NARRATOR", "SPOKEN", False),
                                        ("SPOKEN", "NARRATOR", False)):
            with self.subTest(first=first, second=second):
                rows = [*narrated(lead), {"type": first, "text": "...?"}, *narrated("he asked."),
                        {"type": second, "text": "…?"}, *narrated("she said.")]
                report = worker.validate_segment_for_params(chunk, rows, self.params)
                self.assertEqual(accepted, report["passed"], report["findings"])
        for changed in ([], [{"type": "SPOKEN", "text": "…!"}],
                        [{"type": "SPOKEN", "text": "…"}, *narrated("?")]):
            with self.subTest(changed=changed):
                rows = [*narrated(lead), {"type": "SPOKEN", "text": "...?"}, *narrated("he asked."),
                        *changed, *narrated("she said.")]
                report = worker.validate_segment_for_params(chunk, rows, self.params)
                self.assertIn("quote_region_misclassified", [f["code"] for f in report["findings"]])

    def test_printed_label_does_not_displace_the_pause(self):
        chunk = "Intro.\n\nMara「…？」\n\nShe left."
        analysis = next(pq.iter_chunk_quote_analyses([chunk]))
        rows = analysis["regions"]
        self.assertEqual("Mara", rows[1]["source_label"])
        for role in ("SPOKEN", "NARRATOR"):
            reply = [rows[0], dict(rows[1], type=role), rows[2]]
            report = worker.validate_segment_for_params(chunk, reply, self.params, analysis)
            self.assertEqual(role == "SPOKEN", report["passed"], report["findings"])
            self.assert_resume([chunk], [3], reply, role == "SPOKEN")
        for label in ({}, {"source_label": "Lina"}):
            with self.subTest(label=label):
                changed = {"type": "SPOKEN", "text": "…？", **label}
                self.assert_resume([chunk], [3], [rows[0], changed, rows[2]], False)

    def test_literal_nested_speech_and_pause_stay_presegmented(self):
        for gap, body in (("", "…"), ("\n\n", "…！")):
            chunk = f"「『青い空』を読め」と彼は言った。{gap}「{body}」"
            rows = [{"type": "SPOKEN", "text": "青い空を読め"}, *narrated("と彼は言った。"),
                    {"type": "SPOKEN", "text": body}]
            with self.subTest(body=body):
                decision, = worker.get_step1_quote_decisions([chunk], self.params)
                self.assertEqual((rows, "quote_presegmented", "auto_quote_roles_skipped_no_auto_quote_spans"),
                                 decision)
                self.assertTrue(worker.validate_segment_for_params(chunk, rows, self.params)["passed"])
                self.assert_resume([chunk], [3], rows, True)
                self.assert_resume([chunk], [3], rows[:-1] + narrated(body), False)
                marked = [{"type": "SPOKEN", "text": "『青い空』を読め"}, *rows[1:]]
                self.assertFalse(worker.validate_segment_for_params(chunk, marked, self.params)["passed"])
                self.assert_resume([chunk], [3], marked[:-1] + narrated(body), False)

    def test_live_pause_shapes_and_near_misses(self):
        for quote, pause in PAUSE_CASES:
            with self.subTest(quote=quote):
                chunk = "\n\n".join((MOTTO, HINT, quote))
                rows = narrated(MOTTO, HINT)
                report = worker.validate_segment_for_params(chunk, rows + narrated(quote), self.params)
                self.assertEqual([] if not pause else [("quote_region_misclassified", 3)],
                                 [(f["code"], f["entry_number"]) for f in report["findings"]])
                if pause:
                    spoken = rows + [{"type": "SPOKEN", "text": quote[1:-1].strip()}]
                    report = worker.validate_segment_for_params(chunk, spoken, self.params)
                    self.assertTrue(report["passed"], report["findings"])

    def test_resume_pause_shapes_and_near_misses(self):
        for quote, pause in PAUSE_CASES:
            for prefix in ((MOTTO, HINT), ()) if pause else ((MOTTO, HINT),):
                chunks = ["\n\n".join((*prefix, quote))]
                rows = narrated(*prefix)
                with self.subTest(quote=quote, prefix=prefix):
                    self.assert_resume(chunks, [len(rows) + 1], rows + narrated(quote), not pause)
                    if pause:
                        self.assert_resume(chunks, [len(rows) + 1],
                                           rows + [{"type": "SPOKEN", "text": quote[1:-1].strip()}], True)

    def assert_resume(self, chunks, counts, rows, accepted):
        expected = [decision[1] for decision in worker.get_step1_quote_decisions(chunks, self.params)]
        for controls in ({}, dict(segment_controls=self.params, quote_resolutions=expected,
                                  resolutions=[r or "clean" for r in expected], segment_chunk_counts=counts)):
            with self.subTest(counts=controls.get("segment_chunk_counts")):
                self.assertEqual(accepted, pq.is_completed_prefix_matching(
                    rows, chunks, len(chunks) if counts is None else len(counts), auto_quote_roles=True, **controls))

    def test_live_split_pause_requires_both_halves_spoken(self):
        for left, right in SPLIT_PAUSES:
            chunks = [left, right]
            analyses = pq.iter_chunk_quote_analyses(chunks)
            for chunk, body, analysis in zip(chunks, (left[1:], right[:-1]), analyses, strict=True):
                with self.subTest(chunks=chunks, chunk=chunk):
                    spoken = [{"type": "SPOKEN", "text": body}]
                    report = worker.validate_segment_for_params(chunk, spoken, self.params, analysis)
                    self.assertTrue(report["passed"], report["findings"])
                    for text in (body, chunk):
                        report = worker.validate_segment_for_params(chunk, narrated(text), self.params, analysis)
                        self.assertEqual(["quote_region_misclassified"], [f["code"] for f in report["findings"]])

    def test_split_pause_keeps_neighbouring_quotes_under_the_live_gate(self):
        speech = "Oh! Mr Vane, you will never guess what has happened!"
        for lead, quote, tail in (("Nobody in our house could ever say", "“sorry”", "and mean it."),
                                  ("She wrote the word", "“sorry”", "twice."),
                                  ("She heard the", f'"{speech}"', "which burst from the doorway.")):
            line = f"{lead} {quote} {tail}"
            for before in (False, True):
                chunks = [line + "\n\n“…", "?”"] if before else ["“…", "?”\n\n" + line]
                slot = 0 if before else 1
                analysis = list(pq.iter_chunk_quote_analyses(chunks))[slot]
                for pause, spoken in (("SPOKEN", True), ("SPOKEN", False), ("NARRATOR", True)):
                    with self.subTest(line=line, before=before, pause=pause, spoken=spoken):
                        edge = [{"type": pause, "text": "…" if before else "?"}]
                        middle = [*narrated(lead), {"type": "SPOKEN", "text": quote[1:-1]}, *narrated(tail)]
                        rows = middle if spoken else narrated(line)
                        rows = rows + edge if before else edge + rows
                        report = worker.validate_segment_for_params(chunks[slot], rows, self.params, analysis)
                        self.assertEqual(spoken and pause == "SPOKEN", report["passed"], report["findings"])
                        if spoken:
                            left = rows if before else [{"type": "SPOKEN", "text": "…"}]
                            right = [{"type": "SPOKEN", "text": "?"}] if before else rows
                            self.assert_resume(chunks, [len(left), len(right)], left + right, pause == "SPOKEN")

    def test_resume_split_pause_checks_each_chunk_and_its_neighbours(self):
        for left, right in SPLIT_PAUSES:
            for context in (False, True):
                chunks = [HINT + "\n\n" + left, right + "\n\n" + TAG] if context else [left, right]
                first = narrated(HINT) if context else []
                last = TAIL if context else []
                counts = [len(first) + 1, len(last) + 1]
                head = [{"type": "SPOKEN", "text": left[1:]}]
                tail = [{"type": "SPOKEN", "text": right[:-1]}]
                with self.subTest(chunks=chunks):
                    self.assert_resume(chunks, counts, first + head + tail + last, True)
                    self.assert_resume(chunks, counts[:1], first + narrated(left), False)
                    self.assert_resume(chunks, counts, first + head + narrated(right) + last, False)
                    if context:
                        bad_tag = narrated("“Wait here,”", "Mara said.")
                        # The marks of the next speech show its role on resume too (#3339).
                        self.assert_resume(chunks, counts, first + head + tail + bad_tag, False)
                        analysis = list(pq.iter_chunk_quote_analyses(chunks))[1]
                        report = worker.validate_segment_for_params(chunks[1], tail + bad_tag, self.params, analysis)
                        self.assertFalse(report["passed"])

    def assert_saved_system(self, phrase, message, accepted):
        # The model also narrated an unrelated default in this same chunk.
        hint = "She wrote “A” twice."
        chunk = "\n\n".join((phrase, MOTTO, hint, TAG))
        opening, closing = ("“", "”") if "“" in phrase else ("‘", "’")
        before, rest = phrase.split(opening)
        after = rest.split(closing)[1]
        reply = narrated(before.strip()) + [{"type": "SYSTEM", "text": message}]
        reply += narrated(after.strip(), MOTTO, hint) + TAIL
        saved = bracket_roles.get_model_system_rows(reply)
        self.assertEqual(accepted, pq.is_completed_prefix_matching(saved, [chunk], 1, auto_quote_roles=True))

    def test_saved_system_hint_without_marks_resumes_with_system_off(self):
        self.assert_saved_system(HINT, "sorry", True)

    def test_saved_system_hint_with_marks_resumes_with_system_off(self):
        self.assert_saved_system(HINT, "“sorry”", True)

    def test_saved_system_narrator_rule_without_marks_resumes_with_system_off(self):
        self.assert_saved_system("The sign read “Closed” in red.", "Closed", True)

    def test_saved_system_narrator_guess_without_marks_resumes_with_system_off(self):
        self.assert_saved_system("He copied, ‘never close’ in blue.", "never close", True)

    def test_saved_system_needs_marks_for_a_newly_freed_speech_guess_with_system_off(self):
        phrase = "He copied the old motto “We never close!” in blue."
        self.assert_saved_system(phrase, "We never close!", False)
        self.assert_saved_system(phrase, "“We never close!”", True)
        # With a full stop, the quote is a hint like any other (#2928).
        self.assert_saved_system(phrase.replace("!", "."), "We never close.", True)

    def test_punctuation_does_not_bind_a_guess_or_free_a_rule(self):
        for phrase, default in (
                ("He swung the blade, “cleaving the air” in one stroke.", True),
                ("He copied the old motto “We never close,” in blue.", True),
                ("He copied the old motto “We never close.” in blue.", True),
                ("She said, “Stay here.”", False),
                ("“Go now,” she said.", False)):
            with self.subTest(phrase=phrase):
                chunk = "\n\n".join((phrase, HINT, TAG))
                analysis = next(pq.iter_chunk_quote_analyses([chunk], auto_quote_roles=True))
                span = (phrase.index("“"), phrase.index("”"), "SPOKEN")
                self.assertEqual(default, span in analysis["auto_quote_defaults"])
                self.assertIn((*span[:2], None) if default else span,
                              pq.get_auto_quote_reply_spans(chunk, analysis, True))
                if default:
                    # The guess alone sends its chunk to the model, and the reply's role is the one that counts (#2928).
                    plain = "\n\n".join((phrase, TAG))
                    message = SimpleNamespace(content=json.dumps(narrated(phrase) + TAIL, ensure_ascii=False))
                    client = Mock()
                    client.chat.completions.create.return_value = SimpleNamespace(
                        choices=[SimpleNamespace(message=message, finish_reason="stop")], usage=None)
                    rows = worker.segment_chunk_adaptively(client, "stub", plain, self.params)
                    client.chat.completions.create.assert_called_once()
                    self.assertEqual(narrated(phrase) + TAIL, rows)

                report = worker.validate_segment_for_params(chunk, narrated(phrase, HINT) + TAIL,
                                                            self.params, analysis)
                self.assertEqual([] if default else ["quote_region_misclassified"],
                                 [finding["code"] for finding in report["findings"]])

    def test_mixed_prefix_uses_the_same_defaults_with_or_without_saved_counts(self):
        # The dropped comma in the second chunk requires B1's per-chunk check.
        first = "Players could pick the ‘Extreme’ mode. " + BOUND_MOTTO
        second = ("Mira walked along the narrow stone path beside the harbor, watching the brass lanterns sway "
                  "in the evening breeze. She paused beside the wooden gate, adjusted her heavy wool cloak, "
                  "and stepped onto the wet cobblestones.")
        chunks = [first + "\n\n" + TAG, second]
        decisions = worker.get_step1_quote_decisions(chunks, self.params)
        self.assertEqual((pq.QUOTE_PRESEGMENTED, "auto_quote_roles_agree"), decisions[0][1:])
        self.assertIn({"type": "SPOKEN", "text": "We never close!"}, decisions[0][0])
        self.assertIsNone(decisions[1][1])
        rows = narrated(first) + TAIL + narrated(second.replace("harbor,", "harbor"))
        self.assertFalse(pq.is_completed_prefix_matching(rows, chunks, 2, auto_quote_roles=True))
        for counts in (None, [3, 1]):
            with self.subTest(counts=counts):
                # These rows narrate a speech that the saved label says the marks settled.
                self.assertFalse(pq.is_completed_prefix_matching(
                    rows, chunks, 2, auto_quote_roles=True, segment_controls=self.params,
                    quote_resolutions=[decision[1] for decision in decisions],
                    resolutions=[pq.QUOTE_PRESEGMENTED, "clean"], segment_chunk_counts=counts))
                settled = decisions[0][0]
                self.assertTrue(pq.is_completed_prefix_matching(
                    [*settled, rows[-1]], chunks, 2, auto_quote_roles=True, segment_controls=self.params,
                    quote_resolutions=[decision[1] for decision in decisions],
                    resolutions=[pq.QUOTE_PRESEGMENTED, "clean"], segment_chunk_counts=counts and [len(settled), 1]))

    def test_listed_pause_spellings_stay_speech_on_every_recovery_path(self):
        # #3320: each owner-listed spelling is a pause, live and on every recovery path.
        lead, tag = "Tom looked over.", "he said."
        for quote in ("“– …”", "“- ...”", "“— …”", "“....?”", "“…...?”", "“?!…”", "“⋯？”", "“⋯⋯”",
                      "「・・・」", "「。。。」", "「‥」", "『―…』", "'…?'", "「・・」", "「。。」", "「？・・」"):
            # A bare pause beside another chunk keeps main's recovery rule (`“…”`).
            bare = quote in ("“⋯⋯”", "「・・・」", "「。。。」", "「‥」", "「・・」", "「。。」")
            chunks = [f"{lead} {quote} {tag}"] + ([] if bare else ["The watch continued."])
            body = quote[1:-1].strip()
            after = [] if bare else [narrated("The watch continued.")]
            for system in (False, True):
                with self.subTest(quote=quote, system=system):
                    spoken = [*narrated(lead), {"type": "SPOKEN", "text": body}, *narrated(tag)]
                    self.assert_split_recovery(chunks, [spoken, *after], 0, True, system)
                    for rows in ([*narrated(lead), *narrated(quote), *narrated(tag)], narrated(chunks[0])):
                        self.assert_split_recovery(chunks, [rows, *after], 0, False, system)

    def test_listed_pause_spellings_split_at_a_cut_need_both_halves_spoken(self):
        # #3320 at a chunk edge: a narrated half is refused on every path.
        for left, right in (("“– ", "…”"), ("“....", "?”"), ("“?!", "…”"), ("“⋯", "？”"), ("「・", "・・」"),
                            ("「。", "。。」"), ("『―", "…』"), ("“….", "..?”"), ("“— .", "..”")):
            chunks = [left.strip(), right]
            head, tail = [{"type": "SPOKEN", "text": left[1:].strip()}], [{"type": "SPOKEN", "text": right[:-1]}]
            for system in (False, True):
                with self.subTest(left=left, right=right, system=system):
                    self.assert_split_recovery(chunks, [head, tail], 1, True, system)
                    self.assert_split_recovery(chunks, [head, narrated(right)], 1, False, system)
                    self.assert_split_recovery(chunks, [narrated(left.strip()), tail], 0, False, system)

    def test_two_mark_pauses_split_at_a_cut_need_both_halves_spoken(self):
        # Owner 2026-12-17: two `・` or `。` are a pause, exactly like three.
        for left, right in (("「・", "・」"), ("「。", "。」"), ("“・", "・”"), ("“。", "。”"), ("‘・", "・’"),
                            ("『。", "。』"), ("「？・", "・」"), ("「・", "・？」"), ("「—・", "・」"),
                            ("“– 。", "。”"), ("「…", "。。」"), ("「 ・", "・ 」")):
            cjk = left[0] in "「『"
            for lead, tag in (("", ""), ("太郎は振り返った。", "と言った。") if cjk else ("Tom looked over.", "he said.")):
                chunks = [f"{lead}{'' if cjk else ' '}{left}".lstrip(), f"{right}{'' if cjk else ' '}{tag}".rstrip()]
                head = [*(narrated(lead) if lead else []), {"type": "SPOKEN", "text": left[1:].strip()}]
                tail = [{"type": "SPOKEN", "text": right[:-1].strip()}, *(narrated(tag) if tag else [])]
                for system in (False, True):
                    with self.subTest(left=left, right=right, lead=lead, system=system):
                        self.assert_split_recovery(chunks, [head, tail], 1, True, system)
                        self.assert_split_recovery(chunks, [head, narrated(chunks[1])], 1, False, system)
                        self.assert_split_recovery(chunks, [narrated(chunks[0]), tail], 0, False, system)

    def test_two_marks_inside_worded_quotes_keep_the_ordinary_cut_rule(self):
        # A typo, a bullet, a dot between names or a two-dot leader in a number
        # is not a pause. Cut between the marks, main's ordinary cut rule decides.
        for quote in ("「分かった。。」", "“Fine。。”", "「・・項目一」", "“・・ Item one”", "「ア・・イ」",
                      "“Anna・・Lee”", "「ああ。。ああ」", "「・・あ・・」", "“3。。5”", "「1・・2」"):
            k = next(i for i in range(len(quote)) if quote[i] in "・。" and quote[i + 1] == quote[i]) + 1
            self.assert_ordinary_cut([quote[:k], quote[k:]])
        # One mark, or two different marks, is not a pause either.
        for chunks in (["「・", "。」"], ["“。", "・”"], ["「・", "？」"], ["「？", "。」"], ["“。", "!”"]):
            self.assert_ordinary_cut(chunks)

    def assert_ordinary_cut(self, chunks):
        # Spoken halves pass. A narrated half fails live and resumes on main's saved-word rule.
        head = [{"type": "SPOKEN", "text": chunks[0][1:].strip()}]
        tail = [{"type": "SPOKEN", "text": chunks[1][:-1].strip()}]
        for system in (False, True):
            with self.subTest(chunks=chunks, system=system):
                self.assert_split_recovery(chunks, [head, tail], 1, True, system)
                self.assert_split_recovery(chunks, [head, narrated(chunks[1])], 1, False, system,
                                           exact=True, counted=True)
                self.assert_split_recovery(chunks, [narrated(chunks[0]), tail], 0, False, system,
                                           exact=True, counted=True)

    def test_elided_word_does_not_open_a_quote_around_a_later_pause(self):
        # #3322: `rock ‘n’ roll` and `give ‘em` no longer pair with the pause's closer at the chunk's end or
        # before a new paragraph; `o’clock` opens nothing. Only the mark's own word is evidence
        # (`_LOCAL_ELISION`). A reopened next paragraph keeps the main reading
        # (`test_speech_opened_by_or_around_an_elided_looking_word_keeps_the_main_reading`).
        # fix10 shape A (deliberate hand-back): with the pause in the chunk's last paragraph and a next chunk
        # with no paragraph end, speech may cross that chunk, so the elided word keeps main's reading: the
        # exact match alone refuses the pause spoken, and the pause narrated passes as on main.
        for lead in ("They played rock ‘n’ roll.", "They played rock ‘n roll.", "Give ‘em room.", "At five o’clock it rang."):
            for pause, later in itertools.product(("‘…?’", "‘—…’", "‘⋯’"), ("", "\n\nThen she came back.")):
                chunk = f"{lead} She turned. {pause} He left.{later}"
                for system in (False, True):
                    with self.subTest(lead=lead, pause=pause, later=later, system=system):
                        if later or "o’clock" in lead:
                            self.assert_pause_after_elision(chunk, pause, system)
                            continue
                        chunks, after = [chunk, "The watch continued."], [narrated("The watch continued.")]
                        spoken = [*narrated(f"{lead} She turned."), {"type": "SPOKEN", "text": pause[1:-1]},
                                  *narrated("He left.")]
                        for rows, expected in ((spoken, "10111"), ([*spoken[:1], *narrated(pause), *spoken[2:]], "11111"),
                                               (narrated(chunk), "11111")):
                            self.assertEqual(self.get_recovery_bits(chunks, [rows, *after], 0, system), expected)

    def test_korean_particle_glued_to_a_closed_single_quote(self):
        # #3054: `‘…했다.’라고` closes like the spaced form and does not swallow the next turn.
        for thought in ("이상한 일인데.", "정말 그럴까?", "...", "…?", "그렇구나⋯"):
            glued, spaced = (f"민수는 속으로 ‘{thought}’{gap}라고 생각했다. 곧 지영이가 물었다. “무슨 생각해?”"
                             for gap in ("", " "))
            with self.subTest(thought=thought):
                analysis = pq.analyze_outer_quote_regions(glued, auto_quote_roles=True)
                self.assertFalse(analysis["uncertain_single_quoted_speech"])
                self.assertEqual(
                    worker.quote_regions_decision("auto", spaced, pq.analyze_outer_quote_regions(spaced), with_reason=True),
                    worker.quote_regions_decision("auto", glued, analysis, with_reason=True))
            rows = [*narrated("민수는 속으로"), {"type": "SPOKEN", "text": thought},
                    *narrated("라고 생각했다. 곧 지영이가 물었다."), {"type": "SPOKEN", "text": "무슨 생각해?"}]
            after = [narrated("그날 밤은 조용했다.")]
            chunks = [glued, "그날 밤은 조용했다."]
            for system in (False, True):
                with self.subTest(thought=thought, system=system):
                    self.assert_split_recovery(chunks, [rows, *after], 0, True, system)
                    swallowed = [*narrated(f"민수는 속으로 ‘{thought}’라고 생각했다. 곧 지영이가 물었다."), rows[-1]]
                    self.assert_split_recovery(chunks, [swallowed, *after], 0, False, system)
                    self.assert_split_recovery(chunks, [[rows[0], *narrated(f"‘{thought}’"), *rows[2:]], *after],
                                               0, False, system)
        # Without sentence punctuation the closer stays an apostrophe, as on main.
        bare = "민수는 속으로 ‘이상한 일인데’라고 생각했다. 곧 지영이가 물었다. “무슨 생각해?”"
        self.assertTrue(pq.analyze_outer_quote_regions(bare, auto_quote_roles=True)["uncertain_single_quoted_speech"])
        # A jamo laugh glued after the closer (`’ㅋㅋ`) closes like a syllable.
        laugh = "민수는 ‘진짜?’ㅋㅋ 하고 웃었다. 곧 지영이가 물었다. “뭐?”"
        self.assertFalse(pq.analyze_outer_quote_regions(laugh, auto_quote_roles=True)["uncertain_single_quoted_speech"])
        # A Latin letter after the stop is still a possessive inside the speech.
        self.assertEqual([(0, 1, 24, 24)], pq.get_single_quoted_speech_spans("‘It was the U.S.’s idea,’ she said."))

    def test_straight_single_pause_beside_a_cut_is_speech(self):
        # #3320: a complete straight-single pause in a chunk that also holds a cut half.
        chunks = ["Tom looked over. “…", "?” Then '…?' he said."]
        first = [*narrated("Tom looked over."), {"type": "SPOKEN", "text": "…"}]
        spoken = [{"type": "SPOKEN", "text": "?"}, *narrated("Then"), {"type": "SPOKEN", "text": "…?"},
                  *narrated("he said.")]
        for system in (False, True):
            with self.subTest(system=system):
                # Saved rows keep main's ordinary word comparison on the exact path.
                self.assert_split_recovery(chunks, [first, spoken], 1, True, system, exact=False, counted=True)
                narrated_pause = [spoken[0], *narrated("Then '…?' he said.")]
                self.assert_split_recovery(chunks, [first, narrated_pause], 1, False, system)

    def test_spaced_dash_pause_beside_another_pause_keeps_its_space(self):
        # #3320: `‘— …’` after `‘…—’` matches like `‘—…’` does on main, with its own inner space.
        for second in ("— …", "—…", "―…", "― …"):
            quoted = f"‘…—’‘{second}’“Bench three.”"
            for system in (False, True):
                with self.subTest(second=second, system=system, kept="verbatim"):
                    # The kept source spelling is refused live and saved, as main does for `—…`.
                    self.assert_split_recovery(["“Check the dial.”", quoted, "“Bench three.”"],
                                               [[{"type": "SPOKEN", "text": "Check the dial."}],
                                                [{"type": "SPOKEN", "text": quoted}],
                                                [{"type": "SPOKEN", "text": "Bench three."}]],
                                               1, False, system, exact=True, counted=True)
            chunks = ["“Check the dial.”", f"‘…—’‘{second}’ Bench three.", "“Bench three.”"]
            first, last = [{"type": "SPOKEN", "text": "Check the dial."}], [{"type": "SPOKEN", "text": "Bench three."}]
            joined = [{"type": "SPOKEN", "text": f"…—{second}"}, *narrated("Bench three.")]
            apart = [{"type": "SPOKEN", "text": "…—"}, {"type": "SPOKEN", "text": second}, *narrated("Bench three.")]
            for system in (False, True):
                with self.subTest(second=second, system=system):
                    # A joined pause row keeps main's word comparison on the exact path.
                    self.assert_split_recovery(chunks, [first, joined, last], 1, True, system, exact=False, counted=True)
                    self.assert_split_recovery(chunks, [first, apart, last], 1, True, system)
                    self.assert_split_recovery(chunks, [first, [*apart[:1], *narrated(f"‘{second}’"), apart[2]], last],
                                               1, False, system)

    def test_bare_new_ellipsis_beside_another_chunk_matches_the_old_bare_rule(self):
        # #3320: `⋯⋯` and `‥` follow main's lone-ellipsis rule (`……`) beside another chunk.
        # Two `・` or `。` follow it too (owner 2026-12-17).
        for quote in ("“……”", "“⋯⋯”", "「‥」", "“‥”", "“ ・・・ ”", "「 。。。 」", "「・・」", "“ ・・ ”", "「 。。 」"):
            chunks = [f"Tom looked over. {quote} he said.", "The watch continued."]
            spoken = [*narrated("Tom looked over."), {"type": "SPOKEN", "text": quote[1:-1].strip()},
                      *narrated("he said.")]
            for system in (False, True):
                with self.subTest(quote=quote, system=system):
                    self.assert_split_recovery(chunks, [spoken, narrated("The watch continued.")], 0, True, system)
                    self.assert_split_recovery(chunks, [narrated(chunks[0]), narrated("The watch continued.")],
                                               0, False, system, exact=True, counted=True)

    def test_listed_pause_cut_after_a_narrated_lead_needs_both_halves_spoken(self):
        # #3320: a cut inside `— ...` or `…....` leaves a half (`— .`, `….`) that folds only as a whole.
        for lead, left, right, trail in (("Wait...", "“— .", "..”", "Then... he went."),
                                         ("Wait...", "“– .", "..”", "Then... he went."),
                                         ("Wait...", "“- .", "..”", "Then... he went."),
                                         ("Wait...", "“….", "..?”", "Then... he went."),
                                         ("Wait.", "“— .", "..”", "Then he went."),
                                         ("Wait...", "‘— .", "..’", "Then... he went.")):
            chunks = [f"{lead} {left}", f"{right} {trail}"]
            head = [*narrated(lead), {"type": "SPOKEN", "text": left[1:]}]
            tail = [{"type": "SPOKEN", "text": right[:-1]}, *narrated(trail)]
            for system in (False, True):
                with self.subTest(left=left, right=right, system=system):
                    for target in (0, 1):
                        self.assert_split_recovery(chunks, [head, tail], target, True, system)
                    self.assert_split_recovery(chunks, [narrated(chunks[0]), tail], 0, False, system)
                    self.assert_split_recovery(chunks, [head, narrated(chunks[1])], 1, False, system)

    def test_closed_speech_that_starts_like_an_elision_still_pairs(self):
        # #3322: `‘Scuse me,’` and `‘Tis late,’` close their own speech; the later pause stays a pause.
        for words in ("Scuse me,", "Tis late,", "Fraid so,"):
            for pause in ("‘…?’", "‘—…’"):
                chunks = [f"‘{words}’ she said. She turned. {pause} He left.", "The watch continued."]
                after = [narrated("The watch continued.")]
                spoken = [{"type": "SPOKEN", "text": words}, *narrated("she said. She turned."),
                          {"type": "SPOKEN", "text": pause[1:-1]}, *narrated("He left.")]
                for system in (False, True):
                    with self.subTest(words=words, pause=pause, system=system):
                        self.assert_split_recovery(chunks, [spoken, *after], 0, True, system)
                        self.assert_split_recovery(chunks, [[*spoken[:2], *narrated(f"{pause} He left.")], *after],
                                                   0, False, system)
                        self.assert_split_recovery(chunks, [[*narrated(f"‘{words}’"), *spoken[1:]], *after],
                                                   0, False, system)

    def test_elision_check_skips_known_quotes_and_earlier_paragraphs(self):
        # #3322: only an unpaired `‘` in the pause's own paragraph counts. `‘…?’s`, closed by an
        # apostrophe, stays narration unless such an elision made the scan miss it.
        after = [narrated("The watch continued.")]
        for lead, rows, rest in (("‘Tis late,’ she said. ", [{"type": "SPOKEN", "text": "Tis late,"}, *narrated("she said.")],
                                  "She turned. ‘…?’s were long."),
                                 ("‘Tis late.\n\n", narrated("‘Tis late."), "She turned. ‘…?’s were long."),
                                 ("‘Scuse me.\n\n", narrated("‘Scuse me."), "She turned. ‘—…’s were long.")):
            chunks = [lead + rest, "The watch continued."]
            for system in (False, True):
                with self.subTest(chunk=chunks[0], system=system):
                    self.assert_split_recovery(chunks, [[*rows, *narrated(rest)], *after], 0, True, system)

    def assert_pause_after_elision(self, chunk, pause, system, speech=""):
        # The pause spoken passes; the pause narrated, as a row or in the whole line, is refused.
        # Since #3784 the same holds for `speech`, a complete speech before the pause that main let a reply narrate.
        chunks = [chunk, "The watch continued."]
        after = [narrated("The watch continued.")]
        lead, tail = (part.strip() for part in chunk.rsplit(pause, 1))
        paused = [{"type": "SPOKEN", "text": pause[1:-1]}, *narrated(*tail.split("\n\n"))]
        if speech:
            before, behind = (part.strip() for part in lead.split(f"‘{speech}’"))
            self.assert_split_verdict(chunks, [[*narrated(before), spoken(speech), *narrated(behind), *paused], *after], 0,
                                      "A", system)
        self.assert_split_verdict(chunks, [[*narrated(lead), *paused], *after], 0, "N" if speech else "A", system)
        for rows in ([*narrated(lead), *narrated(pause), *paused[1:]], narrated(chunk)):
            self.assert_split_recovery(chunks, [rows, *after], 0, False, system)

    def test_apostrophe_the_scanner_keeps_inside_a_word_does_not_close_an_elision(self):
        # #3322: `80’s`, `1990’s` and `80's` close no quote for the scanner, so they do not close the
        # elided word either (Rule 15). After a stop `’s` is also a glued closer of the curly kind
        # (`U.S.’s`), and main decides (`test_elision_decision_names_each_ambiguous_pairing`).
        for lead in ("Give ‘em room. Back in the 80’s.", "Give ‘em room. In 1990’s summer.",
                     "Give ‘em room. Back in the 80's."):
            for pause in ("‘…?’", "‘— …’"):
                for system in (False, True):
                    with self.subTest(lead=lead, pause=pause, system=system):
                        self.assert_pause_after_elision(f"{lead} She turned. {pause} He left.\n\nRain fell.",
                                                        pause, system)

    def test_straight_closed_speech_that_starts_like_an_elision_still_pairs(self):
        # #3322: `'Scuse me,'` closes its own speech, so the scanner's pairs stand and
        # the narrated pause is refused as on main.
        for words in ("Scuse me,", "Ello there,"):
            for pause in ("'…?'", "'—…'"):
                chunks = [f"'{words}' she said. She turned. {pause} He left.", "The watch continued."]
                after = [narrated("The watch continued.")]
                spoken = [{"type": "SPOKEN", "text": words}, *narrated("she said. She turned."),
                          {"type": "SPOKEN", "text": pause[1:-1]}, *narrated("He left.")]
                for system in (False, True):
                    with self.subTest(words=words, pause=pause, system=system):
                        self.assert_split_recovery(chunks, [spoken, *after], 0, True, system)
                        self.assert_split_recovery(chunks, [[*spoken[:2], *narrated(f"{pause} He left.")], *after],
                                                   0, False, system)

    def test_elision_reaches_the_pause_past_an_ellipsis_or_nested_quotes(self):
        # #3322: a quote nested two levels deep closes only itself, and an ellipsis after the elided
        # word changes nothing.
        for lead, speech in (("Give ‘em a rest…", ""),
                             ("Give ‘em room. She said, ‘He told me ‘no’ twice.’ Then", "He told me ‘no’ twice."),
                             ("Rock ‘n’ roll. ‘Say ‘yes’ now,’ he said. Then", "Say ‘yes’ now,")):
            for pause in ("‘…?’", "‘— …’"):
                for system in (False, True):
                    with self.subTest(lead=lead, pause=pause, system=system):
                        self.assert_pause_after_elision(f"{lead} She turned. {pause} He left.\n\nRain fell.",
                                                        pause, system, speech)

    def test_one_mark_quote_beside_a_pause_in_a_one_chunk_book_resumes(self):
        # #3320: one `・` or `。` is not a pause, so a narrated one-mark quote resumes as on main,
        # even in a one-chunk book where a bare body has no neighbour to exclude it.
        for chunk, rows in (("「…」と言った。「・」と答えた。",
                             [{"type": "SPOKEN", "text": "…"}, *narrated("と言った。", "「・」", "と答えた。")]),
                            ("「・・」と言った。「。」と答えた。",
                             [{"type": "SPOKEN", "text": "・・"}, *narrated("と言った。", "「。」", "と答えた。")]),
                            ("“…” he said. “・” she said.",
                             [{"type": "SPOKEN", "text": "…"}, *narrated("he said.", "“・”", "she said.")])):
            for system in (False, True):
                with self.subTest(chunk=chunk, system=system):
                    self.assert_split_recovery([chunk], [rows], 0, False, system, exact=True, counted=True)

    def test_speech_that_closes_after_its_pause_keeps_the_main_reading(self):
        # #3322: the scanner pairs the whole chunk with the pause masked. A closer after the pause
        # (`and left.'`) pairs the opener, so it is no elided word: the pause alone is never the speech,
        # straight, curly and mixed. Main took it live between straight marks.
        main = {"'": {"outer": "A", "pause": "M", "line": "A"}, "‘": {"outer": "A", "pause": "R", "line": "A"}}
        after = [narrated("The watch continued.")]
        for o, c, po, pc in (("'", "'", "'", "'"), ("‘", "’", "‘", "’"), ("'", "'", "‘", "’"), ("‘", "’", "'", "'")):
            verdicts = main["'" if po + o == "''" else "‘"]
            for words, tail in (("Listen. Then she asked", "and left."), ("Listen. It's late. She asked", "and left."),
                                ("Wait. Later she wrote", "on the wall.")):
                for body in ("…?", "— …"):
                    pause = po + body + pc
                    chunk = f"{o}{words} {pause} {tail}{c} He nodded."
                    replies = {"outer": [{"type": "SPOKEN", "text": f"{words} {pause} {tail}"}, *narrated("He nodded.")],
                               "pause": [*narrated(f"{o}{words}"), {"type": "SPOKEN", "text": body},
                                         *narrated(f"{tail}{c} He nodded.")],
                               "line": narrated(chunk)}
                    for kind, rows in replies.items():
                        for system in (False, True):
                            with self.subTest(chunk=chunk, kind=kind, system=system):
                                self.assert_split_verdict([chunk, "The watch continued."], [rows, *after], 0,
                                                          verdicts[kind], system)

    def test_closer_glued_to_the_next_word_closes_its_speech_in_every_position(self):
        # #3322: a closing mark typed against the next word after any punctuation (`'Hi.'She`,
        # `left,'she`) gives no pause of an elided word, before or after the pause.
        # Main took every reply below, except the first two between straight marks. Now the mark closes the speech
        # (#3784), so only the reply that speaks it passes.
        after = [narrated("The watch continued.")]
        verdicts = {("before", "‘"): {"correct": "A", "hi": "M", "pause": "N"},
                    ("before", "'"): {"correct": "A", "hi": "R", "pause": "N"},
                    ("after", "‘"): {"outer": "A", "pause-only": "M", "pause": "N"},
                    ("after", "'"): {"outer": "A", "pause-only": "M", "pause": "N"},
                    ("middle", "‘"): {"correct": "A", "spoken": "M", "pause": "N"},
                    ("middle", "'"): {"correct": "A", "spoken": "M", "pause": "N"}}
        for index, ((o, c), mark, later) in enumerate(itertools.product(
                (("‘", "’"), ("'", "'")), (",", ".", "!", "?", "…", "—", ";"), ("", "\n\nRain fell."))):
            pause, rest = f"{o}…?{c}", narrated(*later.split("\n\n")[1:])
            texts = {
                "before": (f"{o}Hi{mark}{c}she said. She turned. {pause} He left.{later}", {
                    "correct": [{"type": "SPOKEN", "text": f"Hi{mark}"}, *narrated("she said. She turned."),
                                {"type": "SPOKEN", "text": "…?"}, *narrated("He left."), *rest],
                    "hi": [*narrated(f"{o}Hi{mark}{c}she said. She turned."), {"type": "SPOKEN", "text": "…?"},
                           *narrated("He left."), *rest],
                    "pause": [*narrated(f"{o}Hi{mark}{c}she said. She turned.", pause, "He left."), *rest]}),
                "after": (f"{o}Listen. She asked {pause} and left{mark}{c}she said.{later}", {
                    "outer": [{"type": "SPOKEN", "text": f"Listen. She asked {pause} and left{mark}"},
                              *narrated("she said."), *rest],
                    "pause-only": [*narrated(f"{o}Listen. She asked"), {"type": "SPOKEN", "text": "…?"},
                                   *narrated(f"and left{mark}{c}she said."), *rest],
                    "pause": [*narrated(f"{o}Listen. She asked", pause, f"and left{mark}{c}she said."), *rest]}),
                "middle": (f"{o}Ello. {o}Hi{mark}{c}she said. She turned. {pause} He left.{later}", {
                    "correct": [*narrated(f"{o}Ello."), {"type": "SPOKEN", "text": f"Hi{mark}"},
                                *narrated("she said. She turned."), {"type": "SPOKEN", "text": "…?"},
                                *narrated("He left."), *rest],
                    "spoken": [*narrated(f"{o}Ello. {o}Hi{mark}{c}she said. She turned."),
                               {"type": "SPOKEN", "text": "…?"}, *narrated("He left."), *rest],
                    "pause": [*narrated(f"{o}Ello. {o}Hi{mark}{c}she said. She turned.", pause, "He left."),
                              *rest]})}
            for position, (chunk, replies) in texts.items():
                start = chunk.rfind(pause)
                with self.subTest(chunk=chunk):
                    self.assertNotIn((start, start + 3), pq._get_pause_elisions(chunk))
                for kind, rows in replies.items():
                    with self.subTest(chunk=chunk, kind=kind):
                        self.assert_split_verdict([chunk, "The watch continued."], [rows, *after], 0,
                                                  verdicts[position, o][kind], index % 2 == 1)

    def test_ambiguous_elision_pairings_add_no_pause(self):
        # #3322: beside an elided word, when more than one pairing fits, the decision does not choose:
        # no pause is added, with or without a later paragraph.
        cases = (
            # A quote opened after the mark closes after the pause (`‘no … left.’`), or before it with a closer glued to
            # the next word. The speech is sure, so a reply that narrates it is wrong (#3784). Main took both replies.
            ("Give ‘em room. She said ‘no thanks. ‘…?’ and left.’ He nodded.", "MN"),
            ("He sat. Give ‘em room. She said ‘no thanks. ‘…?’ and left.’ He nodded.", "MN"),
            ("Give ‘em room. ‘Hi,’she said. She turned. ‘…?’ He left.", "MN"),
            # Another unpaired opener sits beside the elided word. Nothing closes it, so the reply decides.
            ("‘— Give ‘em room. She said ‘no ‘…?’ He left.", "AA"),
            ("‘Hi. Give ‘em room. ‘…?’ He left.", "AA"))
        after = [narrated("The watch continued.")]
        for (text, verdicts), later in itertools.product(cases, ("", "\n\nRain fell.")):
            chunk = text + later
            lead, tail = (part.strip() for part in chunk.rsplit("‘…?’", 1))
            spoken = [*narrated(lead), {"type": "SPOKEN", "text": "…?"}, *narrated(*tail.split("\n\n"))]
            for system in (False, True):
                with self.subTest(chunk=chunk, system=system):
                    for rows, verdict in zip((spoken, [*narrated(lead, "‘…?’"), *spoken[2:]]), verdicts, strict=True):
                        self.assert_split_verdict([chunk, "The watch continued."], [rows, *after], 0, verdict, system)

    def test_speech_that_may_still_close_keeps_the_main_reading(self):
        # #3322 (score4 M1): an opener left open at its paragraph's end is no evidence of an elided
        # word when its speech may still close: the next paragraph reopens (the reopen-each-paragraph
        # style), a later mark of its kind may close it, or the range reaches the chunk's end and the
        # next chunk may close it. Since #3784 such a speech is spoken as a whole, or the reply decides where nothing
        # closes it. Main took or refused the reply with the pause alone by the kind of the marks.
        after = [narrated("The watch continued.")]
        for (o, c), body in itertools.product((("‘", "’"), ("'", "'")), ("…?", "— …")):
            pause = o + body + c
            other = "'" if o == "‘" else "‘"
            for chunk, replies in (
                    (f"{o}Listen. She asked {pause} and left.\n\n{o}Then she came back.", {
                        "outer": ([{"type": "SPOKEN", "text": f"Listen. She asked {pause} and left."},
                                   {"type": "SPOKEN", "text": "Then she came back."}], "A"),
                        "pause-only": ([*narrated(f"{o}Listen. She asked"), {"type": "SPOKEN", "text": body},
                                        *narrated("and left.", f"{o}Then she came back.")], "M")}),
                    (f"{o}Listen. She asked {pause} and left.\n\n{o}Then she came back.{c} He nodded.", {
                        "outer": ([{"type": "SPOKEN", "text": f"Listen. She asked {pause} and left."},
                                   {"type": "SPOKEN", "text": "Then she came back."}, *narrated("He nodded.")], "A"),
                        "pause-only": ([*narrated(f"{o}Listen. She asked"), {"type": "SPOKEN", "text": body},
                                        *narrated("and left.", f"{o}Then she came back.{c} He nodded.")], "R")}),
                    (f"{o}I waited. Then she asked {pause} Nobody answered.\n\n{o}So I went home.{c}", {
                        "pause-only": ([*narrated(f"{o}I waited. Then she asked"), {"type": "SPOKEN", "text": body},
                                        *narrated("Nobody answered.", f"{o}So I went home.{c}")], "R")}),
                    (f"{o}Listen. She asked {pause} and left.\n\nThen she came back.{c} He nodded.", {
                        "pause-only": ([*narrated(f"{o}Listen. She asked"), {"type": "SPOKEN", "text": body},
                                        *narrated("and left.", f"Then she came back.{c} He nodded.")], "A")}),
                    (f"{o}Ello. She turned. {pause} He left.", {
                        "spoken": ([*narrated(f"{o}Ello. She turned."), {"type": "SPOKEN", "text": body},
                                    *narrated("He left.")], "A"),
                        "pause": (narrated(f"{o}Ello. She turned.", pause, "He left."), "A")}),
                    (f"{o}Ello. She turned. {pause} He left.\n\n{other}Hi.{other} he said.", {})):
                start = chunk.rfind(pause)
                with self.subTest(chunk=chunk):
                    self.assertNotIn((start, start + len(pause) - 1), pq._get_pause_elisions(chunk))
                for kind, (rows, verdict) in replies.items():
                    for system in (False, True):
                        with self.subTest(chunk=chunk, kind=kind, system=system):
                            self.assert_split_verdict([chunk, "The watch continued."], [rows, *after], 0, verdict, system)
            # a chunk cut inside the speech: the closer is in the next chunk
            chunks = [f"{o}Listen. She asked {pause} and left", f"again.{c} He nodded."]
            start = chunks[0].rfind(pause)
            self.assertNotIn((start, start + len(pause) - 1), pq._get_pause_elisions(chunks[0]))
            for rows, expected in (([[{"type": "SPOKEN", "text": f"Listen. She asked {pause} and left"}],
                                     [{"type": "SPOKEN", "text": "again."}, *narrated("He nodded.")]], "10111"),
                                   ([[*narrated(f"{o}Listen. She asked"), {"type": "SPOKEN", "text": body},
                                      *narrated("and left")], narrated(f"again.{c} He nodded.")], "00111")):
                for system in (False, True):
                    with self.subTest(chunks=chunks, rows=rows, system=system):
                        self.assertEqual(self.get_recovery_bits(chunks, rows, 0, system), expected)

    def test_shapes_without_local_elision_evidence_add_no_pause(self):
        # #3322 (score5 M1 and L1): nothing is inferred from a closer that is missing, refused (the other
        # single kind, a prime, a footnote digit) or later in the chunk, and a capital, a digit, a whole
        # word, a straight mark or a paragraph start is no elision evidence. The codes are those of `VERDICTS`.
        # Since #3784 the reply decides whether a mark that nothing closes opens a speech, but the pause is spoken.
        # Where the speech is sure, the pause alone is not enough.
        shapes = []
        for o, c, other in (("‘", "’", "'"), ("'", "'", "’")):
            pause = f"{o}…?{c}"
            # The reply of the last one lacks the footnote's 2.
            for close, expected, outer in ((other, "ANN", "A"), ("′", "ANN", "A"), (c + "2", "MAA", "R")):
                shapes.append(([f"{o}Listen. She asked {pause} and left.{close} He nodded.\n\nRain fell.", "Rain fell."],
                               pause, expected, ([{"type": "SPOKEN", "text": f"Listen. She asked {pause} and left."},
                                                  *narrated("He nodded.", "Rain fell.")], outer)))
            shapes.append(([f"{o}I waited. Then she asked {pause} Nobody answered.{other} He sighed.\n\nRain fell.",
                            "Rain fell."], pause, "ANN",
                           ([{"type": "SPOKEN", "text": f"I waited. Then she asked {pause} Nobody answered."},
                             *narrated("He sighed.", "Rain fell.")], "A")))
        for word in ("20 minutes,", "3 tickets.", "Em, come here.", "Round two.", "Till then.", "Bout time."):
            shapes.append(([f"‘{word} Then she asked ‘…?’ and left", "again.’ He nodded."], "‘…?’", "A",
                           ([{"type": "SPOKEN", "text": f"{word} Then she asked ‘…?’ and left"}], "A")))
            shapes.append(([f"‘{word} She asked ‘…?’ and left.\n\n‘Then she came back.’ He nodded.", "Rain fell."],
                           "‘…?’", "AN", None))
        # The mark may open a speech in the first leads. In the others it is the apostrophe of its word.
        for (leads, expected), pause, later in itertools.product((
                (("‘Tis late.", "‘Twas cold.", "‘Scuse the mess.", "‘Ello there.", "‘Fraid so.", "He sat. ‘90s were wild.",
                  "Back then. ‘74 was hot.", "So ‘Tis late, she said", "Rain fell. ‘Scuse me.", "'Scuse me.",
                  "'Ello there.", "He said ‘Twill pass.", "Give\n‘em room."), "AAA"),
                (("He sat down and ‘tis said she wept.", "She said ‘round the back.", "She waited ‘til dark.",
                  "She waited ‘till dark.", "He came ‘bout noon.", "He left ‘cos it rained.", "He left ‘cause it rained.",
                  "He said ‘twere best.", "Back in ‘89 it was hot.", "Get ‘em. Now.", "We had café ‘n’ tea."), "CAA")),
                ("‘…?’", "'…?'"), ("", "\n\nRain fell.")):
            shapes.extend(([f"{lead} She turned. {pause} He left.{later}", "The watch continued."], pause, expected, None)
                          for lead in leads)
        for chunks, pause, expected, outer in shapes:
            text = chunks[0]
            lead, tail = (part.strip() for part in text.rsplit(pause, 1))
            rest = narrated(*tail.split("\n\n")) if tail else []
            replies = [[*narrated(lead), {"type": "SPOKEN", "text": pause[1:-1]}, *rest],
                       [*narrated(lead, pause), *rest], narrated(text)]
            start = text.rfind(pause)
            with self.subTest(chunk=text):
                self.assertNotIn((start, start + len(pause) - 1), pq._get_pause_elisions(text))
            checked = [*zip(replies[:len(expected)], expected, strict=True), *([outer] if outer else [])]
            for (rows, verdict), system in itertools.product(checked, (False, True)):
                with self.subTest(chunk=text, rows=rows, system=system):
                    self.assert_split_verdict(chunks, [rows, *map(narrated, chunks[1:])], 0, verdict, system)

    def get_recovery_bits(self, chunks, batches, target, system):
        # -> "1"/"0" per path for the whole reply: live, exact, counted, legacy and verified recovery.
        # Legacy recovery reads no saved labels, and verified recovery reads them. Both give one answer (#3645).
        from fastapi import HTTPException
        from routers import script

        self.params.model_system = system
        analysis = list(pq.iter_chunk_quote_analyses(chunks))[target]
        verdicts = [worker.validate_segment_for_params(chunks[target], batches[target], self.params, analysis)["passed"]]
        records = [{"text": text} for text in chunks]
        spec = dict(chunk_digests=worker.get_segment_chunk_digests(records), params=vars(self.params),
                    **worker.get_saved_plan_fields(worker.NATIVE_AUTO_QUOTE_PLAN, params=self.params))
        labels = [d[1] for d in worker.get_step1_quote_decisions(chunks, self.params)]
        saved = sum(batches, [])
        options = dict(segment_controls=self.params, quote_resolutions=labels,
                       resolutions=[label or "clean" for label in labels], segment_chunk_counts=list(map(len, batches)))
        verdicts += [pq.is_completed_prefix_matching(saved, chunks, len(chunks), auto_quote_roles=True,
                                                     model_system=system, **controls) for controls in ({}, options)]
        for controls in ({}, options):
            checkpoint = dict(stage="segment", chunks_done=len(chunks), segmented=saved)
            if controls:
                checkpoint.update(resolutions=options["resolutions"], segment_chunk_counts=options["segment_chunk_counts"])
            try:
                script._get_verified_checkpoint_cut(checkpoint, records, spec, legacy=not controls)
            except HTTPException:
                verdicts.append(False)
            else:
                verdicts.append(True)
        return "".join("1" if verdict else "0" for verdict in verdicts)

    def test_cut_pause_keeps_its_retained_delimiters(self):
        # #3320: a pause cut across chunks keeps the delimiter spelled in the source, a run of dots or a
        # dash with its spaces (the longest folded edge), on every recovery path.
        for chunks, batches in (
                (["Oh… “— ..", ".” . He went."],
                 [[{"type": "NARRATOR", "text": "Oh…"}, {"type": "SPOKEN", "text": "— .."}],
                  [{"type": "SPOKEN", "text": ".."}, {"type": "NARRATOR", "text": "He went."}]]),
                (["Oh… “....", ".” . He went."],
                 [[{"type": "NARRATOR", "text": "Oh…"}, {"type": "SPOKEN", "text": "...."}],
                  [{"type": "SPOKEN", "text": ".."}, {"type": "NARRATOR", "text": "He went."}]]),
                (["‘…", "—’‘…！’‘?Wick wick…?’‘…", "!’ The port light faded."],
                 [[{"type": "SPOKEN", "text": "‘…"}], [{"type": "SPOKEN", "text": "—…！?Wick wick…?…"}],
                  [{"type": "SPOKEN", "text": "!’"}, {"type": "NARRATOR", "text": "The port light faded."}]])):
            for target in range(len(chunks) - 1):
                for system in (False, True):
                    with self.subTest(chunks=chunks, target=target, system=system):
                        self.assertEqual(self.get_recovery_bits(chunks, batches, target, system), "10111")

    def test_speech_opened_by_or_around_an_elided_looking_word(self):
        # #3322 (score6 L1, L2): `‘em` or `‘n` that opens real speech (a stammer, a hesitation, Portuguese,
        # Dutch) and an elided word inside speech opened outside the pause's window (carried from the
        # previous chunk, or opened more than 500 characters back). The speech's closer is refused (the
        # other single kind, a prime, a footnote digit), past a cut, reopened in the next paragraph or
        # missing. Each speech kind and pause spelling. The codes (`VERDICTS`) are for the pause spoken, the pause
        # narrated, the whole line narrated and the outer speech spoken.
        # Since #3784 the reply decides a speech that its paragraph leaves open, and a pause between marks is spoken.
        # Known limit: `said ‘em` and `said ‘n` in lower case read as an elided word, so the outer speech is refused when
        # the next paragraph opens one of its own, as on main.
        codes = {"A": "11111", "C": "10111", "N": "01111", "M": "00111", "R": "00000"}
        later = "again.’ He nodded."
        rows = []
        for o, c, other in (("‘", "’", "'"), ("'", "'", "’")):
            curly = o == "‘"
            for body in ("…?", "— …"):
                pause = f"{o}{body}{c}"
                for word in ("n-no, not now.", "n—no.", "em, I forget.", "em… well, maybe.", "em casa, claro.",
                             "n beetje."):
                    lead = f"He said {o}{word} She asked {pause} and left"
                    outer = [*narrated("He said"), spoken(f"{word} She asked {pause} and left.")]
                    for close in (other, "′"):
                        rows.append(([f"{lead}.{close} He nodded.\n\nRain fell.", "Rain fell."], 0,
                                     [*outer, *narrated("He nodded.", "Rain fell.")], "CAAC" if curly else "ARRR"))
                    rows.append(([f"{lead}.{c}2 He nodded.\n\nRain fell.", "Rain fell."], 0, None,
                                 "MNN" if curly else "ARR"))
                    rows.append(([lead, later.replace("’", c)], 0,
                                  [*narrated("He said"), spoken(f"{word} She asked {pause} and left")],
                                  "CCCC" if curly else "CRRR"))
                    rows.append(([f"{lead}.\n\n{o}Then she came back.{c} He nodded.", "Rain fell."], 0,
                                 [*outer, spoken("Then she came back."), *narrated("He nodded.")],
                                 "ANNR" if curly else "ARRR"))
                carried = [f"He said, {o}Wait here", f"and give {o}em a hand. She asked {pause} and left"]
                rows.append(([*carried, later.replace("’", c)], 1, [spoken(carried[1])], "CCCC" if curly else "CRRR"))
                speech = "Wait here, " + "and wait, " * 58
                for close in (other, "′", ""):
                    rows.append(([carried[0], f"{carried[1]}.{close} He nodded.\n\nRain fell."], 1,
                                 [spoken(f"{carried[1]}."), *narrated("He nodded.", "Rain fell.")],
                                 "ARRR" if not curly else "CAAC" if close else "CAAA"))
                    text = f"{o}{speech}so give {o}em a hand. She asked {pause} and left.{close} He nodded.\n\nRain fell."
                    rows.append(([text, "Rain fell."], 0,
                                 [spoken(f"{speech}so give {o}em a hand. She asked {pause} and left."),
                                  *narrated("He nodded.", "Rain fell.")], "ANNA" if curly else "ARRA"))
        neighbours = {"Rain fell.": narrated("Rain fell."), later: [spoken("again."), *narrated("He nodded.")],
                      later.replace("’", "'"): [spoken("again."), *narrated("He nodded.")],
                      "He said, ‘Wait here": [*narrated("He said,"), spoken("Wait here")],
                      "He said, 'Wait here": [*narrated("He said,"), spoken("Wait here")]}
        for chunks, target, outer, expected in rows:
            text = chunks[target]
            pause = next(pause for pause in ("‘…?’", "‘— …’", "'…?'", "'— …'") if pause in text)
            lead, tail = (part.strip() for part in text.rsplit(pause, 1))
            rest = narrated(*tail.split("\n\n")) if tail else []
            replies = [[*narrated(lead), spoken(pause[1:-1]), *rest], [*narrated(lead, pause), *rest],
                       narrated(text), *([outer] if outer else [])]
            for (reply, verdict), system in itertools.product(zip(replies, expected, strict=True), (False, True)):
                batches = [reply if index == target else neighbours[chunk] for index, chunk in enumerate(chunks)]
                with self.subTest(chunks=chunks, rows=reply, system=system):
                    self.assertEqual(self.get_recovery_bits(chunks, batches, target, system), codes[verdict])

    def test_split_pause_after_an_elided_word_is_spoken(self):
        # #3322: a pause cut at the chunk's end has its closer in the next chunk. Main also took the line narrated
        # there; since #3784 the next chunk's mark closes the pause, so it is speech. A resume still takes both.
        for lead in ("Give ‘em room.", "They played rock ‘n’ roll."):
            for half, rest in (("…", "?"), ("...", "!")):
                chunks = [f"{lead} She turned. ‘{half}", f"{rest}’ He left."]
                after = [spoken(rest), *narrated("He left.")]
                for rows, expected in (([*narrated(f"{lead} She turned."), spoken(half)], "11111"),
                                       (narrated(chunks[0]), "01111")):
                    for system in (False, True):
                        with self.subTest(chunks=chunks, rows=rows, system=system):
                            self.assertEqual(self.get_recovery_bits(chunks, [rows, after], 0, system), expected)

    def test_pause_bounds_read_only_the_neighbouring_chunks(self):
        # #3322 (score6 L1, L2): the chunk's first paragraph may continue the previous chunk unless that
        # chunk ends with a paragraph end; the last paragraph may run on into a next chunk that holds a
        # single-quote mark anywhere in its first paragraph or has no paragraph end at all (score8 R1: the
        # speech may close however far in, or past the next chunk: fix10 shape A), and a chunk that
        # ends with a paragraph end may be followed by a reopened paragraph. A lone U+2029 ends no
        # paragraph on either side (score8 L3), as for the scanner.
        text, ended = "Give ‘em a hand.", "Give ‘em a hand.\n\n"
        for before, chunk, after, expected in (
                ("", text, "", (False, False)),
                (" \n ", text, "", (False, False)),
                (None, text, None, (False, False)),
                ("He sat.\n\n", text, "", (False, False)),
                ("He sat.\u2029\u2029", text, "", (False, False)),
                ("He sat.\u2029", text, "", (True, False)),
                ("He sat.\u2029 ", text, "", (True, False)),
                ("He sat.", text, "", (True, False)),
                ("He sat.\n", text, "", (True, False)),
                ("He said, ‘Wait", text, "", (True, False)),
                # fix10 shape A: no mark and no paragraph end in the next chunk, so speech may cross it and
                # close in the chunk after (was the fix9 known limit `(False, False)`)
                ("", text, "Rain fell.", (False, True)),
                ("", text, " \n ", (False, False)),
                ("", text, "Rain fell.\n\nThen she came back.", (False, False)),
                ("", text, "again.’ He nodded.", (False, True)),
                # fix10 fermut: a closer as the next chunk's first character still counts
                ("", text, "’ he said.\n\nRain fell.", (False, True)),
                ("", text, "again.' He nodded.", (False, True)),
                ("", text, "again′ he said.", (False, True)),
                ("", text, "a" * 499 + "’", (False, True)),
                ("", text, "a" * 500 + "’", (False, True)),
                ("", text, "a" * 3000 + "’", (False, True)),
                ("", text, "a" * 900 + "\u2029and that was all.’", (False, True)),
                ("", text, "a" * 10 + ".\n\nThen she came back.’", (False, False)),
                ("", text, "a" * 10 + ".\u2029\u2029Then she came back.’", (False, False)),
                ("", text + "\u2029", "again.’ He nodded.", (False, True)),
                # fix10 shape A: a lone U+2029 ends no paragraph, and the next chunk has none either
                ("", text + "\u2029", "Then she came back.", (False, True)),
                ("", text + "\u2029\u2029", "again.’ He nodded.", (False, False)),
                ("", ended, "‘Then she came back.’", (False, True)),
                ("", ended, "  'Then she came back.'", (False, True)),
                ("", ended, "Then she came back.’", (False, False)),
                ("", ended, "", (False, False))):
            with self.subTest(before=before, chunk=chunk, after=after):
                self.assertEqual(pq._get_pause_bounds(before, chunk, after), expected)
        # the scanner's own span bound reads a lone U+2029 the same way
        speech = "‘Wait here.\u2029and go now.’ He left."
        self.assertEqual(pq._single_quote_span_limit(speech, 0), len(speech))
        self.assertEqual(pq._single_quote_span_limit(speech.replace("\u2029", "\u2029\u2029"), 0), 11)
        self.assertEqual(pq._single_quote_span_limit(speech.replace("\u2029", "\n\n"), 0), 11)

    def test_speech_running_far_into_the_next_chunk_keeps_the_main_reading(self):
        # #3322 score8 R1: `‘em`/`‘n` that opens speech (dialect, a stammer, Portuguese) running past the
        # cut, its curly closer k characters into the next chunk, also past one quote's reach (the 495-
        # character edge on each side). The outer speech, the pause spoken and the whole line narrated keep
        # main's verdict: every path but the exact match. Score8 L3 adds a lone U+2029 inside the chunk
        # between another opener and `give ‘em`. That speech is sure since #3784, so there only the outer speech passes.
        filler = ("we waited by the gate, and then we waited by the road, and the light went down over the hills "
                  "while the dogs barked at nothing at all, ") * 8
        cases = []
        for lead, start in (("he shouted", "em lads are coming up the lane."), ("He stammered", "n no, not now."),
                            ("Ela respondeu", "em casa, claro.")):
            for body, k in itertools.product(("…?", "— …"), (100, 493, 494, 495, 496, 900)):
                head = f"{lead} ‘{start} She asked"
                cases.append(([f"{head} ‘{body}’ and left", f"{filler[:k]}and that was all.’ He nodded."],
                              [*narrated(lead), spoken(f"{start} She asked ‘{body}’ and left")],
                              [*narrated(head), spoken(body), *narrated("and left")]))
            # fix10 shape A: the speech crosses a whole next chunk with no mark and no paragraph end, and
            # closes in the chunk after; main keeps the outer reading, so the lane must too
            for body, k in itertools.product(("…?", "— …"), (300, 2000)):
                head = f"{lead} ‘{start} She asked"
                cases.append(([f"{head} ‘{body}’ and left", (filler * 3)[:k], "and that was all.’ He nodded."],
                              [*narrated(lead), spoken(f"{start} She asked ‘{body}’ and left")],
                              [*narrated(head), spoken(body), *narrated("and left")]))
        for body, k in itertools.product(("…?", "— …"), (100, 900)):
            speech = f"Wait here.\u2029and give ‘em a hand. She asked ‘{body}’ and left"
            cases.append(([f"He said, ‘{speech}", f"{filler[:k]}and that was all.’ He nodded."],
                          [*narrated("He said,"), spoken(speech)],
                          [*narrated("He said,"), spoken("Wait here."), *narrated("and give ‘em a hand. She asked"),
                           spoken(body), *narrated("and left")]))
        for chunks, outer, paused in cases:
            after = [[spoken(chunk)] for chunk in chunks[1:-1]]
            after.append([spoken(chunks[-1].rsplit(".’", 1)[0] + "."), *narrated("He nodded.")])
            for rows, system in itertools.product((outer, paused, narrated(chunks[0])), (False, True)):
                with self.subTest(chunks=chunks, rows=rows, system=system):
                    self.assertEqual(self.get_recovery_bits(chunks, [rows, *after], 0, system),
                                     "00111" if "\u2029" in chunks[0] and rows is not outer else "10111")

    def test_elision_decision_names_each_ambiguous_pairing(self):
        # #3322: one decision per chunk. Only the mark's own word is evidence: `em` or `n` in lower case
        # straight after a word and one space, then one space and a lower-case word, or `‘n’`. Each shape
        # that falls to main is named here.
        later = "\n\nRain fell."
        for chunk, expected in (
                # local evidence: the chunk's end, a new paragraph, a closer in a later paragraph
                ("Give ‘em room. She turned. ‘…?’ He left.", True),
                ("They played rock ‘n’ roll. She turned. ‘…?’ He left.", True),
                ("They played rock ‘n roll, she said ‘…?’ He left.", True),
                ("Give ‘em room. She turned. ‘…?’ He left.\n\nThen she came back.’ He nodded.", True),
                # known limit (To file): an unclosed foreign `‘em` + word with nothing after the pause reads
                # as elided, as `give ‘em a hand` does
                ("Ela respondeu ‘em casa, claro. She asked ‘…?’ and left.", True),
                # the speech the word might open may go on past the pause: a reopened paragraph or any
                # single-quote mark after the pause in its paragraph (score6 L1, L2; h5, h7, h8)
                ("Give ‘em room. She turned. ‘…?’ He left.\n\n‘Then she came back.", False),
                ("Ela respondeu ‘em casa, claro. She asked ‘…?’ and left.\n\n‘Then she came back.’ He nodded.", False),
                ("Give ‘em room. She said 'no. '…?' ‘…?’ He left.' He nodded.", False),
                ("Give ‘em room. She said ‘no. ‘…?’ " + "a" * 470 + " she left.’ He nodded.", False),
                ("Give ‘em room. She turned. ‘…?’ " + "a" * 485 + ".’She left.", False),
                ("Give ‘em room. She turned. ‘…?’ He left′ and ‛so′.", False),
                ("Give ‘em room. She turned. ‘…?’ He left ‘now.", False),
                ("Give ‘em room. She turned. ‘…?’ He left.\u2029And she wept.’ He nodded.", False),
                ("Give ‘em room. She turned. ‘…?’ He left.\u2029And she wept′ he said.", False),
                ("Give ‘em room. She turned. ‘…?’ He left.\n\n  ‘Then she came back.", False),
                # an earlier straight pause is masked, and the loop goes on past it (Cosmic Ray, line 3578)
                ("Give ‘em room 'n stuff '…?' She turned. ‘…?’ He left.", True),
                # a stammer, a hesitation or a mark after the word may open speech (score6 L1)
                ("Hi, give ‘em ‘…?’ then.", False),
                ("He stammered ‘n-no, not now. She asked ‘…?’ and left.", False),
                ("He stammered ‘n—no. She asked ‘…?’ and left.", False),
                ("She said ‘em, I forget. She asked ‘…?’ and left.", False),
                ("She said ‘em… well, maybe. She asked ‘…?’ and left.", False),
                ("Give ‘em. She turned. ‘…?’ He left.", False),
                ("Give ‘em Al. She turned. ‘…?’ He left.", False),
                ("Give ‘em 2 rooms. She turned. ‘…?’ He left.", False),
                ("Give ‘em  room. She turned. ‘…?’ He left.", False),
                ("Give ‘em\troom. She turned. ‘…?’ He left.", False),
                ("Give ‘em élan. She turned. ‘…?’ He left.", False),
                ("They played rock ‘n' roll. She turned. ‘…?’ He left.", False),
                # a closer in a later paragraph does not reach the pause
                # a closed quote, a mid-word mark, a missing space or a glued straight mark is in no way
                ("Give ‘em room. ‘Hi,’ she said. ‘…?’ He left.", True),
                ("Give ‘em room. Back in the 80’s. She turned. ‘…?’ He left.", True),
                ("Give ‘em room,there. She turned. ‘…?’ He left.", True),
                ("Give ‘em all.'Tis late. She turned. ‘…?’ He left.", True),
                # the lead before the mark: a letter and one space only (score6 N1)
                ("Give2 ‘em room. She turned. ‘…?’ He left.", False),
                ("We had café ‘n’ tea. She turned. ‘…?’ He left.", False),
                ("Give_ ‘em room. She turned. ‘…?’ He left.", False),
                ("Give\n‘em room. She turned. ‘…?’ He left.", False),
                ("Give\t‘em room. She turned. ‘…?’ He left.", False),
                # no local evidence: a capital, a digit, a whole word, another lead or a longer word
                ("‘Tis late. She turned. ‘…?’ He left.", False),
                ("He sat down and ‘tis said she wept. ‘…?’ He left.", False),
                ("She said ‘round the back. ‘…?’ He left.", False),
                ("He sat. ‘90s were wild. She turned. ‘…?’ He left.", False),
                ("Give ‘Em room. She turned. ‘…?’ He left.", False),
                ("Go, ‘em all. She turned. ‘…?’ He left.", False),
                ("He said:‘em all. She turned. ‘…?’ He left.", False),
                ("‘em all, she said. ‘…?’ He left.", False),
                ("Give  ‘em room. She turned. ‘…?’ He left.", False),
                ("Give ‘emma room. She turned. ‘…?’ He left.", False),
                # listed and other words that may start speech (score6 L4)
                ("She waited ‘til dark. ‘…?’ He left.", False),
                ("She waited ‘till dark. ‘…?’ He left.", False),
                ("He came ‘bout noon. ‘…?’ He left.", False),
                ("He left ‘cos it rained. ‘…?’ He left.", False),
                ("He left ‘cause it rained. ‘…?’ He left.", False),
                ("He sat down and ‘twas said she wept. ‘…?’ He left.", False),
                ("He said ‘twere best. ‘…?’ He left.", False),
                ("He said ‘twill pass. ‘…?’ He left.", False),
                ("He said ‘Twill pass. ‘…?’ He left.", False),
                ("He said ‘Twere best. ‘…?’ He left.", False),
                ("Back in ‘89 it was hot. ‘…?’ He left.", False),
                # score5 M1 and L1: a refused closer or a listed word that opens speech is no evidence
                ("‘Listen. She asked ‘…?’ and left.' He nodded." + later, False),
                ("‘Em, come here. She asked ‘…?’ and left.\n\n‘Then she came back.’ He nodded.", False),
                # a curly elided word cannot pair with a straight pause's closer
                ("Give ‘em room. She turned. '…?' He left.", False),
                # a paired opener is no elided word (score4 N1: a word-final mark or a possessive after it)
                ("Give ‘em room. She said ‘…?’ and left.’ He nodded.", False),
                ("Give ‘em room. She turned. ‘…?’ He went to the Smiths’.", False),
                ("Give ‘em room. She turned. ‘…?’ He left. The boys’ dog barked.", False),
                # pairings with another reading: main decides
                ("Give ‘em room. She said ‘no thanks. ‘…?’ and left.’ He nodded.", False),
                ("Give ‘em room. ‘Hi ‘…?’ He left." + later, False),
                ("Give ‘em room. ‘Hi,’she said. She turned. ‘…?’ He left.", False),
                ("Give ‘em room. She turned. ‘…?’ and left,’she said.", False),
                ("Give ‘em room. The U.S.’s flag flew. She turned. ‘…?’ He left.", False),
                ("Give ‘em the U.S.'s flag. She turned. ‘…?’ He left.", False),
                ("‘Hi. Give ‘em room. ‘…?’ He left.", False),
                ("‘— Give ‘em room. She said ‘no ‘…?’ He left.", False),
                # the pause's paragraph starts at most 500 characters back: a pause at 500 has a window,
                # one at 501 falls to main (score6 L2)
                ("Give ‘em all " + "a" * 486 + " ‘…?’ He left.", True),
                ("Give ‘em all " + "a" * 487 + " ‘…?’ He left.", False),
                ("Rain fell.\n\nGive ‘em all " + "a" * 486 + " ‘…?’ He left.", True),
                ("Rain fell.\n\nGive ‘em all " + "a" * 487 + " ‘…?’ He left.", False),
                # only the pause's own paragraph counts
                ("Give ‘em.\n\n‘…?’ He left.", False),
                ("Give ‘em a hand.\n\n‘…?’ He left.", False),
                # a pause whose closer the scanner would not close is no pause
                ("Give ‘em room. She said ‘…?’s all.", False)):
            for text in (chunk, chunk + later) if "\n\n" not in chunk else (chunk,):
                start = max(text.rfind("‘…?’"), text.rfind("'…?'"))
                with self.subTest(chunk=text):
                    self.assertEqual((start, start + 3) in pq._get_pause_elisions(text), expected)
                    # speech carried into the pause's paragraph, or a paragraph that may run on into a chunk
                    # that holds a closer
                    for opened, open_end, near in ((True, False, text[:start]), (False, True, text[start:])):
                        if "\n\n" not in near:
                            self.assertNotIn((start, start + 3), pq._get_pause_elisions(text, opened, open_end))
        # Every pause is masked before the pairing, so a spaced pause's own marks do not pair the
        # elided word; a pause at the chunk start and earlier paragraphs are masked and skipped too.
        for text, pause in (("Give ‘em room. She turned. ‘ …? ’ He left.", "‘ …? ’"),
                            ("They played rock ‘n’ roll. She turned. ‘ …? ’ He left.", "‘ …? ’"),
                            ("‘…?’ Give ‘em room. She turned. ‘—…’ He left.", "‘—…’"),
                            ("Rain fell.\n\nWind blew.\n\nGive ‘em room. She turned. ‘…?’ He left.", "‘…?’")):
            start = text.rfind(pause)
            with self.subTest(chunk=text):
                self.assertIn((start, start + len(pause) - 1), pq._get_pause_elisions(text))

    def test_elision_decision_is_exact_for_each_pause_and_flag(self):
        # #3322: the exact decision set, so each step of the window, the mark rule and the pairing loop is
        # pinned (round 8 mutants that left every row above unchanged).
        def at(text, pause):
            start = text.rfind(pause)
            return start, start + len(pause) - 1
        for text, opened, open_end, pauses in (
                # every pause is masked, and a refused earlier pause does not stop the later one
                ("give ‘em all ‘ …? ’ ‘ …? ’", False, False, ["‘ …? ’"]),
                ("give ‘em all ‘ …? ’ ‘…?’", False, False, ["‘…?’"]),
                # a pause the window refuses does not stop a later one in the chunk
                ("give ‘em all ‘…?’ x.\n\ngive ‘em all ‘…?’", True, False, ["‘…?’"]),
                ("give ‘em all " + "a" * 490 + " ‘…?’ x.\n\ngive ‘em all ‘…?’", False, False, ["‘…?’"]),
                # the window is the pause's own paragraph, also when the chunk ends with a blank line
                ("Rain.\n\ngive ‘em all \n\n‘…?’", False, False, []),
                ("Rain.\n\ngive ‘em all ‘…?’\n\n", False, False, ["‘…?’"]),
                # speech carried in reaches only the chunk's first paragraph
                ("Rain.\n\ngive ‘em all ‘…?’", True, False, ["‘…?’"]),
                ("give ‘em all ‘…?’", True, False, []),
                # a closer the scanner refuses makes no pause; an odd-length body still finds its closer
                ("we ‘n they ‘…’s", False, False, []),
                ("Rain.\n\nwe ‘n they ‘…’s", False, False, []),
                ("give ‘em all ‘…’ hat", False, False, ["‘…’"]),
                # the window starts at the last break before the pause, however many came before
                ("a.\n\nb.\n\ngive ‘em all x.\n\nthen ‘…?’", False, False, []),
                # a doubled U+2029 ends the paragraph for the mark search; a lone one does not
                ("give ‘em all ‘…?’ x.\u2029\u2029Then ’ok.", False, False, ["‘…?’"]),
                ("give ‘em all ‘…?’ x.\u2029Then ’ok.", False, False, []),
                # a mark glued straight after the pause's closer counts
                ("give ‘em all ‘…?’’s hat", False, False, []),
                ("give ‘em all ‘…?’ hat", False, False, ["‘…?’"]),
                # a trailing blank line with nothing after it: the next chunk decides
                ("give ‘em all ‘…?’\n\n", False, True, []),
                ("give ‘em all ‘…?’\n\n", False, False, ["‘…?’"]),
                # another unpaired opener beside the word, and a word that pairs with a closer
                ("‘Go,’ he said. give ‘em she ‘em ‘…?’", False, False, []),
                ("Give ‘em room,’ she said. She turned. ‘…?’ He left.", False, False, []),
                # only words before the pause in its paragraph count (fermut 3598)
                ("‘…?’ and left.\n\nGive ‘em a hand.", False, False, []),
                # a glued closer after the pause, in a later paragraph, is no flaw (fermut 3580)
                ("rock ‘n’ roll. ‘…?’ and left.\n\nRain fell.’Then she went.", False, False, ["‘…?’"]),
                ("rock ‘n’ roll. ‘…?’ and left.\n\nRain fell.’Then she went.", False, True, ["‘…?’"]),
                # another opener after the pause, in a later paragraph, is no other reading (fermut 3607)
                ("rock ‘n’ roll. ‘…?’ and left.\n\nHe said ‘Wait.", False, False, ["‘…?’"]),
                ("rock ‘n’ roll. ‘…?’ and left.\n\nHe said ‘Wait.", True, False, []),
                # a lone U+2029 starts no paragraph: speech opened before it, or carried in, may hold the
                # pause (score8 L3); a blank line or a doubled U+2029 does start one
                ("He said, ‘Wait here.\u2029and give ‘em a hand. She asked ‘…?’ and left.", False, False, []),
                ("He said, ‘Wait here.\u2029\u2029and give ‘em a hand. She asked ‘…?’ and left.", False, False,
                 ["‘…?’"]),
                ("He said, ‘Wait here.\n\nand give ‘em a hand. She asked ‘…?’ and left.", False, False, ["‘…?’"]),
                ("Rain.\u2029Give ‘em a hand. ‘…?’", True, False, []),
                ("Rain.\u2029Give ‘em a hand. ‘…?’", False, False, ["‘…?’"]),
                ("Rain.\n\nGive ‘em a hand. ‘…?’", True, False, ["‘…?’"])):
            with self.subTest(text=text, opened=opened, open_end=open_end):
                self.assertEqual(pq._get_pause_elisions(text, opened, open_end),
                                 frozenset(at(text, pause) for pause in pauses))

    def test_elided_word_beside_a_word_final_mark_falls_to_main(self):
        # Score4 N1: in `give ‘em … ‘…?’ … Smiths’.` the scanner pairs the elided word with the word-final
        # mark after the pause, so it is no elided word and main's reading stays: the spoken pause is
        # refused on exact, and the narrated pause passes.
        after = [narrated("The watch continued.")]
        for end, later in itertools.product(("He went to the Smiths’.", "He kept goin’."), ("", "\n\nRain fell.")):
            chunk = f"Give ‘em room. She turned. ‘…?’ {end}{later}"
            rest = narrated(*later.split("\n\n")[1:])
            spoken = [*narrated("Give ‘em room. She turned."), {"type": "SPOKEN", "text": "…?"}, *narrated(end), *rest]
            for rows, verdict in ((spoken, (True, False)),
                                  ([*narrated("Give ‘em room. She turned.", "‘…?’", end), *rest], (True, True))):
                for system in (False, True):
                    with self.subTest(chunk=chunk, rows=rows, system=system):
                        self.assert_split_recovery([chunk, "The watch continued."], [rows, *after], 0, verdict[0],
                                                   system, exact=verdict[1])

    def test_glued_mark_of_the_other_kind_does_not_hide_an_elision(self):
        # #3322: only a glued closer of the elided word's own kind is the typo shape. A missing space
        # after a comma (score4 L3) or a glued straight mark (`.'Tis`) leaves the elision sure.
        for lead in ("Give ‘em room,there.", "Give ‘em all.'Tis late."):
            for pause in ("‘…?’", "‘— …’"):
                for system in (False, True):
                    with self.subTest(lead=lead, pause=pause, system=system):
                        self.assert_pause_after_elision(f"{lead} She turned. {pause} He left.\n\nRain fell.",
                                                        pause, system)

    def test_joined_row_trims_a_cut_half_from_its_own_edge(self):
        # #3320 (score4 N2, score5 L2): complete pauses and a trailing cut half typed in one spoken row
        # (`…? — .`). The half is trimmed from the row's end, which leaves the complete pauses to
        # match; trimming the other edge, or one character more, refuses the reply. Same verdicts as main.
        for chunk, row in (("He said “…?” “— .", "…? — ."), ("He said “…?” “…?” “…?” “— .", "…? …? …? — ."),
                           ("He said “…” “— .", "… — .")):
            chunks = [chunk, "..” Then he went."]
            batches = [[*narrated("He said"), {"type": "SPOKEN", "text": row}],
                       [{"type": "SPOKEN", "text": ".."}, *narrated("Then he went.")]]
            for target, system in itertools.product((0, 1), (False, True)):
                with self.subTest(row=row, target=target, system=system):
                    self.assert_split_recovery(chunks, batches, target, True, system)

    def test_elision_decision_stays_linear_on_many_pauses(self):
        # #3322 (score4 L2): the pairing is computed once per chunk and reused for every pause. One
        # paragraph of 150 elided words and pauses cost 29-34 s per call in round 5; main costs
        # 1.2x (curly) and 3.1x (straight) of the same call without Auto roles. Fail at 10x main.
        def best(text, roles):
            times = []
            for _ in range(3):
                pq._get_pause_elisions.cache_clear()
                started = time.perf_counter()
                pq.analyze_outer_quote_regions(text, auto_quote_roles=roles)
                times.append(time.perf_counter() - started)
            return min(times)
        # Each elided word (`give ‘em`) is paired and its inner quotes read: 7-8x main, and linear
        # (a run of 600 costs four times a run of 150).
        for unit, bound in (("‘Ello. She said ‘…?’ then. ", 12), ("'Ello. She said '…?' then. ", 31),
                            ("Give ‘em one. She said ‘…?’ then. ", 31)):
            for text in (unit * 150, unit * 150 + "\n\nRain fell."):
                with self.subTest(text=text[:30], later=text.endswith("fell.")):
                    self.assertLess(best(text, True), best(text, False) * bound)

    def test_pause_closer_glued_to_a_letter_is_no_pause_after_an_elision(self):
        # #3322: the scanner does not close `‘…?’s` or `'…?'s`, so after an elided word the marks
        # are no pause and the narrated line passes as on main, curly and straight.
        after = [narrated("The watch continued.")]
        for o, c in (("‘", "’"), ("'", "'")):
            for lead in (f"{o}Scuse me.", f"{o}Ello there."):
                chunk = f"{lead} She said {o}…?{c}s all."
                for system in (False, True):
                    with self.subTest(chunk=chunk, system=system):
                        self.assert_split_recovery([chunk, "The watch continued."], [narrated(chunk), *after], 0,
                                                   True, system)

    def test_elision_away_from_the_chunk_start_still_frees_the_pause(self):
        # #3322: an elided word after other text frees a later pause.
        for lead in ("He sat down by the fire and gave ‘em a look.", "Rain fell. Rock ‘n’ roll played."):
            for pause in ("‘…?’", "‘— …’"):
                for system in (False, True):
                    with self.subTest(lead=lead, pause=pause, system=system):
                        self.assert_pause_after_elision(f"{lead} She turned. {pause} He left.\n\nRain fell.",
                                                        pause, system)

    def test_straight_marks_that_open_no_quote_leave_a_straight_pause_listed(self):
        # #3320 and #3322: contractions, `rock'n'roll`, possessives and a straight listed elision open
        # no quote, so a later straight pause is a listed pause: spoken passes, narrated is refused.
        for lead in ("Rock'n'roll played.", "It's late.", "The boys' toys lay.", "'Tis late."):
            for pause in ("'…?'", "‘— …’"):
                for system in (False, True):
                    with self.subTest(lead=lead, pause=pause, system=system):
                        self.assert_pause_after_elision(f"{lead} She turned. {pause} He left.", pause, system)

    def test_straight_pause_glued_after_a_word_keeps_the_main_reading(self):
        # #3322: `Well'…?'` is no pause opener, so the straight search skips it. Beside `'Scuse`, which may open a speech
        # up to that mark, the pause alone is no reading (#3784). Main took it live.
        chunk = "'Scuse me. She turned. Well'…?' He left."
        after = [narrated("The watch continued.")]
        for rows, verdict in (([*narrated("'Scuse me. She turned. Well"), {"type": "SPOKEN", "text": "…?"},
                                *narrated("He left.")], "M"),
                              ([*narrated("'Scuse me. She turned. Well"), *narrated("'…?'"), *narrated("He left.")], "A"),
                              (narrated(chunk), "A")):
            for system in (False, True):
                with self.subTest(rows=rows, system=system):
                    self.assert_split_verdict([chunk, "The watch continued."], [rows, *after], 0, verdict, system)

    def test_cut_half_that_folds_only_as_a_whole_is_matched_from_its_own_edge(self):
        # #3320: a cut leaves `“.` and `...?”` (or `‘…` and `…’`). The fallback takes the trailing
        # half from the end of its row and the leading half from the start, and a dash the source
        # lacks is still refused. Verdicts are (live, exact, counted).
        def rows(*pairs):
            return [{"type": kind, "text": text} for kind, text in pairs]
        for chunks, batches, target, system, verdict in (
                (["Wait... “.", "...?” Then... he went."],
                 [rows(("NARRATOR", "Wait"), ("SPOKEN", "....")), rows(("SPOKEN", "...?"), ("NARRATOR", "Then... he went."))],
                 0, False, (True, False, False)),
                (["No. “.", "...?” ? he went."],
                 [rows(("NARRATOR", "No"), ("SPOKEN", "..")), rows(("SPOKEN", "...?"), ("NARRATOR", "? he went."))],
                 0, False, (True, False, False)),
                (["“Hold the rope.” ‘…", "…’ “Pull it now!”", "The rope held."],
                 [rows(("SPOKEN", "Hold the rope."), ("SPOKEN", "‘…")), rows(("SPOKEN", "—..."), ("SPOKEN", "Pull it now!")),
                  narrated("The rope held.")], 1, True, (False, False, False))):
            with self.subTest(chunks=chunks):
                self.assert_split_recovery(chunks, batches, target, verdict[0], system, exact=verdict[1],
                                           counted=verdict[2])

    def test_japanese_stop_before_a_glued_single_pause_keeps_the_main_reading(self):
        # To file: after `。` a `‘・・’` is not freed by the `’`-before-opener rule, so this chunk keeps
        # main's verdicts (a narrated pause passes on live). Verdicts are (live and counted, exact).
        chunk = "太郎は振り返った。‘・・’と言った。"
        after = [narrated("The watch continued.")]
        for rows, verdict in (([*narrated("太郎は振り返った。"), {"type": "SPOKEN", "text": "・・"},
                                *narrated("と言った。")], (True, False)),
                              ([*narrated("太郎は振り返った。", "‘・・’", "と言った。")], (True, False)),
                              (narrated(chunk), (True, True))):
            for system in (False, True):
                with self.subTest(rows=rows, system=system):
                    self.assert_split_recovery([chunk, "The watch continued."], [rows, *after], 0, verdict[0], system,
                                               exact=verdict[1])

    def test_closed_or_mid_word_single_mark_is_no_elision(self):
        # #3322: a non-Latin start (`‘Ça`), a mid-word mark (`O‘Brien`, `O'Brien`) and a mark with
        # no sentence end before the pause (`3.5`) are not elisions. `,’she` closes the speech since #3784,
        # so main's narrated line is wrong in the first three. The last speech stays open, and may be narrated.
        for pause in ("‘…?’", "‘—…’"):
            for chunk in (f"‘Ça va,’she said. She turned. {pause} He left.",
                          f"‘Ça va,’she said. O‘Brien nodded. She turned. {pause} He left.",
                          f"‘Ça va,’she said. O'Brien nodded. She turned. {pause} He left.",
                          f"‘Let us say 3.5 {pause} and go."):
                chunks = [chunk, "The watch continued."]
                for system in (False, True):
                    with self.subTest(chunk=chunk, system=system):
                        self.assert_split_verdict(chunks, [narrated(chunk), narrated("The watch continued.")], 0,
                                                  "N" if "Ça" in chunk else "A", system)
