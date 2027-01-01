"""Property tests for the rows of quoted pauses (#3343, #3357, #3359, #3375) and stray closing marks (#3248).

Synthetic text only.
"""
import unittest

from hypothesis import assume, example, given, strategies as st

import pass_quality as pq
import three_pass_generate as worker
from generate_script import LLMGenParams
from tests import hypothesis_profile  # noqa: F401 - register and load the bounded CI profile


_PAUSES = st.sampled_from(("…", "…?", "…!", "?…", "!…", "…—", "—…", "…?!", "?…!", "!…?", "……", "……?", "……—"))
_WORDED = st.sampled_from(("", "Wait…", "Go on", "Tap tap…?", "Ready!"))
_GAP = st.sampled_from(("", " "))
_LEAD, _TAG = {"type": "NARRATOR", "text": "Tom looked over."}, {"type": "NARRATOR", "text": "he said."}


@st.composite
def _get_pause_replies(draw):
    """-> the worded turn, the pauses, the gap, SYSTEM on or off, whether the order is right, the rows, SYSTEM rows.

    A reply can lose a turn, and the row of one SYSTEM pause can keep its quotation marks.
    """
    worded, gap, system = draw(_WORDED), draw(_GAP), draw(st.booleans())
    dots = draw(st.sampled_from(("…", "...")))
    turns = [turn.replace("…", dots) for turn in draw(st.lists(_PAUSES, min_size=1, max_size=4))]
    order = draw(st.permutations(turns))
    if draw(st.booleans()):
        del order[draw(st.integers(0, len(order) - 1))]
    texts, voiced = [worded] if worded else [], []
    for turn in order:
        # In a joined row (`… !…`) a sign can belong to either turn, so a longer wrong order needs a row for each turn.
        if texts and "”" not in texts[-1] and (order == turns or len(turns) == 2) and draw(st.booleans()):
            texts[-1] += " " + turn
            continue
        texts.append(turn)
        if system and draw(st.booleans()):
            voiced.append(len(texts) - 1)
            if draw(st.booleans()):
                texts[-1] = f"“{turn}”"
    return worded, turns, gap, system, order == turns, texts, voiced


def _get_verdicts(chunks, batches, index, *, system):
    """-> what the live gate, the exact check and the counted check say about chunk `index`."""
    params = LLMGenParams(segmentation="auto", model_system=system, quoted_must_be_spoken=True,
                          unquoted_must_be_narrator=True)
    params.auto_quote_roles = worker.get_auto_quote_policy(worker.AUTO_QUOTE_CUT_PLAN)
    analysis = list(pq.iter_chunk_quote_analyses(chunks))[index]
    report = worker.validate_segment_for_params(chunks[index], batches[index], params, analysis)
    done = index + 1
    labels = [decision[1] for decision in worker.get_step1_quote_decisions(chunks, params)][:done]
    counted = dict(segment_controls=params, quote_resolutions=labels, resolutions=[label or "clean" for label in labels],
                   segment_chunk_counts=[len(batch) for batch in batches[:done]])
    saved = sum(batches[:done], [])
    return (report["passed"], *(pq.is_completed_prefix_matching(
        saved, chunks, done, auto_quote_roles=True, model_system=system, **options) for options in ({}, counted)))


class PauseRowPropertyTests(unittest.TestCase):
    def test_uses_shared_hypothesis_profile(self):
        found = hypothesis_profile.given_test_settings(__import__(__name__, fromlist=["*"]))
        self.assertTrue(found)
        for name, configured in found.items():
            self.assertIs(configured, hypothesis_profile.ACTIVE_SETTINGS, name)

    @given(_get_pause_replies())
    # #3359, #3357, a pair in one row, a sign that moves to or from the words, a turn that is lost beside a SYSTEM row
    # with its marks, and turns of two lengths.
    @example(("Tap tap…", ["…—", "?…"], "", True, False, ["Tap tap…", "?…", "…—"], []))
    @example(("Wait…", ["…?"], "", True, True, ["Wait…", "…?"], [1]))
    @example(("", ["…!", "…?"], "", True, True, ["…! …?"], [0]))
    @example(("", ["…", "…", "…", "…?"], "", True, True, ["… … …", "…?"], [1]))
    @example(("", ["…", "…?"], " ", False, False, ["…? …"], []))
    @example(("", ["…", "?…"], " ", False, True, ["… ?…"], []))
    @example(("Go on", ["…", "?…"], "", False, False, ["Go on ?…", "…"], []))
    @example(("Tap tap…?", ["…!", "…", "…?!"], "", False, False, ["Tap tap…?", "…?!", "…", "…!"], []))
    @example(("", ["…?", "…!"], " ", True, False, ["“…?”"], [0]))
    @example(("Go on", ["…?", "…!"], " ", True, True, ["Go on", "“…?”", "…!"], [1]))
    @example(("Wait…", ["…?", "……?"], " ", False, False, ["Wait…", "……?", "…?"], []))
    def test_each_pause_keeps_its_place(self, reply):
        # The source order passes on every path, and any other order fails on every path.
        worded, turns, gap, system, accepted, texts, voiced = reply
        rows = [{"type": "SYSTEM" if index in voiced else "SPOKEN", "text": text} for index, text in enumerate(texts)]
        quotes = gap.join(f"“{text}”" for text in ([worded] if worded else []) + turns)
        chunk = f"Tom looked over. {quotes} he said."
        self.assertEqual((accepted,) * 3, _get_verdicts([chunk], [[_LEAD, *rows, _TAG]], 0, system=system))
        # Before a worded turn, the marks of a SYSTEM row can hide the next pause.
        chunk = f"Tom looked over. {quotes} “Go on.”"
        found = _get_verdicts([chunk], [[_LEAD, *rows, {"type": "SPOKEN", "text": "Go on."}]], 0, system=system)
        if not accepted or not any("”" in text for text in texts):
            self.assertEqual((accepted,) * 3, found)

    @given(turns=st.lists(st.tuples(st.one_of(_PAUSES, _WORDED.filter(bool), st.just("Right")),
                                    st.sampled_from(("", " ", "—", "?", " — ", " … ", ".", " She left. "))),
                          min_size=1, max_size=4), system=st.booleans())
    @example(turns=[("Right", "—"), ("…!", "")], system=True)
    def test_a_reply_with_the_rows_of_the_source_passes(self, turns, system):
        # Marks between the quotations are narration. No check may count them as the stop of a turn.
        rows, chunk = [_LEAD], "Tom looked over. "
        for text, between in turns:
            chunk += f"“{text}”{between}"
            rows.append({"type": "SPOKEN", "text": text})
            if between.strip():
                rows.append({"type": "NARRATOR", "text": between.strip()})
        self.assertEqual((True,) * 3, _get_verdicts([chunk], [rows], 0, system=system))

    @given(word=st.sampled_from(("bolt", "Wait here", "鍵", "clé")), stop=st.sampled_from((".", "!", "?!", "。", ";", ",")),
           cut=st.sampled_from(("‘…", "‘—…", "‘…?")), keep=st.booleans(), space=_GAP)
    @example(word="Oren’s bolt", stop=".", cut="‘—…", keep=True, space="")
    def test_a_stop_stays_with_its_word_beside_a_cut_pause(self, word, stop, cut, keep, space):
        chunks = ["“Mind the shutter.”", f"“{word}{stop}” {cut}", "!’ The glass held."]
        first = [{"type": "SPOKEN", "text": "Mind the shutter."}]
        pause = cut if keep else cut[1:]
        for texts, accepted in (((word + stop, pause), True), ((word, stop + space + pause), False),
                                ((word, stop, pause), False)):
            rows = [{"type": "SPOKEN", "text": text} for text in texts]
            self.assertEqual((accepted,) * 3, _get_verdicts(chunks, [first, rows], 1, system=True), texts)

    @given(message=st.sampled_from(("[Skill acquired]", "Level up!", "Quest: 3")), mark=st.sampled_from("»”’」"),
           pair=st.sampled_from(("«»", "“”", "‘’", "「」")), closed=st.booleans())
    @example(message="[Skill acquired]", mark="»", pair="«»", closed=True)
    def test_a_system_row_can_keep_a_stray_closer_but_not_an_opener(self, message, mark, pair, closed):
        speech = f"{pair[0]}Run!{pair[1] if closed else ''}"
        assume(closed or mark != pair[1])
        chunk = f"Tom looked over. {message} {mark} {speech} he said."
        for text, accepted in ((f"{message} {mark}", True), (f"{message} {mark} {mark}", False),
                               (f"{message} {mark} {pair[0]}", False)):
            rows = [_LEAD, {"type": "SYSTEM", "text": text}, {"type": "SPOKEN", "text": "Run!"}, _TAG]
            live, _, counted = _get_verdicts([chunk], [rows], 0, system=True)
            self.assertEqual((accepted, accepted), (live, counted), text)
