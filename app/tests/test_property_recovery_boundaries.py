"""Generated source and recovery properties for #2534 and #2571."""

import json
from itertools import accumulate
from pathlib import Path
import unittest
from unittest.mock import patch

from hypothesis import given, strategies as st

from generate_script import LLMGenParams
from pass_quality import analyze_outer_quote_regions, validate_segment_quality
from routers import script
import three_pass_generate as worker
from tests import hypothesis_profile  # noqa: F401 - activate the shared CI profile
from tests.test_recovery_validation_matrix import _Harness, _config, _factory, _payloads
from three_pass_generate import get_segment_chunk_records
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY


_NAMES = st.sampled_from(("Mira", "Renée", "Zoë", "Álvaro"))
_WORDS = st.sampled_from(("run", "wait", "stop", "listen", "return"))


@st.composite
def nested_quotation(draw):
    opener, closer = draw(st.sampled_from((("‘", "’"), ("'", "'"))))
    words = draw(st.lists(_WORDS, min_size=1, max_size=5, unique=True))
    speech = "He said " + ", ".join(f"«{word}»" for word in words) + " and left,"
    tag = f"{draw(_NAMES)} said."
    return f"{opener}{speech}{closer} {tag}", speech, tag


class RecoveryBoundaryProperties(unittest.TestCase):
    @given(nested_quotation())
    def test_quote_refusal_is_atomic_then_truthful_paste_can_recover(self, case):
        source, speech, tag = case
        correct = [{"type": "SPOKEN", "text": speech}, {"type": "NARRATOR", "text": tag}]
        wrong = [{"type": "NARRATOR", "text": speech}, {"type": "SPOKEN", "text": tag}]
        for analysis in (None, analyze_outer_quote_regions(source)):
            truthful = validate_segment_quality(source, correct, quote_analysis=analysis)
            self.assertTrue(truthful["passed"], truthful["findings"])
            self.assertFalse(validate_segment_quality(source, wrong, quote_analysis=analysis)["passed"])

        harness = _Harness({"case": "nested-quote-property"}, config=_config(force_segment_llm=True),
                           source_text=source)
        try:
            with patch_family(SCRIPT_ROUTER_FAMILY, "get_planned_request_context",
                              return_value={"context": 0, "known": False, "parallel": 1}):
                command, _, _, _ = harness.admit()
            with patch.object(worker, "ensure_ideal_settings", return_value=(None, {}, "offline")):
                harness.worker(command, _factory(_payloads(), fail=("segment",)), policy="fail")
            checkpoint_path = Path(harness.artifact_paths()["checkpoint"])
            failed = json.loads(checkpoint_path.read_bytes())
            self.assertEqual("segment_failed", failed["stage"])
            self.assertEqual(source, failed["failed"]["source"])
            token = script.get_script_recovery_token(failed)
            before = harness.snapshot()
            for artifact in ("receipt", "state", "checkpoint", "manifest"):
                self.assertIsNotNone(before[artifact], artifact)
            self.assertIsNone(before["script"])
            route = "/api/generate_script/inject"
            rejected = harness.api("post", route, {"chunk": failed["failed"]["chunk"], "entries": wrong})
            self.assertEqual(422, rejected.status_code, rejected.text)
            self.assertEqual(before, harness.snapshot())
            self.assertEqual(token, script.get_script_recovery_token(json.loads(checkpoint_path.read_bytes())))

            accepted = harness.api("post", route, {"chunk": failed["failed"]["chunk"], "entries": correct})
            self.assertEqual(200, accepted.status_code, accepted.text)
            saved = json.loads(checkpoint_path.read_bytes())
            self.assertEqual("segment", saved["stage"])
            self.assertEqual(correct, saved["segmented"])
            self.assertNotEqual(token, script.get_script_recovery_token(saved))
        finally:
            harness.close()

    @given(st.sampled_from((("“", "”"), ('"', '"'))), st.sampled_from((" ", "\t", "\u2028")),
           st.lists(st.tuples(_NAMES, _WORDS), min_size=5, max_size=12), st.integers(54, 105))
    def test_segment_chunks_keep_exact_source_and_safe_continuation(self, quotes, separator, lines, budget):
        opener, closer = quotes
        sentences = [f"{opener}Please {word}! The door is open.{closer} {name} said." for name, word in lines]
        source = separator.join(sentences)
        records = get_segment_chunk_records(source, budget, LLMGenParams())
        self.assertGreater(len(records), 1)
        sentence_starts = [0, *accumulate(len(text) + len(separator) for text in sentences[:-1])]
        quoted = [(start, start + text.index(closer, 1) + 1)
                  for start, text in zip(sentence_starts, sentences, strict=True)]
        cursor = 0
        for index, record in enumerate(records):
            chunk = record["text"]
            self.assertLessEqual(len(chunk), budget)
            self.assertNotIn("cut_inside_quote", record)
            self.assertEqual(index > 0, record["continues_paragraph_from_previous"])
            self.assertEqual(index < len(records) - 1, record["continues_paragraph_to_next"])
            while cursor < len(source) and source[cursor].isspace():
                cursor += 1
            self.assertTrue(source.startswith(chunk, cursor))
            cursor += len(chunk)
            self.assertFalse(any(start < cursor < end for start, end in quoted))
        self.assertEqual(len(source), cursor)
