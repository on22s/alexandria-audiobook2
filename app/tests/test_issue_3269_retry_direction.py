"""Step 1 retries distinguish added text from missing text (#3269)."""
import json
import unittest

from generate_script import LLMGenParams, process_chunk
from badigadi_llm import _build_retry_feedback_message
from tests.test_two_step import CHUNK, FREEFORM_REPLY, FULL_JSON, _ScriptedClient, run_two_step


def _reply(text):
    return json.dumps([{"speaker": "NARRATOR", "text": text, "instruct": "Quiet."}])


class RetryDirectionTests(unittest.TestCase):
    def assert_removal(self, message):
        self.assertIn("Remove any text that is not in the source chunk", message)
        self.assertIn("only the chunk's own text", message)
        self.assertNotIn("missing", message)
        self.assertNotIn("stopping early", message)

    def test_ratio_uses_the_findings_own_maximum(self):
        finding = {"code": "output_source_ratio", "value": 1.06, "maximum": 1.05}
        quality = {"metrics": {"source_token_recall": 1.0}, "findings": [finding]}
        self.assert_removal(_build_retry_feedback_message(quality))
        finding["maximum"] = finding["value"]
        self.assertNotIn("Remove", _build_retry_feedback_message(quality))

    def test_context_bleed_alone_calls_for_removal(self):
        quality = {"findings": [{"code": "context_bleed"}]}
        self.assert_removal(_build_retry_feedback_message(quality))

    def test_short_reply_keeps_its_wording_unless_context_leaked(self):
        quality = {"metrics": {"source_token_recall": 0.4},
                   "findings": [{"code": "output_source_ratio", "value": 0.4, "maximum": 1.1}]}
        self.assertEqual(
            "Your previous response covered only about 40% of the source text before stopping "
            "early. Convert the ENTIRE source chunk from beginning to end this time - do not "
            "stop partway through and do not summarize any part of it.",
            _build_retry_feedback_message(quality))
        quality["findings"].append({"code": "context_bleed"})
        self.assert_removal(_build_retry_feedback_message(quality))

    def test_log_never_quotes_source_even_with_mixed_findings(self):
        private = "A violet lantern rolled downhill"
        quality = {"metrics": {"source_token_recall": 0.8},
                   "findings": [{"code": "low_source_token_recall"},
                                {"code": "output_source_ratio", "value": 1.3, "maximum": 1.2,
                                 "message": private}],
                   "missing_source_spans": [{"preview": private, "start_token": 7, "token_count": 5}]}
        log = _build_retry_feedback_message(quality, for_log=True)
        self.assertNotIn(private, log)
        self.assert_removal(log)

    def test_only_a_short_final_reply_gets_the_bonus(self):
        short = _reply(" ".join(CHUNK.split()[:-2]))
        long = _reply(CHUNK + " The kettle whistled.")
        params = LLMGenParams("system", "{chunk}", 256, 0.1, 1)
        client = _ScriptedClient(long, short, FULL_JSON)
        self.assertEqual(json.loads(FULL_JSON),
                         process_chunk(client, "m", CHUNK, 1, 1, params, max_retries=1))
        retry_prompt = client.seen[1]["messages"][-1]["content"]
        client = _ScriptedClient(short, long, FULL_JSON)
        self.assertEqual([], process_chunk(client, "m", CHUNK, 1, 1, params, max_retries=1))
        self.assertEqual(2, len(client.seen))
        self.assert_removal(retry_prompt)

    def test_two_step_extra_text_gets_no_bonus(self):
        client = _ScriptedClient(FREEFORM_REPLY, _reply(CHUNK + " The kettle whistled."),
                                 FREEFORM_REPLY, FULL_JSON)
        self.assertEqual([], run_two_step(client))
        self.assertEqual(2, len(client.seen))
