"""The retry guard avoids resending an already rejected deterministic request.

The original reasoning profile dropped temperature zero before dispatch. Its
malformed response then stopped generation before a second sample could run.
"""
import io
import json
import os
import re
import tempfile
import types
import unittest
from contextlib import redirect_stdout

import httpx2
from openai import OpenAI

import badigadi_artifacts
import badigadi_llm
import generate_script
from tests.refactor_patch_helpers import patch_family


class _Response:
    """Minimal stand-in for the OpenAI client's response object."""

    def __init__(self, content):
        message = types.SimpleNamespace(content=content, reasoning_content=None)
        choice = types.SimpleNamespace(message=message, finish_reason="stop")
        self.choices = [choice]
        self.usage = types.SimpleNamespace(
            prompt_tokens=764, completion_tokens=325, total_tokens=1089)


class _CountingClient:
    """Records every prompt it is asked to complete, and always fails."""

    def __init__(self, content="not json at all"):
        self.prompts = []
        self.content = content
        self.chat = types.SimpleNamespace(
            completions=types.SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.prompts.append(kwargs["messages"][-1]["content"])
        return _Response(self.content)


def _params(temperature):
    return generate_script.LLMGenParams(temperature=temperature,
                                        max_tokens=256)


class DeterministicRetryTest(unittest.TestCase):
    """Response logging is redirected to a temp dir rather than disabled.

    Passing log_name=None makes the logging path raise, which would make every
    attempt fail for an unrelated reason and leave these tests passing by
    accident - and silently change meaning if that path were ever fixed.
    """

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._prev = os.environ.get("ALEXANDRIA_RUN_ID")
        os.environ["ALEXANDRIA_RUN_ID"] = "unittest_retry"
        self._orig = (
            generate_script.get_response_log_path,
            badigadi_artifacts.get_response_log_path,
            badigadi_llm.get_response_log_path,
        )
        def fake_path(name):
            return os.path.join(self._tmp.name, name or "test.log")
        generate_script.get_response_log_path = fake_path
        badigadi_artifacts.get_response_log_path = fake_path
        badigadi_llm.get_response_log_path = fake_path
        self.addCleanup(self._restore)

    def _restore(self):
        (
            generate_script.get_response_log_path,
            badigadi_artifacts.get_response_log_path,
            badigadi_llm.get_response_log_path,
        ) = self._orig
        if self._prev is None:
            os.environ.pop("ALEXANDRIA_RUN_ID", None)
        else:
            os.environ["ALEXANDRIA_RUN_ID"] = self._prev
        self._tmp.cleanup()

    def _run(self, temperature, retries=3):
        client = _CountingClient()
        generate_script.call_llm_for_entries(
            client, "test-model", "sys", "user", _params(temperature),
            max_retries=retries, log_name="retry.log", label="ATTRIBUTE")
        return client.prompts

    def test_temperature_zero_stops_repeating_an_identical_prompt(self):
        """The defect: four calls where the last ones could not differ.

        With no validator feedback to change the prompt, every attempt would
        be byte-identical, so exactly one call should be made.
        """
        prompts = self._run(temperature=0.0)
        self.assertEqual(len(prompts), 1,
                         f"sent {len(prompts)} identical prompts at "
                         "temperature 0; only the first can be informative")

    def test_nonzero_temperature_still_retries(self):
        """A repeated prompt above 0 is a fresh sample and must be sent."""
        prompts = self._run(temperature=0.7)
        self.assertGreater(len(prompts), 1,
                           "sampling temperature makes a repeat useful; "
                           "the guard must not fire here")

    def test_distinct_prompts_are_not_blocked_at_temperature_zero(self):
        """Feedback-modified prompts are different questions, so they go out.

        This is the case the fix must not break: the loop's whole value is
        that attempt 2 tells the model what was wrong with attempt 1.
        """
        seen = []

        class _Varying(_CountingClient):
            def _create(self, **kwargs):
                seen.append(kwargs["messages"][-1]["content"])
                return _Response("still not json")

        client = _Varying()
        # Feed a different user prompt each call by mutating through the
        # public entry point twice; distinct prompts must both be sent.
        generate_script.call_llm_for_entries(
            client, "m", "sys", "first", _params(0.0),
            max_retries=0, log_name="retry.log", label="ATTRIBUTE")
        generate_script.call_llm_for_entries(
            client, "m", "sys", "second", _params(0.0),
            max_retries=0, log_name="retry.log", label="ATTRIBUTE")
        self.assertEqual(len(seen), 2)
        self.assertNotEqual(seen[0], seen[1])




class RepeatGuardSalvageTest(unittest.TestCase):
    """#2336: stopping a repeat must not skip the last-attempt salvage.

    The guard prevents a request that cannot differ, not the quality-gated
    recovery of the reply that is already here. A reply clean_json_string
    refuses as ambiguous (two object arrays separated by prose) can still be
    accepted by the same raw-array salvage a final attempt would use.
    """

    setUp = DeterministicRetryTest.setUp
    _restore = DeterministicRetryTest._restore

    SPLIT = (json.dumps([{"speaker": "NARRATOR", "text": "one two three",
                          "instruct": "neutral"}])
             + "\ncommentary\n"
             + json.dumps([{"speaker": "NARRATOR", "text": "four five six",
                            "instruct": "neutral"}]))

    @staticmethod
    def _passed(entries):
        return {"passed": True, "findings": []}

    def _run(self, content, temperature=0.0, retries=3, validate=None):
        client = _CountingClient(content)
        output = io.StringIO()
        with redirect_stdout(output):
            result = generate_script.call_llm_for_entries(
                client, "m", "sys", "user", _params(temperature),
                max_retries=retries, log_name="retry.log", label="ATTRIBUTE",
                validate_entries=validate or self._passed)
        return client.prompts, result, output.getvalue()

    def test_temperature_zero_salvages_before_the_guard_stops(self):
        prompts, result, output = self._run(self.SPLIT)

        self.assertEqual(1, len(prompts))
        self.assertEqual(["one two three", "four five six"],
                         [entry["text"] for entry in result])
        self.assertIn("further retries cannot differ", output)
        self.assertIn("Trying quality-gated raw-array salvage", output)

    def test_salvaged_first_attempt_does_not_claim_to_be_a_retry(self):
        """#2336: the blocked retry must not fake the loop index.

        The salvage accepts on the first request. Faking `attempt` as the retry
        limit made the accept path print "Succeeded on retry 1"; the log must
        report the salvage instead, not a retry that never happened.
        """
        prompts, result, output = self._run(self.SPLIT)

        self.assertEqual(1, len(prompts))
        self.assertEqual(2, len(result))
        self.assertIn("Trying quality-gated raw-array salvage", output)
        self.assertNotIn("Succeeded on retry", output)

    def test_salvage_that_fails_the_quality_gate_still_stops(self):
        def reject(entries):
            return {"passed": False,
                    "findings": [{"code": "missing_source_content"}]}

        prompts, result, output = self._run(self.SPLIT, validate=reject)

        self.assertEqual(1, len(prompts))
        self.assertEqual([], result)
        self.assertIn("further retries cannot differ", output)
        self.assertIn("failed quality validation", output)

    def test_nonzero_temperature_still_retries_before_salvaging(self):
        prompts, result, output = self._run(self.SPLIT, temperature=0.7)

        self.assertEqual(4, len(prompts))
        self.assertEqual(["one two three", "four five six"],
                         [entry["text"] for entry in result])
        self.assertIn("Trying quality-gated raw-array salvage", output)

    def test_bare_object_after_a_note_is_accepted_at_both_temperatures(self):
        """#2336 decision: `[0] {"speaker": ...}` has no array payload at all.

        clean_json_string returns None (the note is skipped and no array
        follows), so the last-attempt repair extracts the bare object. Kept at
        0.0 (one call, guard then salvage) and 0.7 (all four calls, unchanged
        retry budget). The quality gates still decide whether it is accepted.
        """
        content = '[0] {"speaker": "N", "text": "one", "instruct": "neutral"}'

        for temperature, expected_calls in ((0.0, 1), (0.7, 4)):
            with self.subTest(temperature=temperature):
                prompts, result, _output = self._run(content, temperature=temperature)
                self.assertEqual(expected_calls, len(prompts))
                self.assertEqual([{"speaker": "N", "text": "one",
                                   "instruct": "neutral"}], result)


class ChangedRequestAfterTruncationTest(unittest.TestCase):
    """The pre-retry check must test the request the NEXT attempt would send.

    A truncated reply raises the completion budget and clears validator
    feedback, so the retry's (prompt, budget) key has never been sent and must
    go out. This pins a membership test on the loop's own key construction; a
    predicate re-derived from finish_reason, or a check against the current
    attempt's key, would be a second policy that can disagree (Rule 10/Rule 15).
    """

    setUp = DeterministicRetryTest.setUp
    _restore = DeterministicRetryTest._restore

    def test_changed_prompt_and_budget_is_sent_at_temperature_zero(self):
        calls = []

        class _TruncatesThenSucceeds(_CountingClient):
            def _create(self, **kwargs):
                calls.append(kwargs["messages"][-1]["content"])
                if len(calls) == 1:
                    # No array payload at all, so this reaches the
                    # missing-payload branch after the length handling has
                    # cleared feedback and raised the budget.
                    r = _Response('{"n": 0, "speaker": "NARR')
                    r.choices[0].finish_reason = "length"
                    return r
                return _Response('[{"n": 0, "speaker": "NARRATOR"}]')

        out = generate_script.call_llm_for_entries(
            _TruncatesThenSucceeds(), "m", "sys", "user", _params(0.0),
            max_retries=3, log_name="retry.log", label="ATTRIBUTE",
            _resume_state={"retry_feedback": "prior failure",
                           "requested_max": 100})

        self.assertEqual(2, len(calls))
        self.assertIn("Failures: prior failure", calls[0])
        self.assertEqual("user", calls[1])
        self.assertEqual([{"n": 0, "speaker": "NARRATOR"}], out)


class BudgetEscalationIsNotARepeatTest(DeterministicRetryTest):
    """A truncated response raises the completion budget for the retry. That
    retry has a byte-identical prompt but is a different request, and the
    temperature-0 guard must let it through.

    Measured 2026-09-12: Muse at batch 25 hit max_tokens=2000 on 70% of
    windows; the loop announced "Token budget: 2000 -> 3000" and then the
    guard, keyed on the prompt alone, cancelled the retry - so no window was
    ever re-sent with the larger budget and 257 of 385 rows went unanswered.
    """

    def test_truncated_then_larger_budget_is_sent_and_succeeds(self):
        calls = []

        class _TruncatesUntilBigger(_CountingClient):
            def _create(self, **kwargs):
                calls.append(kwargs["max_tokens"])
                if len(calls) == 1:
                    r = _Response('[{"n": 0, "speaker": "NARR')   # cut off
                    r.choices[0].finish_reason = "length"
                    return r
                return _Response('[{"n": 0, "speaker": "NARRATOR"}]')

        client = _TruncatesUntilBigger()
        out = generate_script.call_llm_for_entries(
            client, "m", "sys", "user", _params(0.0),
            max_retries=3, log_name="retry.log", label="ATTRIBUTE")
        self.assertEqual(2, len(calls), f"budgets sent: {calls}")
        self.assertGreater(calls[1], calls[0], "retry must carry the raised budget")
        self.assertEqual([{"n": 0, "speaker": "NARRATOR"}], out)

    def test_same_prompt_same_budget_is_still_blocked(self):
        """The original guard case must survive: an identical request at
        temperature 0 is sent once."""
        prompts = self._run(temperature=0.0)
        self.assertEqual(1, len(prompts))


class AdaptedRequestRepeatGuardTest(unittest.TestCase):
    """#2382: the repeat guard must read the request the provider receives.

    `temperature=0.0` is deterministic only when it reaches the provider. On an
    OpenAI reasoning profile that keeps reasoning on, the request adapter
    (`adapt_request_for_reasoning_model`) removes every sampling control, so
    the model samples at its own default and the blocked retry was a real
    second sample. The manual transport is answered by a person and is not
    deterministic either. Both must keep their retry; a path that really sends
    temperature 0 must still stop it.

    These stubs apply the same adapter production's
    `_ConfiguredCompletions.create` applies, so the assertion is about the wire
    request, not just a count.
    """

    setUp = DeterministicRetryTest.setUp
    _restore = DeterministicRetryTest._restore

    GOOD = json.dumps([{"speaker": "NARRATOR", "text": "one two three",
                        "instruct": "neutral"}])
    SPLIT = RepeatGuardSalvageTest.SPLIT

    @staticmethod
    def _wire_client(replies):
        class _WireClient:
            def __init__(self):
                from llm_provider import adapt_request_for_reasoning_model
                self.adapt = adapt_request_for_reasoning_model
                self.replies = list(replies)
                self.calls = []
                self.chat = types.SimpleNamespace(
                    completions=types.SimpleNamespace(create=self._create))

            def _create(self, **kwargs):
                sent = self.adapt(dict(kwargs))
                self.calls.append(sent)
                reply = self.replies[min(len(self.calls) - 1,
                                         len(self.replies) - 1)]
                return _Response(reply)

        return _WireClient()

    @staticmethod
    def _manual_client(replies):
        from llm_provider import ManualClient

        class _ManualStub(ManualClient):
            def __init__(self):
                self.replies = list(replies)
                self.calls = []
                self.chat = types.SimpleNamespace(
                    completions=types.SimpleNamespace(create=self.create))

            def create(self, **kwargs):
                self.calls.append(kwargs)
                reply = self.replies[min(len(self.calls) - 1,
                                         len(self.replies) - 1)]
                return _Response(reply)

        return _ManualStub()

    @staticmethod
    def _passed(entries):
        return {"passed": True, "findings": []}

    def _run(self, client, model="o3", temperature=0.0, retries=3,
             validate=None, reasoning_effort=None, user_prompt="user",
             provider_extra_body=None, attempt_observer=None):
        params = generate_script.LLMGenParams(
            temperature=temperature, max_tokens=256,
            reasoning_effort=reasoning_effort,
            provider_extra_body=provider_extra_body)
        return generate_script.call_llm_for_entries(
            client, model, "sys", user_prompt, params,
            max_retries=retries, log_name="retry.log", label="ATTRIBUTE",
            validate_entries=validate or self._passed,
            attempt_observer=attempt_observer)

    def test_reasoning_model_sends_the_retry_without_a_temperature(self):
        client = self._wire_client(["no json at all", self.GOOD])

        result = self._run(client)

        self.assertEqual(2, len(client.calls))
        self.assertEqual([None, None],
                         [call.get("temperature") for call in client.calls])
        self.assertEqual([{"speaker": "NARRATOR", "text": "one two three",
                           "instruct": "neutral"}], result)

    def test_non_reasoning_model_still_blocks_an_identical_repeat(self):
        client = self._wire_client(["no json at all", self.GOOD])

        result = self._run(client, model="qwen3-14b")

        self.assertEqual(1, len(client.calls))
        self.assertEqual([0.0], [call.get("temperature") for call in client.calls])
        self.assertEqual([], result)

    def test_guard_uses_the_temperature_serialized_by_the_sdk(self):
        """Both custom override directions must drive the guard and the logs.

        The guard, the request-log headline and the attempt record all have to
        read the temperature the SDK serialized, not params.temperature: a
        custom body can raise 0.0 to 0.7 (the retry must still go out) or lower
        0.7 to 0.0 (an identical retry must stop). Reasoning profiles that
        strip sampling report "omitted" rather than pretending a numeric value
        was sent (#2519).
        """
        from llm_provider import ConfiguredOpenAI

        cases = (
            ("qwen3-14b", 0.0, {}, {"temperature": 0.7}, 0.7, 2),
            ("qwen3-14b", 0.7, {}, {"temperature": 0.0}, 0.0, 1),
            ("qwen3-14b", 0.0, {"temperature": 0.7}, {}, 0.0, 1),
            ("o3", 0.0, {}, {"temperature": 0.0}, None, 2),
        )
        for model, temperature, defaults, extra, wire_temp, count in cases:
            with self.subTest(model=model, temperature=temperature, defaults=defaults, extra=extra):
                bodies = []
                attempts = []
                request_log = os.path.join(self._tmp.name, "retry.requests.log")
                if os.path.exists(request_log):
                    os.remove(request_log)

                def handle(request):
                    bodies.append(json.loads(request.content))
                    content = "malformed" if len(bodies) == 1 else self.GOOD
                    return httpx2.Response(200, json={
                        "id": "test", "object": "chat.completion", "created": 0,
                        "model": model, "choices": [{
                            "index": 0, "message": {"role": "assistant", "content": content},
                            "finish_reason": "stop",
                        }],
                    })

                with OpenAI(
                        base_url="http://provider.test/v1", api_key="test",
                        http_client=httpx2.Client(transport=httpx2.MockTransport(handle))) as sdk:
                    result = self._run(ConfiguredOpenAI(sdk, defaults), model=model,
                                       temperature=temperature, provider_extra_body=extra,
                                       attempt_observer=attempts.append)
                self.assertEqual([wire_temp] * count, [body.get("temperature") for body in bodies])
                self.assertEqual(count == 2, bool(result))
                label = "omitted" if wire_temp is None else str(wire_temp)
                with open(request_log, encoding="utf-8") as log:
                    self.assertEqual([label] * count,
                                     re.findall(r"temperature=([^ |]+)", log.read()))
                self.assertEqual([label if wire_temp is None else wire_temp] * count,
                                 [attempt["effective_temperature"] for attempt in attempts])

    def test_copied_profile_body_is_a_default_for_the_retry_guard(self):
        """A profile Custom body copied into params is a default, not an override.

        Generation, review and three-pass put the same body on the client and
        in ``params.provider_extra_body``. A task temperature of 0.0 must win
        over a profile body of 0.8 on the wire, and the request log, attempt
        record, and deterministic repeat guard must all read that same 0.0.
        """
        from llm_provider import ConfiguredOpenAI

        profile_body = {"temperature": 0.8}
        bodies = []
        attempts = []
        request_log = os.path.join(self._tmp.name, "retry.requests.log")
        if os.path.exists(request_log):
            os.remove(request_log)

        def handle(request):
            bodies.append(json.loads(request.content))
            return httpx2.Response(200, json={
                "id": "test", "object": "chat.completion", "created": 0,
                "model": "qwen3-14b", "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "malformed"},
                    "finish_reason": "stop",
                }],
            })

        with OpenAI(
                base_url="http://provider.test/v1", api_key="test",
                http_client=httpx2.Client(transport=httpx2.MockTransport(handle))) as sdk:
            result = self._run(ConfiguredOpenAI(sdk, profile_body),
                               model="qwen3-14b", temperature=0.0,
                               provider_extra_body=dict(profile_body),
                               attempt_observer=attempts.append)

        self.assertEqual([0.0], [body.get("temperature") for body in bodies])
        self.assertEqual([], result)
        with open(request_log, encoding="utf-8") as log:
            self.assertEqual(["0.0"], re.findall(r"temperature=([^ |]+)", log.read()))
        self.assertEqual([0.0], [attempt["effective_temperature"] for attempt in attempts])

    def test_repeat_guard_uses_the_active_failover_model(self):
        from llm_provider import FailoverClient

        for primary_model, secondary_model, calls in (("qwen3-14b", "o3", 2),
                                                       ("o3", "qwen3-14b", 1)):
            with self.subTest(primary=primary_model, secondary=secondary_model):
                primary = self._wire_client(["malformed"])
                secondary = self._wire_client(["malformed", self.GOOD])
                client = FailoverClient(primary, primary_model, secondary, secondary_model)
                with redirect_stdout(io.StringIO()):
                    client.failover({"category": "rate_limit", "status_code": 429})
                result = self._run(client, model=primary_model)
                self.assertEqual([], primary.calls)
                self.assertEqual([secondary_model] * calls, [call["model"] for call in secondary.calls])
                self.assertEqual(calls == 2, bool(result))

    def test_in_flight_primary_reply_does_not_block_secondary_request(self):
        from llm_provider import ConfiguredOpenAI, FailoverClient

        for primary_model, secondary_model, temperatures in (
            ("o3", "qwen3-14b", [None, 0.0]),
            ("qwen3-14b", "qwen3-32b", [0.0, 0.0]),
            ("qwen3-14b", "o3", [0.0, None]),
        ):
            with self.subTest(primary=primary_model, secondary=secondary_model):
                bodies = []
                attempts = []

                def answer(request, content):
                    body = json.loads(request.content)
                    bodies.append(body)
                    return httpx2.Response(200, json={
                        "id": "test", "object": "chat.completion", "created": 0,
                        "model": body["model"], "choices": [{
                            "index": 0, "message": {"role": "assistant", "content": content},
                            "finish_reason": "stop",
                        }],
                    })

                def primary_response(request):
                    response = answer(request, "malformed")
                    client.failover({"category": "rate_limit", "status_code": 429})
                    return response

                with (
                    OpenAI(base_url="http://primary.test/v1", api_key="test",
                           http_client=httpx2.Client(transport=httpx2.MockTransport(
                               primary_response))) as primary,
                    OpenAI(base_url="http://secondary.test/v1", api_key="test",
                           http_client=httpx2.Client(transport=httpx2.MockTransport(
                               lambda request: answer(request, self.GOOD)))) as secondary,
                ):
                    client = FailoverClient(ConfiguredOpenAI(primary, {}), primary_model,
                                            ConfiguredOpenAI(secondary, {}), secondary_model)
                    result = self._run(client, model=primary_model, temperature=0.7,
                                       provider_extra_body={"temperature": 0.0},
                                       attempt_observer=attempts.append)

                self.assertEqual([primary_model, secondary_model],
                                 [body["model"] for body in bodies])
                self.assertEqual(temperatures, [body.get("temperature") for body in bodies])
                self.assertEqual(
                    ["omitted" if value is None else value for value in temperatures],
                    [attempt["effective_temperature"] for attempt in attempts])
                self.assertEqual(json.loads(self.GOOD), result)

    def test_sampling_prediction_uses_the_planned_failover_profile(self):
        """Direct helper control: after switching clients, pass the primary
        model name and still predict the secondary profile's sampling. The
        helper must replace that stale name, or a reasoning primary would hide
        the secondary's real temperature 0."""
        from llm_provider import FailoverClient, get_completion_sampling_options

        client = FailoverClient(self._wire_client([self.GOOD]), "o3",
                                self._wire_client([self.GOOD]), "qwen3-14b")
        with redirect_stdout(io.StringIO()):
            client.failover({"category": "rate_limit", "status_code": 429})
        request = {"model": "o3", "temperature": 0.0}
        primary = get_completion_sampling_options(client, request, run_profile_index=0)
        secondary = get_completion_sampling_options(client, request)
        self.assertEqual("o3", primary["model"])
        self.assertNotIn("temperature", primary)
        self.assertEqual("qwen3-14b", secondary["model"])
        self.assertEqual(0.0, secondary["temperature"])

    def test_api_error_recovery_record_reports_the_effective_temperature(self):
        """A provider error records the temperature of the request it received.

        It must name the temperature the provider received, not the generation
        parameter that a custom body overrides, and it must say "omitted" when
        reasoning strips sampling (#2519). The custom body itself stays
        captured for replay.
        """
        from llm_provider import ConfiguredOpenAI

        for model, temperature, extra, wire_temp in (
            ("qwen3-14b", 0.0, {"temperature": 0.7}, 0.7),
            ("qwen3-14b", 0.7, {"temperature": 0.0}, 0.0),
            ("o3", 0.0, {"temperature": 0.0}, None),
        ):
            with self.subTest(model=model, temperature=temperature, extra=extra):
                bodies = []
                attempts = []
                request_log = os.path.join(self._tmp.name, "retry.requests.log")
                if os.path.exists(request_log):
                    os.remove(request_log)

                def handle(request):
                    bodies.append(json.loads(request.content))
                    return httpx2.Response(
                        400, json={"error": {"message": "invalid request"}})

                with OpenAI(
                        base_url="http://provider.test/v1", api_key="test",
                        http_client=httpx2.Client(transport=httpx2.MockTransport(handle))) as sdk:
                    result = self._run(ConfiguredOpenAI(sdk, {}), model=model,
                                       temperature=temperature, retries=0,
                                       provider_extra_body=extra,
                                       attempt_observer=attempts.append)
                self.assertEqual([], result)
                self.assertEqual([wire_temp], [body.get("temperature") for body in bodies])
                label = "omitted" if wire_temp is None else str(wire_temp)
                with open(request_log, encoding="utf-8") as log:
                    self.assertEqual([label], re.findall(r"temperature=([^ |]+)", log.read()))
                self.assertEqual(1, len(attempts))
                self.assertEqual(label if wire_temp is None else wire_temp,
                                 attempts[0]["effective_temperature"])
                self.assertEqual(label if wire_temp is None else wire_temp,
                                 attempts[0]["request"]["temperature"])
                self.assertEqual("configured_before_provider_adaptation",
                                 attempts[0]["request"]["extra_body_scope"])
                self.assertEqual(extra["temperature"],
                                 attempts[0]["request"]["extra_body"]["temperature"])

    def test_context_refusal_reports_an_unprepared_temperature(self):
        client = self._wire_client([self.GOOD])
        params = generate_script.LLMGenParams(
            temperature=0.7, max_tokens=256, context_length=64)
        attempts = []
        result = generate_script.call_llm_for_entries(
            client, "qwen3-14b", "sys", "word " * 500, params,
            max_retries=0, log_name="retry.log", label="ATTRIBUTE",
            validate_entries=self._passed, attempt_observer=attempts.append)
        self.assertEqual([], result)
        self.assertEqual([], client.calls)
        self.assertEqual(1, len(attempts))
        self.assertEqual("context_budget", attempts[0]["error_category"])
        self.assertEqual("unprepared", attempts[0]["effective_temperature"])
        self.assertEqual("unprepared", attempts[0]["request"]["temperature"])

    def test_reasoning_effort_none_keeps_the_guard(self):
        """Explicit effort none is the adapter's documented exception: the
        sampling controls survive, so temperature 0 is deterministic and the
        repeat must still be blocked."""
        client = self._wire_client(["no json at all", self.GOOD])

        result = self._run(client, reasoning_effort="none")

        self.assertEqual(1, len(client.calls))
        self.assertEqual([0.0], [call.get("temperature") for call in client.calls])
        self.assertEqual([], result)

    def test_gpt_5_1_default_effort_none_keeps_the_guard(self):
        """The adapter, not a prefix list here, decides gpt-5.1's default."""
        client = self._wire_client(["no json at all", self.GOOD])

        self._run(client, model="gpt-5.1")

        self.assertEqual(1, len(client.calls))

    def test_profile_level_effort_none_keeps_the_guard(self):
        """Profiles fold reasoning_effort into the client's body defaults, not
        into params. The decision must see that merged effort, exactly as the
        adapter will."""
        from llm_provider import ConfiguredOpenAI
        inner = self._wire_client(["no json at all", self.GOOD])
        client = ConfiguredOpenAI(inner, {"reasoning_effort": "none"})

        result = self._run(client)

        self.assertEqual(1, len(inner.calls))
        self.assertEqual([], result)

    def test_manual_transport_sends_the_retry(self):
        client = self._manual_client(["no json at all", self.GOOD])

        result = self._run(client, model="manual-model")

        self.assertEqual(2, len(client.calls))
        self.assertEqual([0.0, 0.0],
                         [call.get("temperature") for call in client.calls])
        self.assertEqual([{"speaker": "NARRATOR", "text": "one two three",
                           "instruct": "neutral"}], result)

    def test_configured_manual_client_sends_the_retry(self):
        """Production wraps a manual client in ConfiguredOpenAI when the
        profile declares limits; the transport decision must see through it."""
        from llm_provider import ConfiguredOpenAI
        manual = self._manual_client(["no json at all", self.GOOD])
        client = ConfiguredOpenAI(manual, {})

        result = self._run(client, model="manual-model")

        self.assertEqual(2, len(manual.calls))
        self.assertEqual([{"speaker": "NARRATOR", "text": "one two three",
                           "instruct": "neutral"}], result)

    def test_missing_payload_branch_sends_the_retry(self):
        """The pre-retry check in the missing-payload branch uses the same
        decision: the first reply has no JSON array, the second is accepted."""
        client = self._wire_client([self.SPLIT, self.GOOD])
        output = io.StringIO()

        with redirect_stdout(output):
            result = self._run(client)

        self.assertEqual(2, len(client.calls))
        self.assertEqual([{"speaker": "NARRATOR", "text": "one two three",
                           "instruct": "neutral"}], result)
        self.assertNotIn("further retries cannot differ", output.getvalue())

    def test_missing_payload_branch_still_stops_a_deterministic_repeat(self):
        client = self._wire_client([self.SPLIT, self.GOOD])
        output = io.StringIO()

        with redirect_stdout(output):
            result = self._run(client, model="qwen3-14b")

        self.assertEqual(1, len(client.calls))
        self.assertEqual(["one two three", "four five six"],
                         [entry["text"] for entry in result])
        self.assertIn("further retries cannot differ", output.getvalue())

    def test_retry_bounds_hold_for_a_reasoning_profile(self):
        client = self._wire_client(["no json at all"])

        self._run(client, retries=2)

        self.assertEqual(3, len(client.calls))

    def test_one_retry_sends_exactly_two_requests(self):
        """Raising the guard must not widen the loop: with one retry the
        reasoning profile sends exactly two requests."""
        client = self._wire_client(["no json at all"])

        self._run(client, retries=1)

        self.assertEqual(2, len(client.calls))



class RetryHistoryProviderSwitchTest(unittest.TestCase):
    """#2522: retry history stays with the provider that built it.

    A real OpenAI SDK on a mock transport answers for each provider, inside a
    real FailoverClient. The feedback, attempt count and deterministic keys a
    primary built must not reach the secondary, and the repeat guard must read
    the temperature the planned request sends, not the typed one.
    """

    setUp = DeterministicRetryTest.setUp
    _restore = DeterministicRetryTest._restore

    GOOD = json.dumps([{"speaker": "NARRATOR", "text": "one two three",
                        "instruct": "neutral"}])
    # Parses, but the quality gate rejects it, so the retry carries feedback.
    REJECTED = json.dumps([{"speaker": "NARRATOR", "text": "", "instruct": ""}])
    FEEDBACK = "Your previous response was rejected"

    @staticmethod
    def _gate(entries):
        passed = all(entry.get("text") for entry in entries)
        return {"passed": passed, "findings": [] if passed else [{"code": "empty_entry"}]}

    @staticmethod
    def _reply(body, content):
        return httpx2.Response(200, json={
            "id": "test", "object": "chat.completion", "created": 0,
            "model": body["model"], "choices": [{
                "index": 0, "message": {"role": "assistant", "content": content},
                "finish_reason": "stop"}]})

    def _providers(self, primary_handler, secondary_handler):
        primary = OpenAI(base_url="http://primary.test/v1", api_key="test", max_retries=0,
                         http_client=httpx2.Client(transport=httpx2.MockTransport(primary_handler)))
        secondary = OpenAI(base_url="http://secondary.test/v1", api_key="test", max_retries=0,
                           http_client=httpx2.Client(transport=httpx2.MockTransport(secondary_handler)))
        self.addCleanup(primary.close)
        self.addCleanup(secondary.close)
        return primary, secondary

    def _call(self, client, params, attempts, retries=3, resume_state=None):
        with redirect_stdout(io.StringIO()):
            return generate_script.call_llm_for_entries(
                client, "qwen3-14b", "sys", "user", params, max_retries=retries,
                log_name="retry.log", label="ATTRIBUTE", validate_entries=self._gate,
                attempt_observer=attempts.append, _resume_state=resume_state)

    def test_a_switch_during_a_rejected_reply_sends_the_secondary_the_original_request(self):
        from llm_provider import ConfiguredOpenAI, FailoverClient

        bodies = {"primary": [], "secondary": []}

        def primary_handler(request):
            body = json.loads(request.content)
            bodies["primary"].append(body)
            client.failover({"category": "rate_limit", "status_code": 429})
            return self._reply(body, self.REJECTED)

        def secondary_handler(request):
            body = json.loads(request.content)
            bodies["secondary"].append(body)
            return self._reply(body, self.GOOD)

        primary, secondary = self._providers(primary_handler, secondary_handler)
        client = FailoverClient(ConfiguredOpenAI(primary, {}), "qwen3-14b",
                                ConfiguredOpenAI(secondary, {}), "qwen3-32b")
        params = generate_script.LLMGenParams(temperature=0.7, max_tokens=256,
                                              provider_extra_body={"temperature": 0.0})
        attempts = []
        with redirect_stdout(io.StringIO()):
            result = self._call(client, params, attempts)

        self.assertEqual(json.loads(self.GOOD), result)
        self.assertEqual(1, len(bodies["primary"]))
        self.assertEqual(1, len(bodies["secondary"]))
        sent, first = bodies["secondary"][0], bodies["primary"][0]
        # No primary feedback, budget or attempt count reaches the secondary.
        self.assertEqual("user", sent["messages"][-1]["content"])
        self.assertEqual(first["max_tokens"], sent["max_tokens"])
        self.assertEqual(("qwen3-32b", 0.0), (sent["model"], sent["temperature"]))
        self.assertEqual([1, 1], [attempt["attempt"] for attempt in attempts])

    def _paused_run(self, *, switch_while_paused, resume_states=None):
        """Primary: one rejected reply, then a 503 with no API budget left.
        The operator pause resumes; another worker may switch the shared
        client meanwhile. Returns the bodies each provider received."""
        from llm_provider import ConfiguredOpenAI, FailoverClient
        from unittest.mock import patch

        class _PauseFailover(FailoverClient):
            # The run's own switch declines, so the exhausted request pauses.
            allow_switch = False

            def failover(self, details):
                return super().failover(details) if self.allow_switch else False

        bodies = {"primary": [], "secondary": []}

        def primary_handler(request):
            body = json.loads(request.content)
            bodies["primary"].append(body)
            if len(bodies["primary"]) == 2:
                return httpx2.Response(503, json={"error": {"message": "unavailable"}})
            return self._reply(body, self.REJECTED if len(bodies["primary"]) == 1 else self.GOOD)

        def secondary_handler(request):
            body = json.loads(request.content)
            bodies["secondary"].append(body)
            return self._reply(body, self.GOOD)

        primary, secondary = self._providers(primary_handler, secondary_handler)
        client = _PauseFailover(ConfiguredOpenAI(primary, {}), "qwen3-14b",
                                ConfiguredOpenAI(secondary, {}), "qwen3-32b")

        def pause(_details):
            if switch_while_paused:
                client.allow_switch = True
                client.failover({"category": "rate_limit", "status_code": 429})
            return True

        real_call = generate_script.call_llm_for_entries

        def capture(*args, **kwargs):
            if resume_states is not None:
                resume_states.append(kwargs.get("_resume_state"))
            return real_call(*args, **kwargs)

        params = generate_script.LLMGenParams(
            temperature=0.0, max_tokens=256, api_retry_limit=0,
            retry_initial_delay_seconds=0, on_api_exhaustion="pause")
        attempts = []
        with patch_family((badigadi_llm, generate_script), 'pause_for_operator', side_effect=pause), \
                patch_family((badigadi_llm, generate_script), 'call_llm_for_entries', side_effect=capture):
            result = self._call(client, params, attempts)
        self.assertEqual(json.loads(self.GOOD), result)
        return bodies, attempts

    def test_operator_pause_keeps_retry_history_only_on_the_same_provider(self):
        bodies, attempts = self._paused_run(switch_while_paused=False)
        self.assertEqual([], bodies["secondary"])
        resumed = bodies["primary"][2]["messages"][-1]["content"]
        self.assertIn(self.FEEDBACK, resumed)
        self.assertEqual([1, 2, 3], [attempt["attempt"] for attempt in attempts])

        bodies, attempts = self._paused_run(switch_while_paused=True)
        self.assertEqual(2, len(bodies["primary"]))
        self.assertEqual(1, len(bodies["secondary"]))
        # The secondary starts fresh: no feedback, a first attempt, the planned budget.
        self.assertEqual("user", bodies["secondary"][0]["messages"][-1]["content"])
        self.assertEqual(bodies["primary"][0]["max_tokens"], bodies["secondary"][0]["max_tokens"])
        self.assertEqual([1, 2, 1], [attempt["attempt"] for attempt in attempts])

    def test_a_deterministic_key_never_blocks_another_provider(self):
        from llm_provider import ConfiguredOpenAI, FailoverClient

        # The primary's preserved state holds the key of its rejected "user" request.
        states = []
        self._paused_run(switch_while_paused=False, resume_states=states)
        primary_state = states[1]
        self.assertEqual(0, primary_state["run_profile_index"])
        self.assertTrue(primary_state["attempted_prompts"])
        # Seed that state, as if it belonged to the secondary: the key's own
        # provider must still keep it from blocking the secondary's request.
        bodies = []

        def secondary_handler(request):
            body = json.loads(request.content)
            bodies.append(body)
            return self._reply(body, self.GOOD)

        primary, secondary = self._providers(
            lambda request: self.fail("the primary must not be asked"), secondary_handler)
        client = FailoverClient(ConfiguredOpenAI(primary, {}), "qwen3-14b",
                                ConfiguredOpenAI(secondary, {}), "qwen3-14b")
        with redirect_stdout(io.StringIO()):
            client.failover({"category": "rate_limit", "status_code": 429})
        seeded = dict(primary_state, run_profile_index=1, retry_feedback=None,
                      quality_attempt=0, attempt_offset=0)
        params = generate_script.LLMGenParams(temperature=0.0, max_tokens=256)
        result = self._call(client, params, [], resume_state=seeded)
        self.assertEqual(json.loads(self.GOOD), result)
        self.assertEqual(["user"], [body["messages"][-1]["content"] for body in bodies])

    def test_repeat_guard_reads_the_planned_temperature_for_a_rejected_reply(self):
        from llm_provider import ConfiguredOpenAI

        # Every reply parses and is rejected the same way, so attempt 3 would
        # repeat attempt 2 byte for byte. Only a request that sends
        # temperature 0 may stop there.
        for typed, body_temperature, wire, requests in ((0.7, 0.0, 0.0, 2), (0.0, 0.7, 0.7, 4)):
            with self.subTest(typed=typed, body_temperature=body_temperature):
                bodies = []

                def handle(request):
                    body = json.loads(request.content)
                    bodies.append(body)
                    return self._reply(body, self.REJECTED)

                with OpenAI(base_url="http://provider.test/v1", api_key="test", max_retries=0,
                            http_client=httpx2.Client(transport=httpx2.MockTransport(handle))) as sdk:
                    params = generate_script.LLMGenParams(
                        temperature=typed, max_tokens=256,
                        provider_extra_body={"temperature": body_temperature})
                    attempts = []
                    self._call(ConfiguredOpenAI(sdk, {}), params, attempts)
                self.assertEqual([wire] * requests, [body["temperature"] for body in bodies])
                prompts = [body["messages"][-1]["content"] for body in bodies]
                self.assertEqual("user", prompts[0])
                self.assertTrue(all(self.FEEDBACK in prompt for prompt in prompts[1:]))


if __name__ == "__main__":
    unittest.main()
