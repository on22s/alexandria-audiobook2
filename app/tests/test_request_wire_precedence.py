"""Serialized request bodies for typed options, profile defaults, and extra_body.

These pin the wire contract the product already documents, through the real
OpenAI SDK and the production wrapper:

* a profile's request-body defaults yield to a typed completion argument, both
  when the profile body is a client-only default and when generation/review/
  three-pass copy the same body into ``params.provider_extra_body``;
* a request's explicit ``extra_body`` is overlaid onto the typed JSON body, so
  it wins on a duplicate key, but a copied profile value that only repeats the
  profile default does not override a typed task value;
* every output budget is capped by the task/profile limits, whichever path the
  alias enters through, and can only lower the typed allowance;
* ``reasoning_effort`` in ``extra_body`` wins over a typed value, an omitted
  effort keeps sampling only for the adapter's documented non-reasoning
  defaults, and reasoning on removes the standard sampling controls;
* a failover profile supplies its own defaults and reasoning shape for the same
  caller arguments.

No provider is contacted: each SDK uses an ``httpx2.MockTransport`` fixture.
"""
import json
import unittest

import httpx2
from openai import OpenAI

from llm_provider import ConfiguredOpenAI, FailoverClient, get_provider_extra_body
from llm_request_budget import get_request_limits
from lmstudio_settings import TokenBudgetError


def _ok(body):
    return httpx2.Response(200, json={
        "id": "fixture", "object": "chat.completion", "created": 0,
        "model": body.get("model", "fixture"), "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "ok"},
            "finish_reason": "stop",
        }],
    })


class WireCaptureTest(unittest.TestCase):
    def capture(self, provider_extra_body=None, limits=None):
        bodies = []

        def handle(request):
            body = json.loads(request.content)
            bodies.append(body)
            return _ok(body)

        sdk = OpenAI(base_url="http://fixture.invalid/v1", api_key="synthetic",
                     max_retries=0,
                     http_client=httpx2.Client(transport=httpx2.MockTransport(handle)))
        self.addCleanup(sdk.close)
        return ConfiguredOpenAI(sdk, provider_extra_body or {}, limits=limits), bodies

    @staticmethod
    def request(**overrides):
        body = {"model": "qwen3-14b",
                "messages": [{"role": "user", "content": "hello"}]}
        body.update(overrides)
        return body


class SamplingWirePrecedenceTest(WireCaptureTest):
    def test_profile_defaults_yield_to_typed_sampling(self):
        client, bodies = self.capture({
            "temperature": 0.25, "top_p": 0.5,
            "presence_penalty": 1.5, "frequency_penalty": 1.5,
            "max_tokens": 999, "top_k": 7, "seed": 42,
        })

        client.chat.completions.create(
            **self.request(temperature=0.1, top_p=0.9,
                           presence_penalty=0.2, max_tokens=128))

        wire = bodies[0]
        self.assertEqual(0.1, wire["temperature"])
        self.assertEqual(0.9, wire["top_p"])
        self.assertEqual(0.2, wire["presence_penalty"])
        # A default for a key the caller did not type still reaches the wire.
        self.assertEqual(1.5, wire["frequency_penalty"])
        self.assertEqual(7, wire["top_k"])
        self.assertEqual(42, wire["seed"])
        self.assertEqual(128, wire["max_tokens"])

    def test_explicit_extra_body_overlays_typed_sampling(self):
        client, bodies = self.capture({
            "temperature": 0.25, "top_p": 0.5, "max_tokens": 999,
        })

        client.chat.completions.create(
            **self.request(temperature=0.1, top_p=0.9, max_tokens=128,
                           extra_body={"temperature": 0.8, "top_p": 0.2,
                                       "max_tokens": 64}))

        wire = bodies[0]
        self.assertEqual(0.8, wire["temperature"])
        self.assertEqual(0.2, wire["top_p"])
        # The body alias lowers the typed allowance; it cannot raise it.
        self.assertEqual(64, wire["max_tokens"])
        self.assertNotIn("max_completion_tokens", wire)

        client.chat.completions.create(
            **self.request(max_tokens=128,
                           extra_body={"max_tokens": 999}))
        self.assertEqual(128, bodies[1]["max_tokens"])


class BudgetWireTest(WireCaptureTest):
    def test_profile_and_context_caps_apply_without_echoing_the_limits(self):
        limits = get_request_limits({
            "context_length": 2048, "max_input_tokens": 1000,
            "max_output_tokens": 256,
        })
        client, bodies = self.capture(limits=limits)

        client.chat.completions.create(**self.request(max_tokens=4096))
        self.assertEqual(256, bodies[0]["max_tokens"])

        client.chat.completions.create(
            **self.request(max_tokens=128, extra_body={"max_tokens": 64}))
        self.assertEqual(64, bodies[1]["max_tokens"])

        client.chat.completions.create(**self.request())
        self.assertEqual(256, bodies[2]["max_tokens"])

        for body in bodies:
            for field in ("context_length", "max_input_tokens", "max_output_tokens"):
                self.assertNotIn(field, body)

    def test_context_space_reduces_the_output_budget(self):
        client, bodies = self.capture(
            limits=get_request_limits({"context_length": 522}))
        client.chat.completions.create(**self.request(max_tokens=128))
        self.assertEqual(8, bodies[0]["max_tokens"])

    def test_refusals_happen_before_dispatch(self):
        limits = get_request_limits({
            "context_length": 2048, "max_input_tokens": 1000,
            "max_output_tokens": 256,
        })
        client, bodies = self.capture(limits=limits)
        with self.assertRaises(TokenBudgetError):
            client.chat.completions.create(
                **self.request(messages=[{"role": "user", "content": "x" * 3001}],
                               max_tokens=128))
        self.assertEqual([], bodies)

        context_only, bodies = self.capture(
            limits=get_request_limits({"context_length": 2048}))
        with self.assertRaises(ValueError):
            context_only.chat.completions.create(**self.request())
        self.assertEqual([], bodies)


class ReasoningWireTest(WireCaptureTest):
    def test_effort_and_omission_decide_the_sampling_shape(self):
        cases = (
            # (model, profile defaults, request extra_body, expected on wire)
            ("gpt-5.6", {"reasoning_effort": "none"}, {},
             {"temperature": 0.2, "top_p": 0.8, "reasoning_effort": "none"}),
            ("gpt-5.6", {"reasoning_effort": "medium"}, {},
             {"reasoning_effort": "medium"}),
            ("gpt-5.6", {"reasoning_effort": "high"},
             {"reasoning_effort": "none"},
             {"temperature": 0.2, "top_p": 0.8, "reasoning_effort": "none"}),
            ("gpt-5.1", {}, {},
             {"temperature": 0.2, "top_p": 0.8}),
            ("o3", {}, {}, {}),
        )
        for model, defaults, extra, expected in cases:
            with self.subTest(model=model, defaults=defaults, extra=extra):
                client, bodies = self.capture(defaults)
                client.chat.completions.create(
                    model=model, messages=[{"role": "user", "content": "hello"}],
                    temperature=0.2, top_p=0.8, max_tokens=128,
                    extra_body=dict(extra))
                wire = bodies[0]
                self.assertEqual(128, wire["max_completion_tokens"])
                self.assertNotIn("max_tokens", wire)
                for key, value in expected.items():
                    self.assertEqual(value, wire.get(key))
                for key in ("temperature", "top_p", "reasoning_effort"):
                    if key not in expected:
                        self.assertNotIn(key, wire)

    def test_typed_effort_loses_to_extra_body_like_the_sdk(self):
        client, bodies = self.capture({})
        client.chat.completions.create(
            model="gpt-5.6", messages=[{"role": "user", "content": "hello"}],
            reasoning_effort="low", temperature=0.2, top_p=0.8,
            max_tokens=128,
            extra_body={"reasoning_effort": "none"})
        wire = bodies[0]
        self.assertEqual("none", wire["reasoning_effort"])
        self.assertEqual(0.2, wire["temperature"])
        self.assertEqual(0.8, wire["top_p"])


class FailoverWireTest(WireCaptureTest):
    def test_each_profile_supplies_its_own_defaults_and_reasoning_shape(self):
        primary, primary_bodies = self.capture({
            "temperature": 0.3, "top_p": 0.7, "reasoning_effort": "none",
        })
        secondary, secondary_bodies = self.capture({
            "temperature": 0.4, "top_p": 0.6, "reasoning_effort": "medium",
        })
        client = FailoverClient(primary, "qwen3-14b", secondary, "gpt-5.6")

        client.chat.completions.create(
            model="qwen3-14b", messages=[{"role": "user", "content": "hello"}],
            temperature=0.1, top_p=0.9, max_tokens=128)
        client.failover({"category": "rate_limited", "status_code": 429})
        client.chat.completions.create(
            model="qwen3-14b", messages=[{"role": "user", "content": "hello"}],
            temperature=0.1, top_p=0.9, max_tokens=128)

        before = primary_bodies[0]
        self.assertEqual("qwen3-14b", before["model"])
        self.assertEqual(0.1, before["temperature"])       # typed beats profile
        self.assertEqual(0.9, before["top_p"])
        self.assertEqual(128, before["max_tokens"])
        self.assertEqual("none", before["reasoning_effort"])

        after = secondary_bodies[0]
        self.assertEqual("gpt-5.6", after["model"])
        self.assertEqual(128, after["max_completion_tokens"])
        self.assertNotIn("max_tokens", after)
        self.assertEqual("medium", after["reasoning_effort"])
        self.assertNotIn("temperature", after)             # reasoning strips it
        self.assertNotIn("top_p", after)

    def test_profile_json_reasoning_effort_beats_the_dropdown(self):
        folded = get_provider_extra_body({
            "reasoning_effort": "low",
            "provider_extra_body": {"reasoning_effort": "high"},
        })
        client, bodies = self.capture(folded)
        client.chat.completions.create(
            model="qwen3-14b", messages=[{"role": "user", "content": "hello"}],
            max_tokens=128)
        self.assertEqual("high", bodies[0]["reasoning_effort"])


class CopiedProfileBodySamplingTest(WireCaptureTest):
    """The copied generation/review/three-pass path obeys the same sampling rule.

    Those callers construct the client from the profile Custom body *and* copy
    the same body into ``LLMGenParams.provider_extra_body``; the shared
    ``build_extra_body``/``ConfiguredOpenAI`` path must still let the typed task
    value win without disturbing budgets, effort, or provider-specific keys.
    """

    PROFILE_BODY = {
        "temperature": 0.8, "top_p": 0.2,
        "presence_penalty": 1.5, "frequency_penalty": 1.25,
        "top_k": 11, "max_tokens": 64, "reasoning_effort": "low",
    }

    def _copied_body_call(self, client, profile_body, **typed):
        from generate_script import LLMGenParams, build_extra_body
        params = LLMGenParams(
            max_tokens=typed.get("max_tokens", 128),
            temperature=typed.get("temperature", 0.0),
            top_p=typed.get("top_p", 0.1),
            presence_penalty=typed.get("presence_penalty", 0.0),
            provider_extra_body=dict(profile_body))
        client.chat.completions.create(
            **self.request(extra_body=build_extra_body(params), **typed))

    def test_copied_profile_body_loses_typed_sampling_on_every_path(self):
        # Generation, review and three-pass all reach this same shared request
        # path; one case per path label documents the intent without cloning it.
        for label in ("generation", "review", "three_pass"):
            with self.subTest(path=label):
                body = dict(self.PROFILE_BODY)
                client, bodies = self.capture(body)
                self._copied_body_call(
                    client, body, temperature=0.0, top_p=0.1,
                    presence_penalty=0.0, max_tokens=128)
                wire = bodies[0]
                self.assertEqual(0.0, wire["temperature"])
                self.assertEqual(0.1, wire["top_p"])
                self.assertEqual(0.0, wire["presence_penalty"])
                # A sampling key the task never types still comes from profile.
                self.assertEqual(1.25, wire["frequency_penalty"])
                self.assertEqual(11, wire["top_k"])
                # The profile body still caps the typed output budget.
                self.assertEqual(64, wire["max_tokens"])
                self.assertEqual("low", wire["reasoning_effort"])

    def test_explicit_zero_serializes_zero_over_a_profile_body(self):
        body = {"temperature": 0.8}
        client, bodies = self.capture(body)
        self._copied_body_call(client, body, temperature=0.0, max_tokens=128)
        self.assertEqual(0.0, bodies[0]["temperature"])
        self.assertEqual(128, bodies[0]["max_tokens"])

    def test_distinct_request_override_still_wins(self):
        # A request body that differs from the profile default is a genuine
        # per-request override, not a copied default, and must still overlay.
        client, bodies = self.capture({"temperature": 0.25, "top_p": 0.5})
        self._copied_body_call(
            client, {"temperature": 0.8, "top_p": 0.2},
            temperature=0.0, top_p=0.9, max_tokens=128)
        wire = bodies[0]
        self.assertEqual(0.8, wire["temperature"])
        self.assertEqual(0.2, wire["top_p"])

    def test_absent_typed_sampling_keeps_profile_values(self):
        body = {"temperature": 0.8, "top_p": 0.2,
                "presence_penalty": 1.5, "frequency_penalty": 1.25}
        client, bodies = self.capture(body)
        client.chat.completions.create(**self.request(max_tokens=128))
        wire = bodies[0]
        self.assertEqual(0.8, wire["temperature"])
        self.assertEqual(0.2, wire["top_p"])
        self.assertEqual(1.5, wire["presence_penalty"])
        self.assertEqual(1.25, wire["frequency_penalty"])

    def test_copied_profile_body_cannot_raise_the_budget(self):
        client, bodies = self.capture({"max_tokens": 999})
        self._copied_body_call(client, {"max_tokens": 999}, max_tokens=128)
        self.assertEqual(128, bodies[0]["max_tokens"])

    def test_reasoning_still_decides_the_sampling_shape(self):
        # A reasoning model strips the standard keys even when the profile body
        # and the typed task both supplied them; they must not reappear.
        body = {"temperature": 0.8, "top_p": 0.2, "reasoning_effort": "medium"}
        client, bodies = self.capture(body)
        self._copied_body_call(client, body, model="gpt-5.6", temperature=0.0,
                               top_p=0.9, max_tokens=128)
        wire = bodies[0]
        self.assertEqual(128, wire["max_completion_tokens"])
        self.assertEqual("medium", wire["reasoning_effort"])
        for key in ("max_tokens", "temperature", "top_p"):
            self.assertNotIn(key, wire)

        # An explicit effort=none on a reasoning model keeps sampling, and the
        # typed value (not the copied profile value) is what it keeps.
        none_body = {"temperature": 0.8, "reasoning_effort": "none"}
        none_client, none_bodies = self.capture(none_body)
        self._copied_body_call(none_client, none_body, model="gpt-5.6",
                               temperature=0.0, max_tokens=128)
        none_wire = none_bodies[0]
        self.assertEqual("none", none_wire["reasoning_effort"])
        self.assertEqual(0.0, none_wire["temperature"])

    def test_failover_keeps_typed_sampling_on_each_profile(self):
        from generate_script import LLMGenParams, build_extra_body
        primary_body = {"temperature": 0.8, "top_p": 0.2,
                        "reasoning_effort": "none"}
        secondary_body = {"temperature": 0.4, "top_p": 0.6,
                          "reasoning_effort": "none"}
        primary, primary_bodies = self.capture(primary_body)
        secondary, secondary_bodies = self.capture(secondary_body)
        client = FailoverClient(primary, "qwen3-14b", secondary, "qwen3-32b")

        def send(body):
            params = LLMGenParams(temperature=0.0, top_p=0.9, max_tokens=128,
                                  provider_extra_body=dict(body))
            client.chat.completions.create(
                **self.request(extra_body=build_extra_body(params),
                               temperature=0.0, top_p=0.9, max_tokens=128))

        send(primary_body)
        client.failover({"category": "rate_limited", "status_code": 429})
        send(secondary_body)

        self.assertEqual(0.0, primary_bodies[0]["temperature"])
        self.assertEqual(0.9, primary_bodies[0]["top_p"])
        self.assertEqual(0.0, secondary_bodies[0]["temperature"])
        self.assertEqual(0.9, secondary_bodies[0]["top_p"])
        self.assertEqual("qwen3-32b", secondary_bodies[0]["model"])


if __name__ == "__main__":
    unittest.main()
