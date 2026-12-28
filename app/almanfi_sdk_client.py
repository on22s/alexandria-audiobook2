"""The OpenAI SDK client that does not retry a permanent error.

Construct it through `llm_provider.OpenAI`. Tests patch that name.

Part of the llm_provider split (#4403).
"""

from types import SimpleNamespace

import httpx2
from openai import OpenAI as _SDKOpenAI

from almanfi_error_policy import get_reasoning_effort_error
from almanfi_script_refusals import (
    _can_read_script_refusal, _decode_script_json_bytes, _read_bounded_script_response_body,
    _record_script_request, read_script_refusal, record_script_response,
)

_DETERMINISTIC_ERROR_STATUSES = frozenset({400, 401, 403, 404, 405, 410, 413, 422})


class _DeterministicErrorOpenAI(_SDKOpenAI):
    """SDK transport retries are for transient failures only.

    The SDK honours a provider's ``x-should-retry: true`` even on deterministic
    4xx responses, which would repeat a bad request before the app ever
    classifies it. Invalid requests, auth/model mistakes and missing methods or
    resources are terminal here. Template conflicts can also be HTTP 500.
    Segmentation and attribution also check read_script_refusal before a
    server-error retry. Other callers keep the ordinary SDK policy.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # SDK copies can share an HTTP client. Register each hook only once.
        for event, hook in (("request", _record_script_request), ("response", record_script_response)):
            hooks = self._client.event_hooks[event]
            if hook not in hooks:
                hooks.insert(0, hook)

    def _should_retry(self, response):
        if getattr(response, "status_code", None) in _DETERMINISTIC_ERROR_STATUSES:
            return False
        # Leave unread streams to the refusal peek after checking SDK retry policy.
        if response.status_code == 500 and response.is_closed and get_reasoning_effort_error(response):
            return False
        # Ask the SDK first. Reading for a refusal only when it would retry leaves
        # a declined retry's unread body to the SDK's own error path.
        should_retry = super()._should_retry(response)
        if not should_retry or response.status_code not in (500, 502):
            return should_retry
        if response.is_closed:
            return not read_script_refusal(response)
        if not _can_read_script_refusal(response.status_code, response.headers):
            return True
        raw = _read_bounded_script_response_body(response)
        if raw is None:
            return True
        parsed = _decode_script_json_bytes(raw)
        probe = SimpleNamespace(status_code=response.status_code, body=parsed)
        if read_script_refusal(probe):
            # Reuse the bytes we already read so the SDK raises with the exact
            # refusal body without re-iterating a consumed stream.
            response._content = raw
            response.is_stream_consumed = True
            response.close()
            return False
        # Non-refusal: leave response unclosed and _content unset so SDK retry
        # closes once and rewind()==False reads and closes via _PrefixReplayStream.
        return True

    def _prepare_url(self, url):
        base = self.base_url
        base_path, separator, base_query = base.raw_path.partition(b"?")
        if separator:
            target = httpx2.URL(url)
            if target.is_relative_url:
                # SDK raw_path includes the query. Insert the operation into
                # the path before retaining the gateway's exact parameters.
                path, _, query = target.raw_path.lstrip(b"/").partition(b"?")
                queries = b"&".join(filter(None, (base_query, query)))
                return base.copy_with(raw_path=base_path + path + b"?" + queries)
        return super()._prepare_url(url)
