"""Regression and property tests for JSON recursion safety in generate_script (#4116).

Verifies that deeply nested LLM replies, transform metadata, request logging
metadata, fingerprints, retry findings, chunk context entries, and active-script
publication payloads never leak RecursionError on either Python 3.10 or
Python 3.14, while valid replies and metadata behave identically.

All inputs are synthetic; no book or personal data is used.
"""
import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from hypothesis import example, given, strategies as st

import generate_script as gs
from tests import hypothesis_profile
import badigadi_json_repair
import badigadi_llm
import badigadi_artifacts
import generate_script
from tests.refactor_patch_helpers import patch_family

PY310_DEPTH = 1500
# Python 3.14 checks remaining C stack (~8 MB) instead of sys.getrecursionlimit().
# 100,000 nested containers overflows both Python 3.10 and Python 3.14 json.loads
# and json.dumps (lists), and 50,000 nested dicts overflows Python 3.14 json.dumps.
CROSS_VERSION_DEPTH = 100_000
CROSS_VERSION_DICT_DEPTH = 50_000
# The first depth is one that json.loads accepts on every Python.
REFUSED_REPLY_DEPTHS = (gs.MAX_REPLY_JSON_DEPTH + 1, PY310_DEPTH, CROSS_VERSION_DEPTH)


def _make_deep_array_text(depth: int, inner: str = "") -> str:
    return "[" * depth + inner + "]" * depth


def _make_deep_object_text(depth: int) -> str:
    return '{"a":' * depth + "1" + "}" * depth


def _make_deep_list(depth: int):
    value = 1
    for _ in range(depth):
        value = [value]
    return value


def _make_deep_dict(depth: int):
    value = 1
    for _ in range(depth):
        value = {"a": value}
    return value


def _dumps_raises_recursion_error(value) -> bool:
    try:
        json.dumps(value, allow_nan=False, ensure_ascii=True, separators=(",", ":"))
    except RecursionError:
        return True
    return False


class _SequenceClient:
    """Minimal OpenAI-compatible stub returning a sequence of content strings."""

    def __init__(self, replies):
        self._replies = list(replies)
        self.calls = 0

        def create(**_kwargs):
            content = self._replies[self.calls]
            self.calls += 1
            message = types.SimpleNamespace(content=content, reasoning_content=None)
            choice = types.SimpleNamespace(message=message, finish_reason="stop")
            return types.SimpleNamespace(choices=[choice], usage=None, id=f"req-{self.calls}")

        self.chat = types.SimpleNamespace(
            completions=types.SimpleNamespace(create=create))


class LLMJsonParserRecursionSafetyTests(unittest.TestCase):
    """Deeply nested model replies must refuse cleanly instead of crashing."""

    def test_clean_json_string_handles_deep_arrays_and_objects(self):
        for depth in REFUSED_REPLY_DEPTHS:
            with self.subTest(depth=depth):
                deep_array = _make_deep_array_text(depth)
                self.assertIsNone(gs.clean_json_string(deep_array))

                buried = _make_deep_array_text(
                    depth, '{"speaker":"ALICE","text":"Hello."}')
                self.assertIsNone(gs.clean_json_string(buried))

                preamble_then_valid = (
                    deep_array + ' [{"speaker":"ALICE","text":"Hello."}]')
                self.assertEqual(
                    '[{"speaker":"ALICE","text":"Hello."}]',
                    gs.clean_json_string(preamble_then_valid))

                deep_obj_in_array = "[" + _make_deep_object_text(depth) + "]"
                cleaned = gs.clean_json_string(deep_obj_in_array)
                self.assertIsNone(cleaned)

                valid_then_deep_obj = (
                    '[{"speaker":"ALICE","text":"Hello."}]'
                    + "[" + _make_deep_object_text(depth) + "]")
                self.assertIsNone(gs.clean_json_string(valid_then_deep_obj))

                # Trailing deep nested array must return None rather than being dropped.
                valid_then_deep_array = (
                    '[{"speaker":"ALICE","text":"Hello."}]'
                    + "[[" + deep_array + "]]")
                self.assertIsNone(gs.clean_json_string(valid_then_deep_array))

                # A leading deep array that holds an entry is no note: refuse it, or
                # its text disappears while the second array passes the quality gate.
                deep_obj = _make_deep_object_text(depth)
                for lead in (f'[{{"speaker":"BOB","text":"Wait.","x":{deep_array}}}]',
                             f'[{deep_array},{{"speaker":"BOB","text":"Wait."}}]',
                             f'[{{"speaker":"BOB","text":"Wait.","x":{deep_array}}},]',
                             f'[{{"speaker":"BOB","text":"Wait.","x":{deep_obj}}},]',
                             f'[{{"speaker":"BOB","text":"Wait."}} {{"speaker":"CARL","text":"Stay.","x":{deep_array}}}]'):
                    self.assertIsNone(gs.clean_json_string(
                        lead + '[{"speaker":"ALICE","text":"Hello."}]'))

                # A trailing deep array needing comma repair must also refuse.
                self.assertIsNone(gs.clean_json_string(
                    '[{"speaker":"ALICE","text":"Hello."}]'
                    + f'[[1,],{{"speaker":"BOB","text":"Wait.","x":{deep_array}}}]'))

    def test_extract_valid_json_objects_and_salvage_handle_deep_objects(self):
        for depth in REFUSED_REPLY_DEPTHS:
            with self.subTest(depth=depth):
                deep_obj = _make_deep_object_text(depth)
                extracted = badigadi_json_repair._extract_valid_json_objects(deep_obj)
                salvaged = gs.salvage_json_entries(deep_obj)
                self.assertEqual([], extracted)
                self.assertIsNone(salvaged)

                # All-or-nothing: a valid object followed by a deep object returns [].
                mixed = '{"speaker":"ALICE","text":"Hello."} ' + deep_obj
                mixed_extracted = badigadi_json_repair._extract_valid_json_objects(mixed)
                self.assertEqual([], mixed_extracted)
                self.assertIsNone(gs.salvage_json_entries(mixed))

    def test_get_json_array_parse_result_strict_branch_refuses_without_inner_salvage(self):
        for depth in REFUSED_REPLY_DEPTHS:
            with self.subTest(depth=depth):
                deep_array = _make_deep_array_text(depth)
                buried = _make_deep_array_text(
                    depth, '{"speaker":"ALICE","text":"Hello."}')
                with contextlib.redirect_stdout(io.StringIO()):
                    entries_plain, prov_plain = gs.get_json_array_parse_result(deep_array)
                    entries_buried, prov_buried = gs.get_json_array_parse_result(buried)
                    repaired_buried = gs.repair_json_array(buried)
                self.assertIsNone(entries_plain)
                self.assertIsNone(entries_buried)
                self.assertIsNone(repaired_buried)
                self.assertEqual({"method": "unparsed", "filtered_entries": 0}, prov_plain)
                self.assertEqual({"method": "unparsed", "filtered_entries": 0}, prov_buried)

    def test_get_json_array_parse_result_missing_comma_branch_refuses_deep_payload(self):
        # Missing comma between first two objects triggers JSONDecodeError in strict
        # parse before the deep array, then Fix 1 repairs the comma and hits
        # RecursionError. Returning unparsed prevents falling through to object salvage.
        for depth in REFUSED_REPLY_DEPTHS:
            with self.subTest(depth=depth):
                payload = (
                    '[{"speaker":"A"} {"speaker":"B"},'
                    + _make_deep_array_text(depth, '{"speaker":"C"}')
                    + "]")
                with contextlib.redirect_stdout(io.StringIO()):
                    entries, provenance = gs.get_json_array_parse_result(payload)
                self.assertIsNone(entries)
                self.assertEqual({"method": "unparsed", "filtered_entries": 0}, provenance)

    def test_get_json_array_parse_result_trailing_comma_branch_refuses_deep_payload(self):
        # Leading "[1,]" triggers JSONDecodeError in both strict parse and Fix 1,
        # then Fix 2 strips the trailing comma and hits RecursionError on the deep tail.
        for depth in REFUSED_REPLY_DEPTHS:
            with self.subTest(depth=depth):
                payload = (
                    '[[1,], '
                    + _make_deep_array_text(depth, '{"speaker":"C"}')
                    + "]")
                with contextlib.redirect_stdout(io.StringIO()):
                    entries, provenance = gs.get_json_array_parse_result(payload)
                self.assertIsNone(entries)
                self.assertEqual({"method": "unparsed", "filtered_entries": 0}, provenance)

    def test_reply_depth_limit_is_exact_and_the_same_on_every_python(self):
        for value, accepted in ((_make_deep_list(gs.MAX_REPLY_JSON_DEPTH), True),
                                (_make_deep_dict(gs.MAX_REPLY_JSON_DEPTH), True),
                                (_make_deep_list(gs.MAX_REPLY_JSON_DEPTH + 1), False),
                                (_make_deep_dict(gs.MAX_REPLY_JSON_DEPTH + 1), False)):
            text = json.dumps(value)
            if accepted:
                self.assertEqual(value, gs.load_reply_json(text))
            else:
                with self.assertRaises(RecursionError):
                    gs.load_reply_json(text)

        # Brackets inside JSON strings and escaped quotes/backslashes do not count as depth.
        bracket_heavy = [
            {"speaker": "ALICE", "text": "[" * 200 + "{" * 200 + 'quote "' + "[" * 120 + '" path\\'},
            {"speaker": "BOB", "text": "Fine."},
        ]
        self.assertEqual(bracket_heavy, gs.load_reply_json(json.dumps(bracket_heavy)))

        # Unmatched closing brackets cannot push depth negative to hide later deep nesting.
        with self.assertRaises(RecursionError):
            gs.load_reply_json("]" * 50 + _make_deep_array_text(gs.MAX_REPLY_JSON_DEPTH + 1))

        # Many sequential sibling objects and arrays stay at depth 2 and must be accepted.
        many_objects = [{"speaker": "NARRATOR", "text": f"Line {i}."}
                        for i in range(gs.MAX_REPLY_JSON_DEPTH + 10)]
        self.assertEqual(many_objects, gs.load_reply_json(json.dumps(many_objects)))
        many_arrays = [[i] for i in range(gs.MAX_REPLY_JSON_DEPTH + 10)]
        self.assertEqual(many_arrays, gs.load_reply_json(json.dumps(many_arrays)))

        # UTF-8 bytes/bytearray and UTF-16 bytes enforce the same depth cap before json.loads().
        at_limit_list = _make_deep_list(gs.MAX_REPLY_JSON_DEPTH)
        at_limit_bytes = json.dumps(at_limit_list).encode("utf-8")
        self.assertEqual(at_limit_list, gs.load_reply_json(at_limit_bytes))
        self.assertEqual(at_limit_list, gs.load_reply_json(bytearray(at_limit_bytes)))

        over_limit_bytes = _make_deep_array_text(gs.MAX_REPLY_JSON_DEPTH + 1).encode("utf-8")
        with self.assertRaises(RecursionError):
            gs.load_reply_json(over_limit_bytes)
        with self.assertRaises(RecursionError):
            gs.load_reply_json(bytearray(b'[{"a":1} {"b":' + over_limit_bytes + b"}]"))
        with self.assertRaises(RecursionError):
            gs.load_reply_json(
                _make_deep_array_text(gs.MAX_REPLY_JSON_DEPTH + 1).encode("utf-16"))
        self.assertEqual(
            {"text": "ok"},
            gs.load_reply_json(json.dumps({"text": "ok"}).encode("utf-16")),
        )
        # Escaped brackets inside UTF-8 and UTF-16 bytes strings do not trigger false positives.
        self.assertEqual(
            bracket_heavy,
            gs.load_reply_json(json.dumps(bracket_heavy).encode("utf-8")),
        )
        self.assertEqual(
            bracket_heavy,
            gs.load_reply_json(json.dumps(bracket_heavy).encode("utf-16")),
        )

        # Large escaped string scans linearly in O(1) extra memory without regex backtracking.
        big_escaped = '{"t":"' + '\\"' * 200_000 + '"}'
        self.assertFalse(badigadi_json_repair._json_text_nesting_exceeds(big_escaped, gs.MAX_REPLY_JSON_DEPTH))
        self.assertEqual(200_000, len(gs.load_reply_json(big_escaped)["t"]))

    def test_process_chunk_retries_leading_deep_array_with_comma_glitches(self):
        first = "Wait by the lantern."
        rest_lines = [
            "Fog drifted across the stone pier while the tide turned against the old pilings.",
            "The watchman unlocked the shed and checked the oil in each brass storm lamp.",
            "Two oarsmen carried a coiled line down the wet steps without speaking a word.",
            "Farther out in the bay a channel buoy rang once and then fell silent again.",
            "Nobody expected the ferry before sunrise, yet the shelter bench stayed full.",
            "Every quarter hour the clock above the quay struck a dull bronze note.",
        ]
        chunk = first + " " + " ".join(rest_lines)
        mk = lambda text: {"speaker": "NARRATOR", "text": text, "instruct": "Calm."}
        rest = json.dumps([mk(t) for t in rest_lines])
        full = [mk(first)] + [mk(t) for t in rest_lines]
        for depth in (gs.MAX_REPLY_JSON_DEPTH + 1, 500, PY310_DEPTH):
            deep = _make_deep_array_text(depth)
            leading_trailing_comma = (
                json.dumps([mk(first)])[:-2] + f', "x": {deep}}},]' + rest)
            leading_missing_comma = (
                "[" + json.dumps(mk(first)) + " "
                + json.dumps(mk(rest_lines[0]))[:-1] + f', "x": {deep}}}]'
                + json.dumps([mk(t) for t in rest_lines[1:]]))
            trailing_comma_tail = (
                rest + "[[1,], " + json.dumps(mk(first))[:-1] + f', "x": {deep}}}]')
            for label, bad_reply in (("lead_trailing_comma", leading_trailing_comma),
                                     ("lead_missing_comma", leading_missing_comma),
                                     ("trail_comma_tail", trailing_comma_tail)):
                with self.subTest(depth=depth, case=label), \
                        tempfile.TemporaryDirectory(prefix="aa2_gs_comma_deep_") as tmp_dir, \
                        patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": tmp_dir}), \
                        contextlib.redirect_stdout(io.StringIO()):
                    client = _SequenceClient([bad_reply, json.dumps(full)])
                    entries = gs.process_chunk(client, "synthetic-model", chunk, 1, 1, gs.LLMGenParams())
                    self.assertEqual(2, client.calls)
                    self.assertEqual(full, entries)

    def test_process_chunk_retries_every_reply_too_deep_for_the_later_steps(self):
        # json.loads accepts these depths (all but the last on Python 3.14, up to about
        # 960 on 3.10), but deepcopy in build_deterministic_repair does not.
        chunk = 'The lamp went out. "Who is there?" asked Anna.'
        good = [{"speaker": "NARRATOR", "text": "The lamp went out.", "instruct": "Calm."},
                {"speaker": "ANNA", "text": "Who is there?", "instruct": "Afraid."},
                {"speaker": "NARRATOR", "text": "asked Anna.", "instruct": "Calm."}]
        for depth in (500, 960, PY310_DEPTH, CROSS_VERSION_DEPTH):
            for nested in (_make_deep_array_text(depth), _make_deep_object_text(depth)):
                with self.subTest(depth=depth, start=nested[0]), \
                        tempfile.TemporaryDirectory(prefix="aa2_gs_chunk_") as tmp_dir, \
                        patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": tmp_dir}), \
                        contextlib.redirect_stdout(io.StringIO()):
                    deep_reply = json.dumps(good).replace(
                        '"instruct": "Afraid."', f'"instruct": "Afraid.", "extra": {nested}')
                    client = _SequenceClient([deep_reply, json.dumps(good)])
                    entries = gs.process_chunk(client, "synthetic-model", chunk, 1, 1, gs.LLMGenParams())
                    self.assertEqual(good, entries)
                    self.assertEqual(2, client.calls)


class TransformMetadataAndHelpersRecursionSafetyTests(unittest.TestCase):
    """Metadata serialization and audited json.dumps/json.loads helpers never leak RecursionError."""

    def test_get_transform_metadata_rejects_deep_structures_with_value_error(self):
        at_limit = _make_deep_list(gs.MAX_REPLY_JSON_DEPTH)
        self.assertEqual(at_limit, gs.get_transform_metadata({"accepted_metadata": at_limit}))

        for depth in (gs.MAX_REPLY_JSON_DEPTH + 1, PY310_DEPTH, CROSS_VERSION_DEPTH):
            with self.subTest(kind="list", depth=depth):
                with self.assertRaises(ValueError):
                    gs.get_transform_metadata({"accepted_metadata": _make_deep_list(depth)})
        with self.assertRaises(ValueError):
            gs.get_transform_metadata(
                {"accepted_metadata": _make_deep_dict(CROSS_VERSION_DICT_DEPTH)})

        # Decode-side RecursionError also maps to ValueError.
        with patch.object(gs.json, "loads", side_effect=RecursionError("deep decode")):
            with self.assertRaises(ValueError):
                gs.get_transform_metadata({"accepted_metadata": {"ok": [1, 2]}})

        # Valid metadata and existing rejection contracts stay identical.
        source = {"accepted_metadata": {"repairs": [{"indexes": [0, 1]}]}}
        copied = gs.get_transform_metadata(source)
        source["accepted_metadata"]["repairs"][0]["indexes"].append(2)
        self.assertEqual({"repairs": [{"indexes": [0, 1]}]}, copied)
        self.assertIsNone(gs.get_transform_metadata(None))
        self.assertIsNone(gs.get_transform_metadata({}))
        with self.assertRaises(ValueError):
            gs.get_transform_metadata({"accepted_metadata": {"big": "x" * 65537}})

    def test_call_llm_for_entries_retries_and_recovers_from_deep_json_reply(self):
        valid_reply = '[{"speaker":"NARRATOR","text":"The lamp went out.","instruct":"Calm."}]'
        for depth in (PY310_DEPTH, CROSS_VERSION_DEPTH):
            with self.subTest(depth=depth):
                deep_reply = _make_deep_array_text(depth)
                with tempfile.TemporaryDirectory(prefix="aa2_gs_json_safety_") as tmp_dir, \
                        patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": tmp_dir}), \
                        contextlib.redirect_stdout(io.StringIO()):
                    client = _SequenceClient([deep_reply, valid_reply])
                    entries = gs.call_llm_for_entries(
                        client, "synthetic-model", "sys", "usr", gs.LLMGenParams(),
                        log_name="safety_test.log", label="CHUNK 1/1", max_retries=1)
                    self.assertEqual(2, client.calls)
                    self.assertEqual(
                        [{"speaker": "NARRATOR", "text": "The lamp went out.", "instruct": "Calm."}],
                        entries)

                    # With retries exhausted, raw_fallback + parse + salvage return [] cleanly.
                    exhausted_client = _SequenceClient([deep_reply])
                    exhausted = gs.call_llm_for_entries(
                        exhausted_client, "synthetic-model", "sys", "usr", gs.LLMGenParams(),
                        log_name="safety_test.log", label="CHUNK 1/1", max_retries=0)
                    self.assertEqual([], exhausted)

    def test_call_llm_for_entries_request_log_survives_deep_response_schema(self):
        valid_reply = '[{"speaker":"NARRATOR","text":"Hello.","instruct":"Calm."}]'
        for deep_schema in (_make_deep_list(PY310_DEPTH), _make_deep_list(CROSS_VERSION_DEPTH)):
            params = gs.LLMGenParams(
                structured_output="on",
                response_schema={"name": "entries", "schema": deep_schema},
            )
            with tempfile.TemporaryDirectory(prefix="aa2_gs_reqlog_") as tmp_dir, \
                    patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": tmp_dir}), \
                    contextlib.redirect_stdout(io.StringIO()):
                client = _SequenceClient([valid_reply])
                entries = gs.call_llm_for_entries(
                    client, "synthetic-model", "sys", "usr", params,
                    log_name="reqlog_test.log", label="CHUNK 1/1", max_retries=0)
            self.assertEqual(1, len(entries))
            self.assertEqual("NARRATOR", entries[0]["speaker"])

    def test_call_llm_for_object_retries_on_deep_extract_and_parse_recursion(self):
        valid_reply = '{"speaker":"ALICE","tone":"warm"}'
        # Depth 1500 overflows Python 3.10; depth 50,000 passes extract_json_object
        # on Python 3.14 and previously crashed json.dumps inside extract(); depth
        # 100,000 overflows json.loads on both Python 3.10 and Python 3.14.
        for depth in (gs.MAX_REPLY_JSON_DEPTH + 1, PY310_DEPTH, CROSS_VERSION_DICT_DEPTH,
                      CROSS_VERSION_DEPTH):
            with self.subTest(depth=depth):
                deep_obj = _make_deep_object_text(depth)
                with tempfile.TemporaryDirectory(prefix="aa2_gs_obj_") as tmp_dir, \
                        patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": tmp_dir}), \
                        contextlib.redirect_stdout(io.StringIO()):
                    client = _SequenceClient([deep_obj, valid_reply])
                    result = gs.call_llm_for_object(
                        client, "synthetic-model", "sys", "usr", gs.LLMGenParams(),
                        label="OBJ 1/1", max_retries=1)
                    self.assertEqual({"speaker": "ALICE", "tone": "warm"}, result)
                    self.assertEqual(2, client.calls)

        # Also cover RecursionError from json.dumps inside call_llm_for_object's
        # extract() deterministically across runtimes (depth-50,000 triggers it
        # natively on Python 3.14 while Python 3.10 refuses earlier in loads()).
        real_dumps = json.dumps
        dump_calls = {"count": 0}

        def fail_first_extract_dumps(value, *args, **kwargs):
            # Request/response logging passes allow_nan=False; extract() does not.
            if "allow_nan" not in kwargs and dump_calls["count"] == 0:
                dump_calls["count"] += 1
                raise RecursionError("deep extract dump")
            return real_dumps(value, *args, **kwargs)

        with tempfile.TemporaryDirectory(prefix="aa2_gs_obj_dump_") as tmp_dir, \
                patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": tmp_dir}), \
                patch.object(json, "dumps", side_effect=fail_first_extract_dumps), \
                contextlib.redirect_stdout(io.StringIO()):
            client = _SequenceClient([valid_reply, valid_reply])
            result = gs.call_llm_for_object(
                client, "synthetic-model", "sys", "usr", gs.LLMGenParams(),
                label="OBJ 1/1", max_retries=1)
        self.assertEqual({"speaker": "ALICE", "tone": "warm"}, result)
        self.assertEqual(2, client.calls)

        # Also cover RecursionError inside call_llm_for_object's inner parse().
        real_loads = json.loads
        load_calls = {"count": 0}

        def fail_second_loads(payload, *args, **kwargs):
            load_calls["count"] += 1
            if load_calls["count"] == 2:
                raise RecursionError("deep parse payload")
            return real_loads(payload, *args, **kwargs)

        def require_speaker(payload):
            if "speaker" not in payload:
                raise ValueError("missing speaker")

        with tempfile.TemporaryDirectory(prefix="aa2_gs_obj_parse_") as tmp_dir, \
                patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": tmp_dir}), \
                patch.object(json, "loads", side_effect=fail_second_loads), \
                contextlib.redirect_stdout(io.StringIO()):
            client = _SequenceClient([valid_reply, valid_reply])
            result = gs.call_llm_for_object(
                client, "synthetic-model", "sys", "usr", gs.LLMGenParams(),
                label="OBJ 1/1", validate_object=require_speaker, max_retries=1)
        self.assertEqual({"speaker": "ALICE", "tone": "warm"}, result)
        self.assertEqual(2, client.calls)

        # Without validate_object, parse() RecursionError must retry rather than accept {}.
        load_calls["count"] = 0
        with tempfile.TemporaryDirectory(prefix="aa2_gs_obj_parse_noval_") as tmp_dir, \
                patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": tmp_dir}), \
                patch.object(json, "loads", side_effect=fail_second_loads), \
                contextlib.redirect_stdout(io.StringIO()):
            client = _SequenceClient([valid_reply, valid_reply])
            result = gs.call_llm_for_object(
                client, "synthetic-model", "sys", "usr", gs.LLMGenParams(),
                label="OBJ 1/1", max_retries=1)
        self.assertEqual({"speaker": "ALICE", "tone": "warm"}, result)
        self.assertEqual(2, client.calls)

        # With retries exhausted and no validator, parse() RecursionError returns [].
        with tempfile.TemporaryDirectory(prefix="aa2_gs_obj_parse_exhaust_") as tmp_dir, \
                patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": tmp_dir}), \
                patch.object(json, "loads", side_effect=[
                    {"speaker": "ALICE"},
                    RecursionError("deep parse payload"),
                    RecursionError("deep salvage payload")]):
            with contextlib.redirect_stdout(io.StringIO()):
                client = _SequenceClient([valid_reply])
                result = gs.call_llm_for_object(
                    client, "synthetic-model", "sys", "usr", gs.LLMGenParams(),
                    label="OBJ 1/1", max_retries=0)
        self.assertEqual([], result)
        self.assertEqual(1, client.calls)

    def test_redact_recovery_value_handles_deep_shared_and_cyclic_structures(self):
        # Deep nesting fails Python recursion limit on both 3.10 and 3.14 when recursive.
        deep = {"api_key": "secret-val"}
        for _ in range(1500):
            deep = {"nested": deep}
        redacted = gs.redact_recovery_value(deep)
        cursor = redacted
        for _ in range(1500):
            cursor = cursor["nested"]
        self.assertEqual("[REDACTED]", cursor["api_key"])

        # Shared non-cyclic references copy normally; cycles become "[CIRCULAR]".
        shared = {"token": "abc", "ok": 1}
        dag = {"first": shared, "second": shared}
        redacted_dag = gs.redact_recovery_value(dag)
        self.assertEqual({"token": "[REDACTED]", "ok": 1}, redacted_dag["first"])
        self.assertEqual({"token": "[REDACTED]", "ok": 1}, redacted_dag["second"])
        self.assertIsNot(redacted_dag["first"], redacted_dag["second"])

        cyclic = {"password": "pw"}
        cyclic["self"] = cyclic
        redacted_cyclic = gs.redact_recovery_value(cyclic)
        self.assertEqual("[REDACTED]", redacted_cyclic["password"])
        self.assertEqual("[CIRCULAR]", redacted_cyclic["self"])

        cyclic_list = []
        cyclic_list.append(cyclic_list)
        self.assertEqual(["[CIRCULAR]"], gs.redact_recovery_value(cyclic_list))
        self.assertEqual("[REDACTED]", gs.redact_recovery_value({"ok": 1}, key="api_key"))
        self.assertEqual("plain", gs.redact_recovery_value("plain"))
        self.assertEqual(
            [{"secret": "[REDACTED]", "a": 1}, {"b": 2}],
            gs.redact_recovery_value([{"secret": "s", "a": 1}, {"b": 2}]),
        )

        # Reaching redact_recovery_value through call_llm_for_entries error recording
        # with deep provider_extra_body must record the API error, not raise RecursionError.
        class _FailingClient:
            def __init__(self):
                def create(**_kwargs):
                    raise RuntimeError("provider unavailable")
                self.chat = types.SimpleNamespace(
                    completions=types.SimpleNamespace(create=create))

        events = []
        params = gs.LLMGenParams(provider_extra_body=deep)
        with tempfile.TemporaryDirectory(prefix="aa2_gs_redact_") as tmp_dir, \
                patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": tmp_dir}), \
                contextlib.redirect_stdout(io.StringIO()):
            entries = gs.call_llm_for_entries(
                _FailingClient(), "synthetic-model", "sys", "usr", params,
                log_name="redact_test.log", label="CHUNK 1/1", max_retries=0,
                attempt_observer=events.append)
        self.assertEqual([], entries)
        self.assertEqual(1, len(events))
        self.assertEqual("api_error", events[0]["outcome"])

    def test_get_generation_fingerprint_maps_recursion_error_to_value_error(self):
        deep_extra = _make_deep_list(CROSS_VERSION_DEPTH)
        params = gs.LLMGenParams(provider_extra_body=deep_extra)
        with self.assertRaises(ValueError):
            gs.get_generation_fingerprint("source text", ["source text"], "m", "u", params, 1000)

        deep_1500 = _make_deep_list(PY310_DEPTH)
        params_1500 = gs.LLMGenParams(provider_extra_body=deep_1500)
        if _dumps_raises_recursion_error(deep_1500):
            with self.assertRaises(ValueError):
                gs.get_generation_fingerprint(
                    "source text", ["source text"], "m", "u", params_1500, 1000)

    def test_build_retry_feedback_message_falls_back_on_deep_findings(self):
        quality = {
            "findings": [{"code": "custom_deep_issue", "detail": _make_deep_list(CROSS_VERSION_DEPTH)}]
        }
        self.assertEqual("findings: custom_deep_issue", badigadi_llm._build_retry_feedback_message(quality))

    def test_build_chunk_context_maps_recursion_error_to_value_error(self):
        deep_entry = {"speaker": "ALICE", "text": "Hi.", "meta": _make_deep_list(CROSS_VERSION_DEPTH)}
        with self.assertRaises(ValueError):
            badigadi_llm._build_chunk_context(2, 3, [deep_entry])

    def test_publish_completed_generation_maps_recursion_error_to_value_error(self):
        with tempfile.TemporaryDirectory(prefix="aa2_gs_pub_") as tmp_dir:
            root = Path(tmp_dir)
            input_path = root / "source.txt"
            source_bytes = b"Synthetic story text."
            input_path.write_bytes(source_bytes)
            input_sha = hashlib.sha256(source_bytes).hexdigest()
            output_path = root / "annotated_script.json"

            # Real depth-1500 trigger on Python 3.10 (indent=2 is O(depth^2) bytes
            # when it succeeds on Python 3.14, so avoid huge depths with indent=2).
            deep_1500 = _make_deep_list(PY310_DEPTH)
            valid_entries = [{"speaker": "NARRATOR", "text": "Hi.", "instruct": ""}]
            valid_manifest = {"status": "verified"}
            if _dumps_raises_recursion_error(deep_1500):
                with self.assertRaisesRegex(ValueError, "entries exceed maximum JSON nesting depth"):
                    gs.publish_completed_generation(
                        str(output_path),
                        [{"speaker": "NARRATOR", "text": "Hi.", "extra": deep_1500}],
                        valid_manifest, str(input_path), input_sha, data_dir=str(root))
                with self.assertRaisesRegex(ValueError, "manifest exceeds maximum JSON nesting depth"):
                    gs.publish_completed_generation(
                        str(output_path), valid_entries,
                        {"status": "verified", "extra": deep_1500},
                        str(input_path), input_sha, data_dir=str(root))

            # Deterministic cross-version coverage for both active json.dumps sites (entries & manifest).
            with patch.object(gs.json, "dumps", side_effect=RecursionError("deep entries")):
                with self.assertRaisesRegex(ValueError, "entries exceed maximum JSON nesting depth"):
                    gs.publish_completed_generation(
                        str(output_path), valid_entries, valid_manifest,
                        str(input_path), input_sha, data_dir=str(root))

            real_dumps = json.dumps
            dump_calls = {"count": 0}

            def fail_manifest_dumps(*args, **kwargs):
                dump_calls["count"] += 1
                if dump_calls["count"] == 2:
                    raise RecursionError("deep manifest")
                return real_dumps(*args, **kwargs)

            with patch.object(gs.json, "dumps", side_effect=fail_manifest_dumps):
                with self.assertRaisesRegex(ValueError, "manifest exceeds maximum JSON nesting depth"):
                    gs.publish_completed_generation(
                        str(output_path), valid_entries, valid_manifest,
                        str(input_path), input_sha, data_dir=str(root))

            # Non-active output path also converts RecursionError to ValueError.
            saved_dir = root / "scripts"
            saved_dir.mkdir()
            saved_output = saved_dir / "saved.json"
            with patch_family((badigadi_artifacts, generate_script), 'atomic_json_write', side_effect=RecursionError("deep entries")):
                with self.assertRaisesRegex(ValueError, "entries exceed maximum JSON nesting depth"):
                    gs.publish_completed_generation(
                        str(saved_output), valid_entries, valid_manifest,
                        str(input_path), input_sha, data_dir=str(root))
            with patch_family((badigadi_artifacts, generate_script), 'save_generation_quality_manifest', side_effect=RecursionError("deep manifest")):
                with self.assertRaisesRegex(ValueError, "manifest exceeds maximum JSON nesting depth"):
                    gs.publish_completed_generation(
                        str(saved_output), valid_entries, valid_manifest,
                        str(input_path), input_sha, data_dir=str(root))


_SAFE_TOKEN = st.text(
    alphabet=st.characters(
        blacklist_categories=("Cs", "Cc"),
        blacklist_characters="[]{}<>`",
    ),
    min_size=1,
    max_size=24,
)

_ENTRY_STRATEGY = st.fixed_dictionaries({
    "speaker": st.sampled_from(["NARRATOR", "ALICE", "BOB", "CLARA"]),
    "text": _SAFE_TOKEN,
    "instruct": st.sampled_from(["", "Calm.", "Softly, with care."]),
})


class LLMJsonSafetyPropertyTests(unittest.TestCase):
    """Hypothesis properties under tests.hypothesis_profile."""

    def test_hypothesis_profile_active(self):
        found = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertGreaterEqual(len(found), 2)
        for name, configured in found.items():
            self.assertIs(configured, hypothesis_profile.ACTIVE_SETTINGS, name)

    @given(
        entries=st.lists(_ENTRY_STRATEGY, min_size=1, max_size=5),
        fenced=st.booleans(),
        preamble=st.sampled_from(["", "[Note] ", "Here is the output:\n", "<think>plan</think>\n"]),
    )
    def test_valid_llm_json_arrays_round_trip_identically(self, entries, fenced, preamble):
        raw = json.dumps(entries, ensure_ascii=False)
        reply = preamble + (f"```json\n{raw}\n```" if fenced else raw)
        cleaned = gs.clean_json_string(reply)
        self.assertIsNotNone(cleaned)
        parsed, provenance = gs.get_json_array_parse_result(cleaned)
        self.assertEqual(entries, parsed)
        self.assertEqual("strict_json", provenance["method"])
        self.assertEqual(0, provenance["filtered_entries"])

    @example(depth=PY310_DEPTH, shape="array")
    @example(depth=PY310_DEPTH, shape="object")
    @example(depth=PY310_DEPTH, shape="missing_comma")
    @example(depth=PY310_DEPTH, shape="trailing_comma")
    @example(depth=CROSS_VERSION_DEPTH, shape="array")
    @example(depth=CROSS_VERSION_DEPTH, shape="object")
    @given(
        depth=st.integers(min_value=1, max_value=2000),
        shape=st.sampled_from(["array", "object", "missing_comma", "trailing_comma"]),
    )
    def test_nested_payloads_never_leak_recursion_error(self, depth, shape):
        if shape == "array":
            payload = _make_deep_array_text(depth)
        elif shape == "object":
            payload = _make_deep_object_text(depth)
        elif shape == "missing_comma":
            payload = '[{"a":1} {"b":2},' + _make_deep_array_text(depth) + "]"
        else:
            payload = "[[1,], " + _make_deep_array_text(depth) + "]"

        with contextlib.redirect_stdout(io.StringIO()):
            cleaned = gs.clean_json_string(payload)
            self.assertTrue(cleaned is None or isinstance(cleaned, str))
            entries, provenance = gs.get_json_array_parse_result(payload)
            self.assertTrue(entries is None or isinstance(entries, list))
            self.assertIsInstance(provenance, dict)
            repaired = gs.repair_json_array(payload)
            self.assertTrue(repaired is None or isinstance(repaired, list))
            objects = badigadi_json_repair._extract_valid_json_objects(payload)
            self.assertIsInstance(objects, list)
            salvaged = gs.salvage_json_entries(payload)
            self.assertTrue(salvaged is None or isinstance(salvaged, list))


if __name__ == "__main__":
    unittest.main()
