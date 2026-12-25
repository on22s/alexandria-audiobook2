"""Regression tests for global RequestValidationError sanitization (#4029).

Covers non-finite floats (NaN, Infinity, -Infinity, 1e400) across all 14+
affected routes, unserializable bytes/buffers/sets/objects/UploadFile/huge ints,
non-string dict keys, cyclic and deep payloads (including Python 3.14 deep JSON
error bodies), and exact 422 structure parity for valid validation errors.

Keeps zero top-level hypothesis imports so bare Python CI runs cleanly.
"""

import asyncio
import collections.abc
import decimal
from decimal import Decimal
import io
import json
import math
import unittest
from unittest.mock import patch

from fastapi import FastAPI, Form
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field
from starlette.datastructures import Headers, UploadFile as StarletteUploadFile
from starlette.requests import Request

import app as app_module


def _reject_json_constant(value):
    raise ValueError(f"Non-standard JSON constant in response: {value}")


def _parse_strict_json(text):
    return json.loads(text, parse_constant=_reject_json_constant)


class _UnserializableObject:
    __slots__ = ()


class _BrokenStrObject:
    __slots__ = ()

    def __str__(self):
        raise RuntimeError("boom in __str__")


class _CustomMapping(dict):
    pass


class _BrokenMapping(collections.abc.Mapping):
    def __getitem__(self, key):
        raise RuntimeError("boom in __getitem__")

    def __iter__(self):
        raise RuntimeError("boom in __iter__")

    def __len__(self):
        return 1


class NanJsonValidationTests(unittest.TestCase):
    def test_nan_and_infinity_return_strict_422_json_across_all_affected_routes(self):
        zero_token = "0" * 64
        cases = (
            ("POST", "/api/voicelab/preflight", '{"stages":["name"],"target_loss":NaN}'),
            ("POST", "/api/voicelab/preflight", '{"stages":["name"],"target_loss":Infinity}'),
            ("POST", "/api/voicelab/preflight", '{"stages":["name"],"target_loss":-Infinity}'),
            ("POST", "/api/voicelab/preflight", '{"stages":["name"],"target_loss":1e400}'),
            ("POST", "/api/voicelab/start", '{"stages":["name"],"target_loss":NaN}'),
            ("POST", "/api/voicelab/start", '{"stages":["name"],"target_loss":Infinity}'),
            ("POST", "/api/lora/train", '{"name":"a","dataset_id":"d","lr":NaN}'),
            ("POST", "/api/lora/train", '{"name":"a","dataset_id":"d","lr":Infinity}'),
            ("POST", "/api/lora/train", '{"name":"a","dataset_id":"d","lr":-Infinity}'),
            ("POST", "/api/casting/marks/batch", '{"changes":[{"voice_id":"designer/a","patch":{"x":NaN},"expected":{}}]}'),
            ("POST", "/api/dataset_builder/update_rows", '{"rows":[{"x":NaN}]}'),
            ("POST", "/api/dataset_builder/edit_rows", '{"edits":[{"index":0,"row":{"x":NaN}}]}'),
            ("POST", "/api/chunks/restore", '{"chunk":{"x":NaN}}'),
            ("POST", "/api/voices/NARRATOR/style_timeline", f'{{"book_token":"{zero_token}","from_index":NaN,"style":"calm"}}'),
            ("POST", "/api/voices/NARRATOR/style_timeline", f'{{"book_token":"{zero_token}","from_index":Infinity,"style":"calm"}}'),
            ("POST", "/api/voices/NARRATOR/version_timeline", f'{{"book_token":"{zero_token}","entries":[{{"from_index":NaN,"version_id":"v1"}}]}}'),
            ("POST", "/api/voices/NARRATOR/versions", f'{{"book_token":"{zero_token}","label":"v1","config":{{"x":NaN}}}}'),
            ("POST", "/api/voice_config/save", '{"voices":{"A":{"versions":{"v":{"x":NaN}}}},"bad":1}'),
            ("POST", "/api/suggest_voices/apply", '{"suggestion":{"x":NaN}}'),
            ("POST", "/api/pronunciation/save", '{"names":{"a":"b"},"x":NaN}'),
            ("POST", "/api/calibre/config", '{"root_url":"https://example.com","x":NaN}'),
        )
        client = TestClient(app_module.app, raise_server_exceptions=False)
        for method, path, raw in cases:
            with self.subTest(method=method, path=path, raw=raw):
                response = client.request(
                    method,
                    path,
                    content=raw,
                    headers={"Content-Type": "application/json"},
                )
                self.assertEqual(422, response.status_code, response.text)
                body = _parse_strict_json(response.text)
                self.assertIn("detail", body)
                self.assertIsInstance(body["detail"], list)
                self.assertTrue(body["detail"])
                self.assertEqual("nosniff", response.headers.get("x-content-type-options"))

    def test_deep_json_payloads_on_llm_routes_never_return_500(self):
        deep_list = "[" * 1500 + "0" + "]" * 1500
        deep_obj = '{"a":' * 1500 + "1" + "}" * 1500
        client = TestClient(app_module.app, raise_server_exceptions=False)
        for path in ("/api/llm/test", "/api/llm/models"):
            for label, nested in (("list", deep_list), ("dict", deep_obj)):
                raw = (
                    '{"base_url":"http://localhost:11434/v1","api_key":"local",'
                    '"model_name":"m","provider_extra_body":{"x":' + nested + "}}"
                )
                with self.subTest(path=path, kind=label):
                    response = client.post(
                        path,
                        content=raw,
                        headers={"Content-Type": "application/json"},
                    )
                    self.assertIn(response.status_code, (400, 422), response.text)
                    body = _parse_strict_json(response.text)
                    self.assertIn("detail", body)

    def test_sanitize_handles_unserializable_objects_buffers_sets_keys_decimals_and_huge_ints(self):
        released = memoryview(bytearray(b"\xff\xfe"))
        released.release()
        cases = (
            ("set_bad_bytes", {b"\xff\xfe"}),
            ("frozenset_nan", frozenset({float("nan"), float("inf"), float("-inf")})),
            ("bytearray_bad", bytearray(b"\xff\xfe\xfd")),
            ("memoryview_bad", memoryview(b"\xff\xfe\xfd")),
            ("memoryview_released", released),
            ("complex", complex(1, 2)),
            ("plain_object", object()),
            ("slotted_object", _UnserializableObject()),
            ("broken_str_object", _BrokenStrObject()),
            ("tuple_key_dict", {(1, 2): "val"}),
            ("frozenset_key_dict", {frozenset({1, 2}): "val"}),
            ("bytes_key_dict", {b"\xff\xfe": "val"}),
            ("nan_key_dict", {float("nan"): "val"}),
            ("surrogate_key_dict", {"bad\ud800": "val\udfff"}),
            ("decimal_nan", Decimal("NaN")),
            ("decimal_snan", Decimal("sNaN")),
            ("decimal_inf", Decimal("Infinity")),
            ("decimal_neginf", Decimal("-Infinity")),
            ("decimal_huge", Decimal("1e5000")),
            ("big_int", 10 ** 5000),
            ("neg_big_int", -(10 ** 5000)),
            ("io_stream", io.BytesIO(b"\xff\xfe")),
            ("custom_mapping", _CustomMapping({(1, 2): bytearray(b"\xff")})),
            ("broken_mapping", _BrokenMapping()),
            ("wide_list_budget", list(range(25000))),
        )
        for label, value in cases:
            with self.subTest(label=label):
                sanitized = app_module._sanitize_validation_detail(value)
                encoded = json.dumps(sanitized, ensure_ascii=False, allow_nan=False).encode("utf-8")
                parsed = _parse_strict_json(encoded.decode("utf-8"))
                self.assertIsNotNone(parsed)
        self.assertEqual([r"\xff\xfe"], app_module._sanitize_validation_detail({b"\xff\xfe"}))
        self.assertEqual(["NaN"], app_module._sanitize_validation_detail(frozenset({float("nan")})))
        self.assertEqual(r"\xff\xfe\xfd", app_module._sanitize_validation_detail(bytearray(b"\xff\xfe\xfd")))
        self.assertEqual(r"\xff\xfe\xfd", app_module._sanitize_validation_detail(memoryview(b"\xff\xfe\xfd")))
        self.assertEqual("<memoryview>", app_module._sanitize_validation_detail(released))
        self.assertEqual("<BytesIO>", app_module._sanitize_validation_detail(io.BytesIO(b"\xff\xfe")))
        exact_bytes = b"a" * app_module._MAX_VALIDATION_BYTES
        self.assertEqual("a" * app_module._MAX_VALIDATION_BYTES, app_module._sanitize_validation_detail(exact_bytes))
        self.assertTrue(
            app_module._sanitize_validation_detail(b"a" * (app_module._MAX_VALIDATION_BYTES + 1)).endswith("...<truncated>")
        )
        self.assertTrue(
            app_module._sanitize_validation_detail(bytearray(b"b" * (app_module._MAX_VALIDATION_BYTES + 1))).endswith("...<truncated>")
        )
        self.assertTrue(
            app_module._sanitize_validation_detail(memoryview(b"c" * (app_module._MAX_VALIDATION_BYTES + 1))).endswith("...<truncated>")
        )
        for buffer in (bytes, bytearray, lambda raw: memoryview(bytes(raw))):
            preview = app_module._sanitize_validation_detail(buffer(b"a" * (app_module._MAX_VALIDATION_BYTES + 10)))
            self.assertEqual("a" * app_module._MAX_VALIDATION_BYTES + "...<truncated>", preview)
        wide_list_out = app_module._sanitize_validation_detail(list(range(25000)))
        self.assertEqual("<truncated>", wide_list_out[-1])
        self.assertLessEqual(len(wide_list_out), app_module._MAX_VALIDATION_NODES)
        yielded_pairs = [0]

        class _CountingWideMapping(collections.abc.Mapping):
            def __getitem__(self, key):
                return key

            def __iter__(self):
                return iter(range(25000))

            def __len__(self):
                return 25000

            def items(self):
                for idx in range(25000):
                    yielded_pairs[0] += 1
                    yield idx, idx

        wide_dict_out = app_module._sanitize_validation_detail(_CountingWideMapping())
        self.assertEqual("<truncated>", wide_dict_out["<truncated>"])
        self.assertLessEqual(len(wide_dict_out), app_module._MAX_VALIDATION_NODES)
        self.assertLess(yielded_pairs[0], 25000)
        with patch.object(app_module, "_MAX_VALIDATION_NODES", 2):
            self.assertEqual({"<truncated>": "value"}, app_module._sanitize_validation_detail({1: "value"}))
        self.assertEqual("NaN", app_module._sanitize_validation_detail(Decimal("NaN")))
        self.assertEqual("NaN", app_module._sanitize_validation_detail(Decimal("sNaN")))
        self.assertEqual("Infinity", app_module._sanitize_validation_detail(Decimal("Infinity")))
        self.assertEqual("-Infinity", app_module._sanitize_validation_detail(Decimal("-Infinity")))
        self.assertEqual("Infinity", app_module._sanitize_validation_detail(Decimal("1e5000")))
        self.assertEqual("-Infinity", app_module._sanitize_validation_detail(Decimal("-1e5000")))
        self.assertEqual(5, app_module._sanitize_validation_detail(Decimal("5")))
        self.assertEqual(1.5, app_module._sanitize_validation_detail(Decimal("1.5")))

        class _BrokenStr(str):
            def encode(self, *args, **kwargs):
                raise RuntimeError("boom in str.encode")

        class _BrokenBytesLen(bytes):
            def __len__(self):
                raise RuntimeError("boom in bytes.__len__")

        class _BrokenBytesSlice(bytes):
            def __getitem__(self, key):
                raise RuntimeError("boom in bytes.__getitem__")

        class _BrokenBytesDecode(bytes):
            def decode(self, *args, **kwargs):
                raise RuntimeError("boom in bytes.decode")

        class _SurrogateBytesDecode(bytes):
            def decode(self, *args, **kwargs):
                return "\ud800"

        class _NanBytesDecode(bytes):
            def decode(self, *args, **kwargs):
                return float("nan")

        class _BrokenBytearraySlice(bytearray):
            def __getitem__(self, key):
                raise RuntimeError("boom in bytearray.__getitem__")

        class _BrokenList(list):
            def __iter__(self):
                raise RuntimeError("boom in list.__iter__")

        class _BrokenTuple(tuple):
            def __iter__(self):
                raise RuntimeError("boom in tuple.__iter__")

        class _BrokenInt(int):
            def __int__(self):
                raise RuntimeError("boom in int.__int__")

        class _BrokenFloat(float):
            def __float__(self):
                raise RuntimeError("boom in float.__float__")

        class _BrokenDecimal(Decimal):
            def as_tuple(self):
                raise RuntimeError("boom in Decimal.as_tuple")

        class _BrokenDecimalInvalidOp(Decimal):
            def as_tuple(self):
                raise decimal.InvalidOperation("boom in Decimal.as_tuple")

        class _BrokenDecimalZeroDiv(Decimal):
            def is_nan(self):
                raise ZeroDivisionError("boom in Decimal.is_nan")

        class _BrokenUpload(StarletteUploadFile):
            @property
            def size(self):
                raise RuntimeError("boom in upload.size")

            @size.setter
            def size(self, val):
                pass

        for bad_sub in (
            _BrokenStr("ok\ud800"),
            _BrokenBytesLen(b"abc"),
            _BrokenBytesSlice(b"a" * (app_module._MAX_VALIDATION_BYTES + 10)),
            _BrokenBytesDecode(b"abc"),
            _SurrogateBytesDecode(b"abc"),
            _NanBytesDecode(b"abc"),
            _BrokenBytearraySlice(b"abc"),
            _BrokenList([1]),
            _BrokenTuple((1,)),
            _BrokenInt(5),
            _BrokenFloat(1.5),
            _BrokenDecimal("1.5"),
            _BrokenDecimalInvalidOp("1.5"),
            _BrokenDecimalZeroDiv("1.5"),
            _BrokenUpload(io.BytesIO(b"x"), filename="a.bin"),
        ):
            with self.subTest(bad_sub=type(bad_sub).__name__):
                out = app_module._sanitize_validation_detail(bad_sub)
                _parse_strict_json(json.dumps(out, ensure_ascii=False, allow_nan=False))
                wrapped = app_module._sanitize_validation_detail(
                    [{"type": "value_error", "loc": ("body",), "msg": "bad", "input": bad_sub}]
                )
                self.assertIsInstance(wrapped[0], dict)
                self.assertEqual("value_error", wrapped[0]["type"])
                _parse_strict_json(json.dumps(wrapped, ensure_ascii=False, allow_nan=False))

    def test_sanitize_keeps_a_container_that_two_errors_share(self):
        shared_list, shared_dict = [1], {"a": 1}
        self.assertEqual([[1], [1]], app_module._sanitize_validation_detail([shared_list, shared_list]))
        self.assertEqual([{"a": 1}, {"a": 1}], app_module._sanitize_validation_detail([shared_dict, shared_dict]))

    def test_sanitize_stops_cyclic_containers_immediately(self):
        one_branch = []
        one_branch.append(one_branch)
        self.assertEqual(["<nested>"], app_module._sanitize_validation_detail(one_branch))

        cyclic_list = []
        cyclic_list.append(cyclic_list)
        cyclic_list.append(cyclic_list)

        cyclic_dict = {}
        cyclic_dict["a"] = cyclic_dict
        cyclic_dict["b"] = cyclic_dict

        # Bound depth during the 2-branch check so unfixed code/mutants fail fast instead of stalling.
        with patch.object(app_module, "_MAX_VALIDATION_DETAIL_DEPTH", 14):
            self.assertEqual(["<nested>", "<nested>"], app_module._sanitize_validation_detail(cyclic_list))
            self.assertEqual(
                {"a": "<nested>", "b": "<nested>"},
                app_module._sanitize_validation_detail(cyclic_dict),
            )

    def test_upload_file_in_validation_error_is_not_read_and_returns_422(self):
        stream = io.BytesIO(b"ab")
        upload = StarletteUploadFile(
            stream,
            filename="bad\ud800.bin",
            size=2,
            headers=Headers({"content-type": "application/octet-stream"}),
        )
        sanitized = app_module._sanitize_validation_detail(upload)
        encoded = json.dumps(sanitized, ensure_ascii=False, allow_nan=False).encode("utf-8")
        decoded = _parse_strict_json(encoded.decode("utf-8"))
        self.assertIsInstance(decoded, dict)
        self.assertEqual("bad\\ud800.bin", decoded["filename"])
        self.assertEqual("application/octet-stream", decoded["content_type"])
        self.assertEqual(2, decoded["size"])
        self.assertNotIn("file", decoded)
        self.assertEqual(0, stream.tell())

        mini = FastAPI()
        mini.add_exception_handler(RequestValidationError, app_module.handle_validation_failure)

        @mini.post("/form-int")
        async def _form_int(count: int = Form(...)):
            return {"count": count}

        client = TestClient(mini, raise_server_exceptions=False)
        resp = client.post(
            "/form-int",
            files={"count": ("sample.bin", b"\xff\xfe\xfd", "application/octet-stream")},
        )
        self.assertEqual(422, resp.status_code, resp.text)
        body = _parse_strict_json(resp.text)
        self.assertIsInstance(body["detail"], list)
        self.assertTrue(body["detail"])

    def test_handler_recovers_from_synthetic_request_validation_error_with_unserializable_ctx(self):
        fake_request = Request({"type": "http", "method": "POST", "path": "/synthetic", "headers": []})
        error = RequestValidationError(
            errors=[
                {
                    "type": "value_error",
                    "loc": ("body", "payload"),
                    "msg": "Bad payload \ud800",
                    "input": {
                        (1, 2): {b"\xff\xfe"},
                        "nan": math.nan,
                        "inf": math.inf,
                        "neg_inf": -math.inf,
                        "buf": bytearray(b"\x80\xff"),
                        "huge": 10 ** 5000,
                        "obj": _UnserializableObject(),
                        "broken": _BrokenStrObject(),
                    },
                    "ctx": {"error": ValueError("bad \ud800"), "raw": memoryview(b"\xff")},
                }
            ]
        )
        response = asyncio.run(app_module.handle_validation_failure(fake_request, error))
        self.assertEqual(422, response.status_code)
        body = _parse_strict_json(response.body.decode("utf-8"))
        self.assertEqual(1, len(body["detail"]))
        entry = body["detail"][0]
        self.assertEqual("value_error", entry["type"])
        self.assertEqual(["body", "payload"], entry["loc"])
        self.assertEqual("NaN", entry["input"]["nan"])
        self.assertEqual("Infinity", entry["input"]["inf"])
        self.assertEqual("-Infinity", entry["input"]["neg_inf"])
        self.assertEqual(r"bad \ud800", entry["ctx"]["error"])

    def test_error_list_past_the_node_budget_still_holds_only_error_objects(self):
        fake_request = Request({"type": "http", "method": "POST", "path": "/synthetic", "headers": []})
        error = RequestValidationError(errors=[
            {"type": "missing", "loc": ("body", index), "msg": "Field required", "input": None}
            for index in range(5000)
        ])
        response = asyncio.run(app_module.handle_validation_failure(fake_request, error))
        detail = _parse_strict_json(response.body.decode("utf-8"))["detail"]
        self.assertLess(len(detail), 5000)
        self.assertTrue(all(isinstance(entry, dict) for entry in detail))
        self.assertEqual("truncated", detail[-1]["type"])

    def test_valid_validation_errors_preserve_exact_fastapi_422_status_and_structure(self):
        class _SampleModel(BaseModel):
            name: str
            count: int = Field(gt=0)
            ratio: float = Field(le=1.0)
            tags: list[str] = Field(default_factory=list)

        default_app = FastAPI()
        custom_app = FastAPI()
        custom_app.add_exception_handler(RequestValidationError, app_module.handle_validation_failure)

        for target in (default_app, custom_app):
            @target.post("/check")
            async def _check(item: _SampleModel):
                return item.model_dump()

        default_client = TestClient(default_app)
        custom_client = TestClient(custom_app)

        payloads = (
            {},
            {"name": "ok", "count": 0, "ratio": 0.5},
            {"name": "ok", "count": "not-an-int", "ratio": 2.5, "tags": [1, 2]},
            {"name": 123, "count": -5, "ratio": -0.25, "tags": "nope"},
            {"name": "ok", "count": 1, "ratio": 0.5, "tags": list(range(300))},
        )
        for payload in payloads:
            with self.subTest(payload=payload):
                expected = default_client.post("/check", json=payload)
                actual = custom_client.post("/check", json=payload)
                self.assertEqual(expected.status_code, actual.status_code)
                self.assertEqual(422, actual.status_code)
                self.assertEqual(expected.json(), actual.json())

        # Direct handler parity on a standard RequestValidationError.
        fake_request = Request({"type": "http", "method": "POST", "path": "/check", "headers": []})
        standard_error = RequestValidationError(
            errors=[{"type": "missing", "loc": ("body", "name"), "msg": "Field required", "input": {"count": 1}}]
        )
        expected_resp = asyncio.run(request_validation_exception_handler(fake_request, standard_error))
        actual_resp = asyncio.run(app_module.handle_validation_failure(fake_request, standard_error))
        self.assertEqual(expected_resp.status_code, actual_resp.status_code)
        self.assertEqual(json.loads(expected_resp.body), json.loads(actual_resp.body))


if __name__ == "__main__":
    unittest.main()
