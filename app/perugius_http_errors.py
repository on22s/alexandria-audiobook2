"""Bounded JSON route classes, AppError, and probe response helpers.

Lowest layer of the core.py split (#4261); imports no sibling core modules.
"""
from collections.abc import Mapping
from contextlib import contextmanager
import copy

from fastapi import HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.params import Form
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from starlette.requests import ClientDisconnect

from json_depth import JSONDepthError, SCRIPT_MAX_JSON_DEPTH, STATE_MAX_JSON_DEPTH, check_json_depth

__all__ = [
    "AppError",
    "BoundedJSONRoute",
    "ScriptJSONRoute",
    "get_app_error_with_status",
    "handle_app_error",
    "mark_expected_probe_response",
]


class BoundedJSONRoute(APIRoute):
    """Check the cached request bytes before FastAPI decodes a JSON body.

    Streaming handlers and multipart forms own their reads and size limits.
    Dependencies run after FastAPI has already decoded the request.
    """
    max_depth = STATE_MAX_JSON_DEPTH

    def get_route_handler(self):
        handle = super().get_route_handler()
        if self.body_field is None or isinstance(self.body_field.field_info, Form):
            return handle

        async def handle_json(request):
            try:
                check_json_depth(await request.body(), self.max_depth)
            except JSONDepthError as error:
                self.refuse_deep_body(error)
            except (UnicodeError, ClientDisconnect):
                pass  # Preserve FastAPI's response for invalid byte encodings and a client that left.
            return await handle(request)

        return handle_json

    def refuse_deep_body(self, error):
        raise RequestValidationError([{
            "type": "json_invalid", "loc": ("body",), "msg": str(error), "input": None,
        }]) from error


class ScriptJSONRoute(BoundedJSONRoute):
    max_depth = SCRIPT_MAX_JSON_DEPTH


class AppError(HTTPException):
    """A refusal whose English ``detail`` is byte-identical to the legacy text.

    ``message_key`` (and optional ``message_values``) travel beside ``detail`` so
    the browser can translate the sentence without changing what tests, logs and
    non-browser clients still read. ``data`` carries structured facts the
    browser formats itself, such as the changed Setup settings (#2798); it is
    not a placeholder set. Plain ``HTTPException`` keeps FastAPI's default
    handler, so unconverted raise sites behave exactly as before.
    """

    def __init__(self, status_code, message, *, key, values=None, headers=None, data=None):
        super().__init__(status_code=status_code, detail=message, headers=headers)
        self.message_key = key
        self.message_values = values or {}
        self.data = data or {}


async def handle_app_error(_request, exc: AppError):
    body = {"detail": exc.detail, "message_key": exc.message_key}
    if exc.message_values:
        body["message_values"] = exc.message_values
    if exc.data:
        body["data"] = exc.data
    return JSONResponse(status_code=exc.status_code, content=body, headers=exc.headers)


def get_app_error_with_status(exc: AppError, status_code: int) -> AppError:
    """Return a copy of an AppError with a new HTTP status code and all metadata intact."""
    headers = dict(exc.headers) if isinstance(exc.headers, Mapping) and exc.headers else None
    return AppError(
        status_code,
        copy.deepcopy(exc.detail),
        key=exc.message_key,
        values=copy.deepcopy(exc.message_values) if exc.message_values else None,
        headers=headers,
        data=copy.deepcopy(exc.data) if exc.data else None,
    )


@contextmanager
def mark_expected_probe_response(*, expected: bool = True):
    """Keep an empty probe's HTTP response without treating it as a diagnostic failure."""
    try:
        yield
    except HTTPException as error:
        if expected:
            vars(error)['expected_probe_response'] = True
        raise
