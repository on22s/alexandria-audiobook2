"""Pinned export readers that allow Windows publication without reopening paths."""
import asyncio
import os
import stat
from secrets import token_hex
from fastapi.responses import FileResponse, JSONResponse
from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import MalformedRangeHeader, PlainTextResponse, RangeNotSatisfiable
from upload_operation import await_upload_operation
from export_file_io import open_export_reader
from book_placeholder import is_book_placeholder_stream

SWITCH_IN_PROGRESS = 'A book switch is in progress. Wait a moment and download again.'


class ExportFileResponse(FileResponse):
    """Keep Starlette's HEAD/range dispatch, but serve one delete-shared descriptor."""

    def __init__(self, *args, stream=None, **kwargs):
        self._pinned_stream = stream
        super().__init__(*args, **kwargs)

    async def _io(self, operation, *args):
        result, cancellation = await await_upload_operation(asyncio.to_thread(operation, *args))
        if cancellation is not None:
            raise cancellation
        return result

    async def __call__(self, scope, receive, send):
        if self._pinned_stream is not None:
            self.stream, cancellation = self._pinned_stream, None
        else:
            self.stream, cancellation = await await_upload_operation(asyncio.to_thread(open_export_reader, self.path))
        try:
            if cancellation is not None:
                raise cancellation
            self.stat_result = await self._io(os.fstat, self.stream.fileno())
            if not stat.S_ISREG(self.stat_result.st_mode):
                raise RuntimeError('Export download requires a regular file')
            # The descriptor being served, not the name (#1660): a switch
            # creating or removing this export leaves a placeholder there.
            if await self._io(is_book_placeholder_stream, self.stream, self.stat_result.st_size):
                return await JSONResponse({'detail': SWITCH_IN_PROGRESS}, status_code=409)(
                    scope, receive, send)
            self.set_stat_headers(self.stat_result)
            # Dispatch ranges directly on the pinned descriptor instead of
            # calling FileResponse.__call__: Starlette 1.11+ opens self.path
            # again and changed its private _handle_* signatures.
            scope_type = scope['type']
            method = scope.get('method', 'GET').upper()
            send_header_only = scope_type == 'http' and method == 'HEAD'
            headers = Headers(scope=scope)
            http_range = headers.get('range')
            http_if_range = headers.get('if-range')
            if (self.status_code != 200 or http_range is None
                    or (scope_type == 'http' and method not in ('GET', 'HEAD'))
                    or (http_if_range is not None and not self._should_use_range(http_if_range))):
                await self._send_simple(send, send_header_only)
            else:
                try:
                    ranges = self._parse_range_header(http_range, self.stat_result.st_size)
                except MalformedRangeHeader as exc:
                    return await PlainTextResponse(exc.content, status_code=400)(scope, receive, send)
                except RangeNotSatisfiable as exc:
                    return await PlainTextResponse(
                        status_code=416,
                        headers={'Content-Range': f'bytes */{exc.max_size}'},
                    )(scope, receive, send)
                if not ranges:
                    await self._send_simple(send, send_header_only)
                elif len(ranges) == 1:
                    start, end = ranges[0]
                    await self._send_single_range(
                        send, start, end, self.stat_result.st_size, send_header_only)
                else:
                    await self._send_multiple_ranges(
                        send, ranges, self.stat_result.st_size, send_header_only)
            if self.background is not None:
                await self.background()
        finally:
            await self._io(self.stream.close)

    async def _send_range(self, send, start, end):
        await self._io(self.stream.seek, start)
        while start < end:
            block = await self._io(self.stream.read, min(self.chunk_size, end - start))
            if not block:
                raise OSError('Pinned export was truncated during download')
            start += len(block)
            await send({'type':'http.response.body', 'body':block, 'more_body':True})

    async def _send_simple(self, send, send_header_only):
        await send({'type':'http.response.start', 'status':self.status_code, 'headers':self.raw_headers})
        if not send_header_only:
            if self.stat_result is None:
                raise RuntimeError('Export download requires a stat result')
            await self._send_range(send, 0, self.stat_result.st_size)
        await send({'type':'http.response.body', 'body':b'', 'more_body':False})

    async def _send_single_range(self, send, start, end, file_size, send_header_only):
        headers = MutableHeaders(raw=list(self.raw_headers))
        headers['content-range'] = f'bytes {start}-{end - 1}/{file_size}'
        headers['content-length'] = str(end - start)
        await send({'type':'http.response.start', 'status':206, 'headers':headers.raw})
        if not send_header_only:
            await self._send_range(send, start, end)
        await send({'type':'http.response.body', 'body':b'', 'more_body':False})

    async def _send_multiple_ranges(self, send, ranges, file_size, send_header_only):
        boundary = token_hex(13)
        def make_header(start, end):
            return (f'--{boundary}\r\nContent-Type: {self.headers["content-type"]}\r\n'
                    f'Content-Range: bytes {start}-{end - 1}/{file_size}\r\n\r\n').encode('latin-1')
        closing = f'--{boundary}--'.encode('latin-1')
        size = sum(len(make_header(start, end)) + end - start + 2 for start, end in ranges) + len(closing)
        headers = MutableHeaders(raw=list(self.raw_headers))
        headers['content-type'] = f'multipart/byteranges; boundary={boundary}'
        headers['content-length'] = str(size)
        await send({'type':'http.response.start', 'status':206, 'headers':headers.raw})
        if send_header_only:
            await send({'type':'http.response.body', 'body':b'', 'more_body':False})
            return
        for start, end in ranges:
            await send({'type':'http.response.body', 'body':make_header(start, end), 'more_body':True})
            await self._send_range(send, start, end)
            await send({'type':'http.response.body', 'body':b'\r\n', 'more_body':True})
        await send({'type':'http.response.body', 'body':closing, 'more_body':False})
