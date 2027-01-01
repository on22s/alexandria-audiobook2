"""Serve current LoRA previews and redirect historical user adapter URLs."""
import asyncio
from contextlib import ExitStack
import os
from urllib.parse import quote

from starlette.datastructures import Headers
from starlette.exceptions import HTTPException
from starlette.responses import RedirectResponse
from starlette.staticfiles import NotModifiedResponse, StaticFiles

from adapter_checkpoint_transaction import is_lora_preview_file_name
from adapter_publication import get_adapter_publication_recovery_command, is_adapter_checkpoint_recovery_pending
from export_download import ExportFileResponse
from export_file_io import open_export_reader
from link_check import is_link_or_junction
from utils import file_lock
from voice_manifest import get_resolved_adapter_path, validate_adapter_name


def _is_preview(parts):
    return len(parts) == 2 and is_lora_preview_file_name(parts[1])


def _preview_not_found():
    # A POST can regenerate the preview at the same URL immediately.
    return HTTPException(status_code=404, headers={'Cache-Control': 'no-store'})


class LoraStaticFiles(StaticFiles):
    """Built-in and user adapters share the same preview publication protocol."""

    def _require_directory(self) -> str | os.PathLike[str]:
        directory = self.directory
        if directory is None:
            raise RuntimeError('Adapter static files require a configured directory.')
        return directory

    def _get_preview_response(self, path, scope):
        from pursena_lora_serving import get_current_lora_preview_signature

        # A swap can start after alias resolution. Admit and open one file
        # under the publication lock, then stream it without holding the lock.
        directory = self._require_directory()
        with file_lock(os.path.join(directory, 'manifest.json')), ExitStack() as files:
            preview = os.path.join(directory, path)
            adapter = os.path.dirname(preview)
            _, info = self.lookup_path(path)
            if (info is None or get_adapter_publication_recovery_command(directory)
                    or is_link_or_junction(adapter) or is_adapter_checkpoint_recovery_pending(adapter)):
                raise _preview_not_found()
            signature = get_current_lora_preview_signature(preview)
            if signature is None:
                raise _preview_not_found()
            stream = files.enter_context(open_export_reader(preview))
            if not os.path.samestat(info, os.fstat(stream.fileno())):
                raise _preview_not_found()

            # A replacement can have the same size and modification time.
            # Only the verified generation can authorize a 304.
            headers = Headers({'etag': f'"{signature.decode("ascii")}"', 'cache-control': 'no-cache'})
            if self.is_not_modified(headers, Headers(scope=scope)):
                return NotModifiedResponse(headers)
            response = ExportFileResponse(preview, headers=headers, stream=stream)
            files.pop_all()  # The response closes the stream, including on disconnect.
            return response

    async def get_response(self, path, scope):
        parts = path.replace(os.sep, '/').split('/')
        if _is_preview(parts) and scope['method'] in ('GET', 'HEAD'):
            try:
                validate_adapter_name(parts[0])
                return await asyncio.to_thread(self._get_preview_response, path, scope)
            except (OSError, ValueError) as error:
                raise _preview_not_found() from error
        return await super().get_response(path, scope)


class AdapterStaticFiles(LoraStaticFiles):
    async def get_response(self, path, scope):
        parts = path.replace(os.sep, '/').split('/')
        try:
            validate_adapter_name(parts[0])
        except ValueError as error:
            raise HTTPException(status_code=404) from error
        try:
            directory = self._require_directory()
            resolved = await asyncio.to_thread(
                get_resolved_adapter_path, os.path.join(directory, parts[0]))
        except ValueError as error:
            if _is_preview(parts):
                raise _preview_not_found() from error
            raise HTTPException(status_code=409, detail=str(error)) from error
        current = os.path.basename(resolved)
        if current != parts[0]:
            relative = '/'.join([current, *parts[1:]])
            url = scope.get('root_path', '').rstrip('/') + '/' + quote(relative, safe='/')
            query = scope.get('query_string', b'').decode('latin-1')
            if query:
                url += '?' + query
            return RedirectResponse(url, status_code=307)
        return await super().get_response(path, scope)
