"""One admitted, book-fenced path to the shared character alias registry.

The native alias editor and an applied speaker-label review both write the same
registry. They share task admission and the protected-merge write policy so a
snapshot captured under one alias map cannot be published under another, and
UNKNOWN can never be folded into a named speaker by a registry write.
"""
from json_depth import SCRIPT_MAX_JSON_DEPTH
import contextlib
import hashlib
from pathlib import Path

from fastapi import HTTPException

import core
from book_state_transaction import ensure_book_state
from script_selection_binding import _read_selection_state, is_script_selection_pending
from speech_numbers import get_script_text
from json_metadata import safe_load_json
from utils import atomic_json_write, file_lock

ALIAS_TASK = 'speaker_review'


def get_nickname_book_key(root, script_path, entries):
    """Bind local evidence to the book, even when two uploads share a filename.

    Saved copies retain the book id. Review can change speaker labels and
    split or join rows, so fingerprint the words without the row boundaries.
    """
    if Path(script_path).parent == Path(core.SCRIPTS_DIR):
        book_id = core._get_saved_book_id(Path(script_path).stem)
    else:
        state = _read_selection_state(root, required=False)
        if is_script_selection_pending(state):
            return None
        book_id = core.get_active_book_id(state=state)
    text = ' '.join(get_script_text(entries).split())
    return hashlib.sha256(f'{book_id or ""}\0{text}'.encode()).hexdigest()


def get_alias_reasons_path(path):
    return Path(path).with_suffix('.reasons.json')


def get_alias_reasons(path, aliases, *, raise_on_recursion=False):
    """The shared registry lock also protects its private companion."""
    saved = safe_load_json(get_alias_reasons_path(path), max_depth=SCRIPT_MAX_JSON_DEPTH, default={}, raise_on_recursion=raise_on_recursion)
    return {variant: row for variant, row in saved.items()
            if isinstance(row, dict) and variant in aliases and row.get('canonical') == aliases[variant]
            and isinstance(row.get('evidence'), str) and row['evidence']}


def save_alias_reasons(path, aliases, *, book_key=None, discoveries=None):
    """Keep reasons for unchanged pairs only. Caller holds book and registry locks."""
    companion = get_alias_reasons_path(path)
    if not discoveries and not companion.exists():
        return
    reasons = get_alias_reasons(path, aliases, raise_on_recursion=True)
    if book_key:
        for variant, evidence in (discoveries or {}).items():
            reasons[variant] = {'book': book_key, 'canonical': aliases[variant], 'evidence': evidence}
    atomic_json_write(reasons, companion, allow_nonatomic_fallback=False)


@contextlib.contextmanager
def alias_task_lease(root):
    """Reserve the applied-alias slot, excluding running model tasks.

    Task/GPU admission comes before book and file locks, matching generation
    and applied-review order: a lease holder never waits on locks that a task
    claim takes in the opposite order. Fail closed with 409 while tasks run.
    """
    with core._gpu_lock:
        busy = [name for name in core.LLM_TASKS if core.is_task_running(name)]
        if busy:
            raise HTTPException(status_code=409, detail='Wait for model tasks to finish before changing aliases')
        try:
            lease = core.acquire_task_lease(root, ALIAS_TASK, core.LLM_TASKS)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail='Another app worker owns a model task; wait before changing aliases') from exc
    with contextlib.closing(lease):
        yield


@contextlib.contextmanager
def alias_registry_admission(root):
    """The full alias-editor admission: task lease plus book/file fences.

    Book state and the script/voice/chunk file locks match the applied-review
    path. Startup-recovery's idle scan is deliberately not repeated here: this
    path already holds its own lease, so that check would refuse its own claim.
    """
    with alias_task_lease(root):
        try:
            with ensure_book_state(root, timeout=0, recover=False), contextlib.ExitStack() as locks:
                for name in ('annotated_script.json', 'voice_config.json', 'chunks.json'):
                    locks.enter_context(file_lock(str(Path(root) / name), timeout=0))
                yield
        except TimeoutError as exc:
            raise HTTPException(status_code=409, detail='The book or alias registry is busy; retry shortly.') from exc
        except ValueError as exc:
            if 'recovery is required' in str(exc).lower():
                raise HTTPException(status_code=409, detail=(
                    'Book recovery is required before changing aliases; '
                    'complete recovery and retry. The registry was preserved.')) from exc
            raise


def get_book_alias_registry(roster, book_number, *, speakers, mentions=()):
    """Resolve scoped edges read-only. Never copy the series into the shared file."""
    from fitts_series_cast import get_book_cast_view
    from speaker_identity import get_saveable_alias_graph

    view = get_book_cast_view(roster, book_number, speakers=speakers, mentions=mentions)
    return get_saveable_alias_graph(view['aliases'])
