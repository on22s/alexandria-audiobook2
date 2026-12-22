"""Reset the lines that a replaced voice spoke, for programs that write voice_config.json (#3674).

The routes do this in `routers.voices._apply_book_voice_update`.
"""
import os
from contextlib import contextmanager

from project import ProjectManager
from review_startup import get_safe_error
from take_retention import admit_take_history_edit
from utils import file_lock


@contextmanager
def lock_book_lines(root):
    """Hold the lines of a book: after its book lock, before the lock of its voice file.

    -> a manager of its own, so the thread lock that guards a shared one is not needed.
    """
    manager = ProjectManager(root, create_audio_dir=False)
    with admit_take_history_edit(root), file_lock(manager.chunks_path):
        yield manager


def reset_replaced_voice_lines_locked(manager, before, after):
    """Reset every line whose voice differs between two voice maps.

    The caller holds `lock_book_lines` until `after` is saved. Lines or cards that cannot be
    read reset nothing and print a warning: the program keeps the voices it made, and a damaged
    line list stays as it is, so that the user can still restore it.
    """
    # A new voice never differs only in its text. A failed preview stores new text beside the old voice.
    spoken = dict(after)
    for name, voice in after.items():
        if isinstance(voice, dict):
            spoken[name] = {**voice, "ref_text": (before.get(name) or {}).get("ref_text")}
    try:
        rows = manager._get_saved_chunk_rows_locked() if os.path.lexists(manager.chunks_path) else []
        reset = manager._apply_voice_timeline_audio_invalidation_locked(before, spoken, chunks=rows)
    except (FileNotFoundError, PermissionError, TypeError, ValueError) as error:
        print(f"WARNING: The rendered lines could not be checked: {get_safe_error(error)}. "
              "Render the lines of every changed voice again.")
        return
    if reset:
        print(f"{len(reset)} lines have a new voice. Render them again.")
