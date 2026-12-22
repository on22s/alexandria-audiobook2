"""Reset the lines that a replaced voice spoke, for programs that write voice_config.json (#3674).

The routes do this in `routers.voices._apply_book_voice_update`.
"""
from contextlib import ExitStack, contextmanager
import json
import os

from project import ProjectManager
from review_startup import get_safe_error
from take_retention import admit_take_history_edit
from tts import _resolve_asset_path, voice_category
from utils import file_lock
from voice_candidates import USED_BY_CATEGORY, get_voice_identity
from voice_manifest import get_resolved_adapter_path


class _BookLines(ProjectManager):
    """The lines of one book, for a caller that holds them. It compares what a line sounds like."""
    def __init__(self, root):
        super().__init__(root, create_audio_dir=False)
        self.lock_error = None  # why the lines could not be locked
        self._adapters = {}
        self._busy_folders = set()

    def get_chunk_voice_inputs(self, voices, chunk, index):
        """-> the sound of the voice that speaks the line, then the sounds of an ensemble's members.

        The fields come from the renderer's own reader. A program can move a line to another card,
        or store a card in another form, with no change to what the listener hears."""
        root, *members = [self._get_sound(voice) for voice in super().get_chunk_voice_inputs(voices, chunk, index).values()]
        root.pop("members", None)  # their names; what they sound like follows
        return [root, *sorted(members, key=lambda sound: repr(sorted(sound.items())))]

    def _get_sound(self, voice):
        kind = voice_category(voice)
        used = {field: value for field, value in voice.items()
                if value is not None and USED_BY_CATEGORY.get(field, kind) == kind}
        if used.get("adapter_path"):
            used["adapter_path"] = self._get_adapter(used["adapter_path"])
            used.pop("adapter_id", None)  # a label; the renderer loads the path
        return get_voice_identity({"voice": "Ryan", **used, "type": kind})  # Ryan speaks for a preset without a name

    def _get_adapter(self, path):
        """The folder that the renderer loads. A renamed adapter keeps its old name in saved voices."""
        if path not in self._adapters:
            folder = os.path.dirname(path)
            self._adapters[path] = path
            if folder not in self._busy_folders:
                try:
                    self._adapters[path] = get_resolved_adapter_path(path if os.path.isabs(path) else _resolve_asset_path(path))
                except TimeoutError:  # one wait for the folder, not one for each of its adapters
                    self._busy_folders.add(folder)
                except (OSError, ValueError):  # a rename was interrupted: compare the names as they are
                    pass
        return self._adapters[path]


@contextmanager
def lock_book_lines(root):
    """Hold the lines of a book: after its book lock, before the lock of its voice file.

    -> a manager of its own, so the thread lock that guards a shared one is not needed.
    Lines that are busy or cannot be locked do not stop the program. It keeps the voices it made,
    and `reset_replaced_voice_lines_locked` prints the warning.
    """
    lines = _BookLines(root)
    with ExitStack() as locks:
        try:
            locks.enter_context(admit_take_history_edit(root))
            locks.enter_context(file_lock(lines.chunks_path))
        except (OSError, ValueError) as error:  # ValueError: damaged history settings or book journal
            lines.lock_error = error
        yield lines


def reset_replaced_voice_lines_locked(lines, before, after):
    """Reset every line that sounds different with the voices `after` than with `before`.

    The caller holds `lock_book_lines` until `after` is saved. Lines or cards that cannot be
    read reset nothing and print a warning: the program keeps the voices it made, and a damaged
    line list stays as it is, so that the user can still restore it.
    """
    json.dumps(after, ensure_ascii=False).encode("utf-8")  # raises for voices that the caller cannot save
    error, reset = lines.lock_error, []
    if error is None:
        try:
            rows = lines._get_saved_chunk_rows_locked() if os.path.lexists(lines.chunks_path) else []
            reset = lines._apply_voice_timeline_audio_invalidation_locked(before, after, chunks=rows)
        except (AttributeError, FileNotFoundError, PermissionError, TypeError, ValueError) as unreadable:
            error = unreadable
    if error is not None:
        print(f"WARNING: The rendered lines could not be checked: {get_safe_error(error)}. "
              "Render the lines of every changed voice again.")
    elif reset:
        print(f"{len(reset)} lines have a new voice. Render them again.")
