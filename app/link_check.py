"""Whether a path is a link to another place. Importing this changes nothing else (#3807)."""
import os
import stat

# Windows sets this bit in the tag of a reparse point that names another path:
# a symlink, a junction or a mounted volume. A OneDrive folder can have a
# reparse point too. Its tag has no such bit, because it is a real folder.
_NAME_SURROGATE_TAG_BIT = 0x20000000


def is_link_or_junction(path):
    """Like `os.path.islink()`, but also true for a Windows junction.

    `os.path.islink()` and `Path.is_symlink()` call a junction a real folder.
    Ask this before a folder is deleted, moved or written into.
    """
    try:
        info = os.lstat(path)
    except (OSError, ValueError):
        return False
    return bool(stat.S_ISLNK(info.st_mode)
                or getattr(info, 'st_reparse_tag', 0) & _NAME_SURROGATE_TAG_BIT)
