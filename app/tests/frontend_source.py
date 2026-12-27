"""Read classic scripts in page order. Use joined text only for source checks."""

import atexit
from functools import lru_cache
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

STATIC = Path(__file__).resolve().parent.parent / 'static'
HELPER = Path(__file__).with_suffix('.cjs')


@lru_cache(maxsize=4)
def _get_part_names(html):
    # Cache the parse by content so a test can mutate a page in place.
    result = subprocess.run(['node', str(HELPER)], input=html, encoding='utf-8',
                            capture_output=True, timeout=30)
    if result.returncode:
        raise ValueError(result.stderr)
    return tuple(json.loads(result.stdout))


def read_core_source(static=STATIC):
    names = _get_part_names((static / 'index.html').read_text(encoding='utf-8'))
    parts = []
    for name in names:
        source = (static / 'js' / name).read_bytes().decode('utf-8')
        if not source.strip():
            raise ValueError(f'Empty core script {name}')
        parts.append(source)
    return ''.join(parts)


def build_frontend_js_dir(static=STATIC):
    """Give path-based tests a private joined app-core.js and its real siblings."""
    source = read_core_source(static)
    folder = tempfile.TemporaryDirectory(prefix='frontend-')
    atexit.register(folder.cleanup)
    target = Path(folder.name) / 'static' / 'js'
    shutil.copytree(static / 'js', target)
    (target / 'app-core.js').write_bytes(source.encode('utf-8'))
    return target


def extract_section(source, start, end, offset=0):
    """Include the start marker, exclude the next end marker, never slice to -1."""
    if not all(isinstance(marker, str) and marker for marker in (start, end)) or offset < 0:
        raise ValueError('Invalid section markers or offset')
    first = source.index(start, offset)
    return source[first:source.index(end, first + len(start))]
