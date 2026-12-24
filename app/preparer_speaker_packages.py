"""Which Python packages the Preparer lacks for speaker detection.

Only the standard library: the page runs this file with the Python that the Preparer will use.
"""
import importlib.util
import json


def get_missing_speaker_packages():
    """Find the packages without loading them, which takes many seconds."""
    missing = []
    for name in ("pyannote.audio", "intervaltree"):
        try:
            found = importlib.util.find_spec(name)
        except ImportError:  # "pyannote" itself is missing.
            found = None
        if found is None:
            missing.append(name)
    return missing


if __name__ == "__main__":
    print(json.dumps(get_missing_speaker_packages()))
