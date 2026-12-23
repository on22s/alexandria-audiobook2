"""The oldest Python that this version of the app is tested on.

The app still starts on an older one. This file and the start of app.py must run
there too, because they tell its user what to do. So this file imports only sys.
"""
import sys

OLDEST_PYTHON = (3, 12)
README_STEPS = "https://github.com/on22s/alexandria-audiobook2#windows-without-pinokio-move-to-python-314"


def get_unsupported_python():
    """Return this Python and the oldest supported one, or None if this one is supported."""
    if sys.version_info[:2] >= OLDEST_PYTHON:
        return None
    return {"version": "%d.%d" % sys.version_info[:2], "oldest": "%d.%d" % OLDEST_PYTHON}


def get_unsupported_python_notice():
    """Return the text for the log, or None. The app does not know who installed it, so it names both ways."""
    unsupported = get_unsupported_python()
    return unsupported and """
NOTICE: Alexandria runs on Python {version} here, which is no longer tested or supported.
The app still starts, but a later version will need Python {oldest} or newer.
- With Pinokio: stop the app, then click Update. If this notice comes back, the log of the update says why.
- With your own environment: follow the steps on {steps}
Your books, voices and settings stay as they are.
""".format(steps=README_STEPS, **unsupported)
