"""The oldest Python that this version of the app is tested on.

The app still starts on an older one. This file and the start of app.py must run
there too, because they tell its user what to do. So this file imports only sys.
"""
import sys

OLDEST_PYTHON = (3, 12)
# Up to and including this day, every new version must start on 3.10 and 3.11: no refusal
# here or in app.py, no newer syntax. Issue #3923 says what comes after. Only the owner moves it.
LAST_DAY_OF_OLDER_PYTHON = "2027-02-28"
README_STEPS = "https://github.com/on22s/alexandria-audiobook2#windows-without-pinokio-move-to-python-314"


def get_unsupported_python():
    """Return this Python, the oldest supported one and the last day without it, or None if this one is supported."""
    if sys.version_info[:2] >= OLDEST_PYTHON:
        return None
    return {"version": "%d.%d" % sys.version_info[:2], "oldest": "%d.%d" % OLDEST_PYTHON,
            "last_day": LAST_DAY_OF_OLDER_PYTHON}


def get_unsupported_python_notice():
    """Return the text for the log, or None. The app does not know who installed it, so it names both ways."""
    unsupported = get_unsupported_python()
    return unsupported and """
NOTICE: Alexandria runs on Python {version} here, which is no longer tested or supported.
The version that you have now keeps starting. Only an update after {last_day} may need Python {oldest} or newer.
- With Pinokio: stop the app, then click Update. If this notice comes back, the log of the update says why.
- With your own environment: follow the steps on {steps}
Your books, voices and settings stay as they are.
""".format(steps=README_STEPS, **unsupported)
