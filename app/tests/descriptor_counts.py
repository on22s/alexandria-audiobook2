"""Count the descriptors that a call leaves open, in a process of its own (#4574).

/proc/self/fd lists every descriptor of the process. In the suite's own process
a native library that another test loaded can open a socket at any moment, so a
count there can change while the code under test leaks nothing.
"""
import gc
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys

from tests.lock_watch import HANG_SECONDS


def get_descriptor_counts(steps, *args):
    """Run each step(*args) twice in one new process. -> the count before the second runs and after each."""
    names = [f"{step.__module__}:{step.__name__}" for step in steps]
    result = subprocess.run(
        [sys.executable, "-m", __name__, json.dumps(names), *map(str, args)],
        cwd=Path(__file__).resolve().parent.parent, capture_output=True, text=True, timeout=HANG_SECONDS)
    if result.returncode:
        raise AssertionError(f"the descriptor count did not finish:\n{result.stderr}")
    return json.loads(result.stdout.splitlines()[-1])


def _count_descriptors():
    gc.collect()
    return len(os.listdir("/proc/self/fd"))


def main(names, *args):
    steps = []
    for name in json.loads(names):
        module, _, function = name.partition(":")
        steps.append(getattr(importlib.import_module(module), function))
    # The first run also loads modules, and a library may keep a descriptor for
    # good (soundfile does on Python 3.14). A leak in the step shows every time.
    for step in steps:
        step(*args)
    counts = [_count_descriptors()]
    for step in steps:
        step(*args)
        counts.append(_count_descriptors())
    print(json.dumps(counts))


if __name__ == "__main__":
    main(*sys.argv[1:])
