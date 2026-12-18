"""Scratch-only pytest conftest for tools/hyp_fuzz/run.sh.

run.sh copies this file to ``app/conftest.py`` in a throwaway copy of the
repository. It is never installed in the repository's own test settings: the
unit suite keeps ``tests/hypothesis_profile.py`` (derandomized, no database).

It registers two profiles before any test module is imported, so ``@given``
captures them at decoration time:

* ``fuzz``: an example database at ``AA2_HYPFUZZ_DB`` and ``derandomize=False``.
  HypoFuzz needs both: it exits at once without a database.
* ``replay``: the same database, with only the explicit, reuse and shrink
  phases. Nothing new is generated, so a replay shows exactly the failures the
  fuzz run saved, shrunk and reproducible.

In replay mode it also records the arguments of each failing final example
(the one Hypothesis reruns to report) to ``AA2_HYPFUZZ_RECORD``, so run.sh can
call the same test with the same example under ``app/env``.

In fuzz mode, when ``AA2_HYPFUZZ_RAN`` is set, each worker process writes one
empty marker file per test the first time that test runs an example. run.sh
counts them, so a run that never executed an example cannot pass as clean.
"""
import functools
import hashlib
import json
import os
import pickle
import pprint
import traceback
from pathlib import Path

import pytest
from hypothesis import HealthCheck, Phase, settings
from hypothesis.control import current_build_context
from hypothesis.database import DirectoryBasedExampleDatabase

_DATABASE = DirectoryBasedExampleDatabase(os.environ["AA2_HYPFUZZ_DB"])
_COMMON = dict(
    database=_DATABASE,
    derandomize=False,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.differing_executors],
)
settings.register_profile("fuzz", **_COMMON)
settings.register_profile(
    "replay", phases=(Phase.explicit, Phase.reuse, Phase.shrink), **_COMMON)

_RECORD = os.environ.get("AA2_HYPFUZZ_RECORD")
_RAN = os.environ.get("AA2_HYPFUZZ_RAN")
_UNRECOVERABLE = (KeyboardInterrupt, SystemExit, GeneratorExit)
# What pickle.dumps raises for values it cannot save. Anything else propagates.
_PICKLE_ERRORS = (pickle.PicklingError, TypeError, AttributeError, ValueError, RecursionError)


def _is_final_example():
    context = current_build_context()
    # is_final is set while Hypothesis reruns the shrunk example to report it.
    # Fail loudly if a version bump renames it rather than record every call.
    return context.is_final


def _save_failure(nodeid, kwargs, error):
    record_dir = Path(_RECORD)
    record_dir.mkdir(parents=True, exist_ok=True)
    index = len(list(record_dir.glob("*.json")))
    entry = {
        "nodeid": nodeid,
        "example_repr": pprint.pformat(kwargs, width=100),
        "error_type": type(error).__name__,
        "error": "".join(traceback.format_exception_only(type(error), error))[-4000:],
        "pickle": None,
        "pickle_error": None,
    }
    try:
        payload = pickle.dumps(kwargs, protocol=4)
    except _PICKLE_ERRORS as pickle_error:
        entry["pickle_error"] = f"{type(pickle_error).__name__}: {pickle_error}"
    else:
        pickle_path = record_dir / f"{index:04d}.pkl"
        pickle_path.write_bytes(payload)
        entry["pickle"] = pickle_path.name
    (record_dir / f"{index:04d}.json").write_text(
        json.dumps(entry, indent=2, ensure_ascii=False), encoding="utf-8")


def _recording(inner, nodeid):
    # functools.wraps keeps the source and signature that Hypothesis digests for
    # the example-database key (it unwraps both).
    @functools.wraps(inner)
    def recorded(*args, **kwargs):
        if not _is_final_example():
            return inner(*args, **kwargs)
        # Copy before the call: the test may mutate what it was given. The test
        # instance (``self``, passed by keyword) is rebuilt by the app/env check.
        example = {key: value for key, value in kwargs.items() if key != "self"}
        snapshot = pickle.loads(pickle.dumps(example, protocol=4)) if _picklable(example) else example
        try:
            return inner(*args, **kwargs)
        except _UNRECOVERABLE:
            raise
        except BaseException as error:
            _save_failure(nodeid, snapshot, error)
            raise
    return recorded


def _counting(inner, nodeid):
    # Fuzz mode: mark the test as having run an example, once per process.
    # functools.wraps keeps the database key, as in _recording.
    marker = Path(_RAN) / hashlib.sha256(nodeid.encode()).hexdigest()[:24]
    marked = []

    @functools.wraps(inner)
    def counted(*args, **kwargs):
        if not marked:
            marked.append(True)
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.touch()
        return inner(*args, **kwargs)
    return counted


def _picklable(value):
    try:
        pickle.dumps(value, protocol=4)
    except _PICKLE_ERRORS:
        return False
    return True


# tryfirst: HypoFuzz reads ``inner_test`` in pytest_collection_finish; the
# wrapper must be in place before any other plugin looks at the items.
@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(session, config, items):
    if _RAN and not _RECORD:
        for item in items:
            handle = getattr(getattr(item, "obj", None), "hypothesis", None)
            if handle is None or getattr(handle.inner_test, "_aa2_hypfuzz_counted", False):
                continue
            counter = _counting(handle.inner_test, item.nodeid)
            counter._aa2_hypfuzz_counted = True
            handle.inner_test = counter
        return
    if not _RECORD:
        return
    kept, deselected = [], []
    for item in items:
        handle = getattr(getattr(item, "obj", None), "hypothesis", None)
        if handle is None:
            # HypoFuzz fuzzes only Hypothesis tests. Plain tests in the same
            # modules (e.g. test_hypothesis_profile's checks of the CI profile)
            # cannot hold under the replay profile and found nothing new.
            deselected.append(item)
            continue
        kept.append(item)
        if getattr(handle.inner_test, "_aa2_hypfuzz_recorded", False):
            continue
        original = handle.inner_test
        recorder = _recording(original, item.nodeid)
        recorder._aa2_hypfuzz_recorded = True
        # HypoFuzz adds the node id to every test's database key. Hypothesis's
        # pytest plugin adds it only to parametrized tests, so without this a
        # plain pytest replay reads a different key and skips the saved failures.
        recorder._hypothesis_internal_add_digest = item.nodeid.encode()
        handle.inner_test = recorder
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = kept


def _save_outcome(nodeid, when, outcome, longrepr):
    path = Path(_RECORD) / "outcomes.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    line = {"nodeid": nodeid, "when": when, "outcome": outcome,
            "message": str(longrepr)[-4000:] if longrepr else ""}
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(line, ensure_ascii=False) + "\n")


def pytest_runtest_logreport(report):
    if not _RECORD:
        return
    if report.when == "call" or report.outcome != "passed":
        _save_outcome(report.nodeid, report.when, report.outcome, report.longrepr)


def pytest_collectreport(report):
    if _RECORD and report.outcome == "failed":
        _save_outcome(report.nodeid, "collect", "failed", report.longrepr)
