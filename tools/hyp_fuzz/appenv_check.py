"""Call one recorded failing example under another interpreter (normally app/env).

Usage, from the scratch copy's ``app/`` directory with ``PYTHONPATH=.``::

    python appenv_check.py <record-dir>/0000.json <out.json>

It runs the test's original body (``<test>.hypothesis.inner_test``) once with
the recorded arguments, so the answer does not depend on which examples the
installed Hypothesis version would generate. A unittest method gets its own
``TestCase`` instance and runs through unittest, so ``setUpClass``/``setUp``
and the teardowns run as they do in the suite.

The verdict is ``fails``, ``passes`` or ``not checked`` with the reason.
"""
import importlib
import json
import pickle
import sys
import traceback
import unittest
from pathlib import Path

# A test module that cannot be imported or a test id that does not resolve.
_LOAD_ERRORS = (ImportError, AttributeError, LookupError, RuntimeError, TypeError,
                ValueError, OSError, SyntaxError)
_UNPICKLE_ERRORS = (pickle.UnpicklingError, AttributeError, ImportError, EOFError,
                    TypeError, ValueError, IndexError)


def _resolve(nodeid):
    """'tests/test_x.py::Cls::meth' -> (module, owner class or None, function)."""
    if "[" in nodeid:
        raise LookupError("parametrized test ids are not supported")
    path, *names = nodeid.split("::")
    if not path.endswith(".py") or not names:
        raise LookupError(f"unexpected test id {nodeid!r}")
    module = importlib.import_module(path[:-3].replace("/", "."))
    owner = None
    target = module
    for name in names:
        owner = target if isinstance(target, type) else owner
        target = getattr(target, name)
    return module, owner, target


def _run(owner, function, kwargs):
    """Run the test body once with ``kwargs`` -> unittest.TestResult.

    unittest's own runner handles setUpClass/setUp and the teardowns, and
    collects any error from them or from the body.
    """
    inner = function.hypothesis.inner_test
    if owner is not None and issubclass(owner, unittest.TestCase):
        case = owner(function.__name__)
        setattr(case, function.__name__, lambda: inner(case, **kwargs))
    elif owner is not None:
        case = unittest.FunctionTestCase(lambda: inner(owner(), **kwargs))
    else:
        case = unittest.FunctionTestCase(lambda: inner(**kwargs))
    result = unittest.TestResult()
    unittest.TestSuite([case]).run(result)
    return result


def check(entry_path):
    entry = json.loads(Path(entry_path).read_text(encoding="utf-8"))
    result = {"nodeid": entry["nodeid"], "python": sys.version.split()[0]}
    try:
        import hypothesis
        result["hypothesis"] = hypothesis.__version__
    except ImportError:
        result["hypothesis"] = None
    if not entry.get("pickle"):
        result.update(verdict="not checked",
                      detail=f"example could not be saved: {entry.get('pickle_error')}")
        return result
    try:
        kwargs = pickle.loads((Path(entry_path).parent / entry["pickle"]).read_bytes())
    except _UNPICKLE_ERRORS as error:
        result.update(verdict="not checked", detail=f"example did not load: {error!r}")
        return result
    try:
        _module, owner, function = _resolve(entry["nodeid"])
        if not callable(function.hypothesis.inner_test):
            raise LookupError(f"{entry['nodeid']} has no callable inner_test")
    except _LOAD_ERRORS as error:
        # The call never reached the test body, so this says nothing about it.
        result.update(verdict="not checked", detail="could not load the test: " + "".join(
            traceback.format_exception_only(type(error), error)).strip())
        return result
    outcome = _run(owner, function, kwargs)
    problems = outcome.failures + outcome.errors
    if problems:
        result.update(verdict="fails", detail=problems[-1][1][-2000:].strip())
    elif outcome.skipped:
        result.update(verdict="not checked", detail="skipped: " + outcome.skipped[-1][1])
    else:
        result.update(verdict="passes", detail="")
    return result


def main(argv):
    if len(argv) != 3:
        sys.stderr.write(__doc__)
        return 2
    result = check(argv[1])
    Path(argv[2]).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{result['verdict']}: {result['nodeid']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
