"""Run the unit suite with the dependency visibility provided by CI.

CI installs CPU Torch and all requirements, including PEFT/Transformers, so
structural adapter tests use real config and tensor parsers. Explicit import
blocking remains available to exercise missing-dependency failure paths.
Keep BLOCKED_MODULES aligned with .github/workflows/tests.yml.
"""

from collections.abc import Iterable
import os
import sys
import time

from skip_registry import get_shard_verdict
from unit_test_sharding import get_test_module_key
from utils import atomic_json_write

# CI now installs every ML import required for CPU structural checks.
BLOCKED_MODULES: tuple[str, ...] = ()

class _BlockedImportFinder:
    """Raise ImportError for BLOCKED_MODULES and anything under them."""

    def __init__(self, blocked):
        self._blocked = tuple(blocked)

    def find_spec(self, fullname, path=None, target=None):
        root = fullname.split(".", 1)[0]
        if root in self._blocked:
            raise ImportError(
                f"No module named {fullname!r} (blocked: CI installs without "
                f"{', '.join(self._blocked)})")
        return None  # not ours; let the normal finders handle it


def block_ml_imports(blocked: Iterable[str] = BLOCKED_MODULES):
    """Apply the current policy with one finder. Drop already-imported modules so a module
    imported before this call cannot mask the block."""
    blocked = tuple(dict.fromkeys(blocked))
    finders = [finder for finder in sys.meta_path if isinstance(finder, _BlockedImportFinder)]
    finder = finders[0] if finders else _BlockedImportFinder(blocked)
    finder._blocked = blocked
    sys.meta_path[:] = [item for item in sys.meta_path if not isinstance(item, _BlockedImportFinder)]
    for name in list(sys.modules):
        if name.split(".", 1)[0] in blocked:
            del sys.modules[name]
    if blocked:
        sys.meta_path.insert(0, finder)


def pop_shard_option(argv, option="--shard"):
    """Remove an I/N option from argv and return (rest, spec or None)."""
    rest, spec, position = [], None, 0
    while position < len(argv):
        if argv[position] == option:
            if position + 1 >= len(argv):
                raise SystemExit(f"{option} needs a value like 2/3")
            spec = argv[position + 1]
            position += 2
        elif argv[position].startswith(option + "="):
            spec = argv[position].split("=", 1)[1]
            position += 1
        else:
            rest.append(argv[position])
            position += 1
    return rest, spec


def import_unpinned_test_modules(check_module):
    """Import what discovery would, in its order, except the full checkout pins.

    Discovery imported every test module before it ran one, and tests rely on
    that order. Some modules put app/experiments first on sys.path while they
    load, and a few module names exist in both folders. A worker that imported
    only its own modules resolved those names differently.

    check_module(name) runs after each import, so a runtime read while a module
    loads is reported with the name of that module.
    """
    import importlib
    from pathlib import Path
    from unit_test_sharding import FULL_CHECKOUT_MODULES

    tests = Path(__file__).resolve().parent / "tests"
    for name in sorted(path.name for path in tests.glob("test_*.py")):
        module = name[:-3]
        if module in FULL_CHECKOUT_MODULES:
            continue
        # A failed import may have no tests in the inventory. Never lose it
        # or retry it under a different sys.path when unittest loads the list.
        try:
            importlib.import_module("tests." + module)
        finally:
            check_module(module)


def main(argv=None):
    """Run unittest with the same import exclusions as CI.

    Usage: python -m ci_env discover -s . -p "test_*.py" [--shard I/N [--worker J/W]]

    With --shard, only that shard's test MODULES run (see unit_test_sharding.py);
    without it the behaviour is exactly the plain unittest run.
    """
    import unittest

    # ONNX Runtime 1.32 starts a telemetry uploader when a test module imports it. A few
    # seconds later that thread opens sockets and event descriptors, and a test that
    # counts /proc/self/fd across that moment fails. Opt out before any test loads.
    # Test children inherit the variable.
    os.environ["ORT_DISABLE_TELEMETRY"] = "1"

    argv = list(sys.argv[1:] if argv is None else argv)
    sentinel = None
    if "--runtime-audit" in argv:
        from pathlib import Path
        from ci_sparse import guard_worker
        position = argv.index("--runtime-audit")
        sentinel = Path(argv[position + 1]).resolve()
        del argv[position:position + 2]
        observe = "--observe-runtime" in argv
        if observe:
            argv.remove("--observe-runtime")
        guard_worker(sentinel, observe=observe)

    def check_runtime_reads(module):
        if sentinel is not None and sentinel.stat().st_size:
            raise AssertionError(f"Runtime access outside the full checkout pin set in {module or 'imports'}: {sentinel}")

    receipt_path = None
    if "--test-report" in argv:
        position = argv.index("--test-report")
        if position + 1 >= len(argv):
            raise SystemExit("--test-report needs a path")
        receipt_path = argv[position + 1]
        del argv[position:position + 2]
    test_ids = []
    result_holder = [None]
    completed = 0
    active_test = None
    module_seconds = {}
    clock = time.monotonic
    started = clock()
    last_published = 0.0

    def publish(*, complete=False, status=None, force=False):
        nonlocal last_published
        if receipt_path is None or (not force and clock() - last_published < 5):
            return
        result = result_holder[0]
        successful = result is not None and result.wasSuccessful()
        skipped = list(result.skipped) if result else []
        skip_ids = [test.id() for test, _reason in skipped]
        skip_reasons = {test.id(): str(reason) for test, reason in skipped}
        if status is None:
            status = 'running'
            if complete:
                verdict = get_shard_verdict(
                    complete=True,
                    tests_ran=result.testsRun if result else 0,
                    exit_code=0 if successful else 1,
                    failures=len(result.failures) if result else 0,
                    errors=len(result.errors) if result else 0,
                    unexpected_successes=len(result.unexpectedSuccesses) if result else 0,
                    skips=len(skipped), skip_ids=skip_ids, skip_reasons=skip_reasons)
                status = 'passed' if verdict['passed'] else 'failed'
        payload = {
            'schema_version': 1,
            'shard': shard,
            **({'worker': worker} if worker is not None else {}),
            'status': status,
            'complete': complete,
            'tests_ran': result.testsRun if result else 0,
            'tests_completed': completed,
            'test_ids': test_ids,
            'failures': len(result.failures) if result else 0,
            'errors': len(result.errors) if result else 0,
            'skips': len(result.skipped) if result else 0,
            'expected_failures': len(result.expectedFailures) if result else 0,
            'unexpected_successes': len(result.unexpectedSuccesses) if result else 0,
            'failure_ids': [test.id() for test, _ in result.failures] if result else [],
            'error_ids': [test.id() for test, _ in result.errors] if result else [],
            'skip_ids': skip_ids,
            'skip_reasons': skip_reasons,
            'active_test': active_test,
            'module_duration_seconds': {module: round(seconds, 3)
                                        for module, seconds in module_seconds.items()},
            'duration_seconds': round(clock() - started, 3),
        }
        atomic_json_write(payload, str(receipt_path), allow_nonatomic_fallback=False)
        last_published = clock()

    class RecordedResult(unittest.TextTestResult):
        last_module = None

        def __init__(self, *arguments, **kwargs):
            super().__init__(*arguments, **kwargs)
            result_holder[0] = self

        def startTest(self, test):
            nonlocal active_test
            if sentinel is not None:
                module = get_test_module_key(test)
                if module != self.last_module:
                    check_runtime_reads(self.last_module)
                    self.last_module = module
            test_ids.append(test.id())
            super().startTest(test)
            active_test = test.id()
            publish(force=len(test_ids) == 1)
            if receipt_path is not None:
                self.test_started = clock()

        def stopTest(self, test):
            nonlocal completed, active_test
            if receipt_path is not None:
                elapsed = clock() - self.test_started
                module = get_test_module_key(test)
                module_seconds[module] = module_seconds.get(module, 0.0) + elapsed
            super().stopTest(test)
            completed += 1
            active_test = None
            publish()

    class RecordedRunner(unittest.TextTestRunner):
        def __init__(self, **kwargs):
            super().__init__(resultclass=RecordedResult, **kwargs)
    argv, shard = pop_shard_option(argv)
    argv, worker = pop_shard_option(argv, "--worker")
    if worker is not None and shard is None:
        raise SystemExit("--worker requires --shard")
    publish(force=True)
    try:
        block_ml_imports()
        if shard is None or sentinel is not None:
            # Audited workers receive the exact module list from the coordinator.
            if sentinel is not None:
                import_unpinned_test_modules(check_runtime_reads)
            runner = unittest.main(module=None, argv=["python -m ci_env"] + argv,
                                   testRunner=RecordedRunner, exit=False)
        else:
            from unit_test_sharding import get_module_durations, get_sharded_suite, parse_shard_spec
            try:
                index, count = parse_shard_spec(shard)
                part = parse_shard_spec(worker) if worker is not None else None
                durations = get_module_durations()
            except ValueError as error:
                raise SystemExit(f"ci_env: {error}") from error

            class ShardedProgram(unittest.TestProgram):
                def runTests(self):
                    self.test = get_sharded_suite(self.test, index, count, durations, part)
                    super().runTests()

            runner = ShardedProgram(module=None, argv=["python -m ci_env"] + argv,
                                    testRunner=RecordedRunner, exit=False)
        if sentinel is not None:
            check_runtime_reads(getattr(runner.result, "last_module", None))
    except BaseException as error:
        publish(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'crashed', force=True)
        raise
    publish(complete=True, force=True)
    return 0 if runner.result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
