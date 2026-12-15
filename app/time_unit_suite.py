"""Time the whole unit suite and write per-module seconds for CI sharding.

    python time_unit_suite.py                 # rewrites tests/module_durations.json
    python time_unit_suite.py --from-times X  # aggregate a saved per-test timing file instead
    python time_unit_suite.py --from-reports DIR  # one release-report.json per shard

Run it from app/ on an idle machine. The weights only balance the CI shards
(unit_test_sharding.py); stale weights make a shard slower, never incorrect, so
this is refreshed occasionally from a real CI run, not gated.
"""
import argparse
import collections
import json
import os
import sys
import time
import unittest

from unit_test_sharding import DURATIONS_PATH, get_test_module_key, parse_shard_spec


def time_suite():
    """Run discovery and return {test id: seconds} plus the wall time."""
    times, started = {}, {}

    class TimedResult(unittest.TextTestResult):
        def startTest(self, test):
            started[test.id()] = time.perf_counter()
            super().startTest(test)

        def stopTest(self, test):
            times[test.id()] = time.perf_counter() - started[test.id()]
            super().stopTest(test)

    begin = time.perf_counter()
    suite = unittest.defaultTestLoader.discover(".", pattern="test_*.py")
    runner = unittest.TextTestRunner(stream=open(os.devnull, "w"), resultclass=TimedResult, verbosity=0)
    result = runner.run(suite)
    return times, time.perf_counter() - begin, len(result.failures) + len(result.errors)


def get_module_seconds(test_times):
    """Sum per-test seconds by module stem, rounded to 0.1 s and at least 0.1 s.

    The floor keeps every module's weight above zero. The sharder puts a 0.0
    module on the lightest shard, and adding 0.0 never changes which shard that
    is, so hundreds of near-instant modules would all land on one shard.
    """
    totals = collections.defaultdict(float)
    for identifier, seconds in test_times.items():
        totals[get_test_module_key(identifier)] += seconds
    return get_weights(totals)


def get_weights(totals):
    return {module: max(round(seconds, 1), 0.1) for module, seconds in sorted(totals.items())}


def get_report_weights(directory):
    import check_shard_reports as checker

    reports = checker.load_reports(directory)
    if not reports or not all(isinstance(report, dict) for report in reports):
        raise ValueError("Expected one release-report.json per shard")
    _, count = parse_shard_spec(reports[0].get("shard"))
    if count != len(reports):
        raise ValueError(f"Expected {count} shard reports, found {len(reports)}")
    # Reports may come from another revision. Check their identities against
    # each other, without requiring this checkout's inventory.
    results = [(checker.get_unit_gate(report) or {}).get("result", {}) for report in reports]
    if not all(isinstance(result.get("test_ids"), list) for result in results):
        raise ValueError("Expected test identities for every shard")
    tests = sum(len(result["test_ids"]) for result in results)
    errors = checker.get_shard_report_errors(reports, count, tests)
    if errors:
        raise ValueError("\n".join(errors))
    totals = checker.get_report_seconds(reports)
    for report, result in zip(reports, results, strict=True):
        expected = {get_test_module_key(identifier) for identifier in result["test_ids"]}
        if expected != result["module_duration_seconds"].keys():
            raise ValueError(f"Module timings do not match tests for shard {report['shard']}")
    return get_weights(totals)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--from-times", metavar="JSON", help="aggregate a saved {'times': {id: seconds}} file")
    source.add_argument("--from-reports", metavar="DIR", help="read one downloaded report per shard")
    parser.add_argument("--out", default=str(DURATIONS_PATH))
    args = parser.parse_args(argv)
    if args.from_reports:
        try:
            durations = get_report_weights(args.from_reports)
        except (OSError, ValueError, TypeError, AttributeError) as error:
            parser.error(str(error))
    else:
        if args.from_times:
            with open(args.from_times, encoding="utf-8") as stream:
                times = json.load(stream)["times"]
        else:
            times, wall, problems = time_suite()
            print(f"{len(times)} tests in {wall:.0f}s ({problems} failed/errored; failing tests can skew weights)")
        durations = get_module_seconds(times)
    with open(args.out, "w", encoding="utf-8") as stream:
        stream.write(json.dumps(durations, indent=1, sort_keys=True) + "\n")
    print(f"wrote {len(durations)} module weights to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
