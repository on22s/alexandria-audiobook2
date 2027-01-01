"""Time the whole unit suite and write per-module seconds for CI sharding.

    python time_unit_suite.py                 # rewrites tests/module_durations.json
    python time_unit_suite.py --from-times X  # aggregate a saved per-test timing file instead
    python time_unit_suite.py --from-reports DIR  # one release-report.json per shard
    python time_unit_suite.py --from-reports DIR1 DIR2 --from-reports DIR3
    python time_unit_suite.py --from-reports A1.json A2.json --from-reports B1.json B2.json
    python time_unit_suite.py --from-reports OLD RECENT NEWEST --median-runs 2

Each directory or group of files must contain one complete run. With multiple
runs, use the median seconds per module after adjusting for each shard's runner.
Include runs with different shard layouts so shared modules link the runners.
With an unchanged layout, only relative speeds within each shard are observable.
To fit speeds across older layouts but favor recent timings, list runs oldest
first and use --median-runs N. Modules missing in the last N runs use their
earlier measurements. By default every run contributes to the medians.

Run it from app/ on an idle machine. The weights only balance the CI shards
(unit_test_sharding.py); stale weights make a shard slower, never incorrect, so
this is refreshed occasionally from a real CI run, not gated.
"""
import argparse
import collections
import importlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
import unittest

from unit_test_sharding import DURATIONS_PATH, get_test_module_key, parse_shard_spec


def time_suite():
    """Run discovery and return {test id: seconds} plus the wall time."""
    times, started = {}, {}

    class TimedResult(unittest.TextTestResult):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)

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


def _load_run_shards(source):
    """Validate one run before combining its raw timings with any other run."""
    import check_shard_reports as checker

    if isinstance(source, (str, os.PathLike)):
        reports = checker.load_reports(source)
    else:
        reports = [json.loads(path.read_text(encoding="utf-8")) for path in source]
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
    checker.get_report_seconds(reports)  # Checks ranges and duplicate modules across shards.
    for report, result in zip(reports, results, strict=True):
        expected = {get_test_module_key(identifier) for identifier in result["test_ids"]}
        if expected != result["module_duration_seconds"].keys():
            raise ValueError(f"Module timings do not match tests for shard {report['shard']}")
    return [result["module_duration_seconds"] for result in results]


def _get_runner_factors(shards):
    """Fit log(seconds) = module cost + runner delay, one column per shard job."""
    # Keep this import local: CI runs check_shard_reports.py, which imports this
    # module, on an interpreter with no packages installed.
    np = importlib.import_module("numpy")

    # Short timings are noisy. Only repeated measurements can identify a
    # runner, but all observations contribute to the final module medians.
    modules = sorted({name for shard in shards for name in shard})
    seconds = np.array([[shard.get(name, 0) for shard in shards] for name in modules], dtype=float)
    seconds[seconds < 0.5] = 0
    seconds = seconds[np.count_nonzero(seconds, axis=1) >= 2]
    if not len(seconds):
        return [1.0] * len(shards)

    logs = np.log(seconds, out=np.zeros_like(seconds), where=seconds > 0)
    # The #4043 fit gives slow modules more weight, capped at one minute.
    # Reweight large residuals towards absolute error so a stall has less
    # influence. Keep the weight constant within about 3% of the fit.
    initial = np.minimum(seconds, 60.0)
    weights = initial
    for _ in range(60):
        # Eliminate module costs by subtracting each row's weighted mean.
        # Solve only the small runner system, even for thousands of modules.
        fractions = weights / weights.sum(axis=1, keepdims=True)
        system = np.diag(weights.sum(axis=0)) - weights.T @ fractions
        centered = logs - (fractions * logs).sum(axis=1, keepdims=True)
        rhs = (weights * centered).sum(axis=0)
        delays = np.linalg.lstsq(system, rhs, rcond=1e-12)[0]
        residuals = logs - delays
        residuals -= (fractions * residuals).sum(axis=1, keepdims=True)
        weights = initial / np.maximum(np.abs(residuals), 0.03)

    # Each connected group has its own unknown scale. Set its median log
    # delay to zero. An isolated runner therefore keeps a factor of one.
    remaining = set(range(len(shards)))
    while remaining:
        group = [remaining.pop()]
        for job in group:
            neighbors = remaining.intersection(np.flatnonzero(system[job]))
            remaining.difference_update(neighbors)
            group.extend(neighbors)
        delays[group] -= np.median(delays[group])
    return [math.exp(delay) for delay in delays]


def get_report_weights(directory, *other_runs, median_runs=None):
    """Keep the original single-run weights. Normalize before rounding multiple runs."""
    runs = (directory, *other_runs)
    if median_runs is None:
        median_runs = len(runs)
    if not 1 <= median_runs <= len(runs):
        raise ValueError(f"--median-runs must be between 1 and {len(runs)}")
    if not other_runs:
        return get_weights({name: value for shard in _load_run_shards(directory) for name, value in shard.items()})
    jobs = [(index, shard) for index, run in enumerate(runs) for shard in _load_run_shards(run)]
    # Fix the order of floating point operations independently of paths and arguments.
    jobs.sort(key=lambda job: sorted(job[1].items()))
    factors = _get_runner_factors([shard for _, shard in jobs])
    earlier = collections.defaultdict(list)
    samples = collections.defaultdict(list)
    for (index, shard), factor in zip(jobs, factors, strict=True):
        target = samples if index >= len(runs) - median_runs else earlier
        for name, seconds in shard.items():
            target[name].append(seconds / factor)
    medians = {name: statistics.median(values) for name, values in (earlier | samples).items()}
    if not all(math.isfinite(value) for value in medians.values()):
        raise ValueError("Normalized module timings must be finite")
    return get_weights(medians)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--from-times", metavar="JSON", help="aggregate a saved {'times': {id: seconds}} file")
    source.add_argument("--from-reports", metavar="PATH", type=Path, nargs="+", action="append",
                        help="give one directory per run or repeat the flag for each run's set of shard files")
    parser.add_argument("--median-runs", metavar="N", type=int,
                        help="use the last N runs for medians and all runs to fit runner speeds")
    parser.add_argument("--out", default=str(DURATIONS_PATH))
    args = parser.parse_args(argv)
    if args.median_runs is not None and not args.from_reports:
        parser.error("--median-runs requires --from-reports")
    if args.from_reports:
        try:
            runs = []
            for paths in args.from_reports:
                if all(path.is_dir() for path in paths):
                    runs.extend(paths)
                else:
                    runs.append(paths)
            durations = get_report_weights(*runs, median_runs=args.median_runs)
        except (OSError, ValueError, TypeError, AttributeError, ArithmeticError) as error:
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
