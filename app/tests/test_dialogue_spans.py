"""The dialogue map is built from the source, not from what the model returned.

Generation is told to drop the outermost dialogue quotes, and follows that
unevenly - 22%, 16% and 1% retention across three books - so the fact that a
line was speech is destroyed rather than recorded. Rebuilding it afterwards
from the model's own prose is what made today's attribution scorer wrong three
times. The source still has the marks: set7_part01 carries 6,925 of them
while its generated entries kept 16.
"""
import json
import os
import random
import re
import signal
import sys
import threading
import time
import unicodedata
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from hypothesis import example, given, settings as hypothesis_settings, strategies as st

import aisha_dash_dialogue
import aisha_quote_conventions
import dialogue_spans
from tests.pass_quality_family import PASS_QUALITY_FAMILY
from tests.refactor_patch_helpers import patch_family
from dialogue_spans import (apply_dialogue_map, apply_source_narration, apply_source_speakers,
                            detect_convention, get_other_speech_spans, mark_entries,
                            speaker_labels, spoken_spans, uses_speaker_labels,
                            validate_spoken_spans)
from pass_quality import analyze_outer_quote_regions, validate_segment_quality
from tests import hypothesis_profile
from tests.refactor_patch_helpers import patch_family
from tests.test_support import HANG_SECONDS, assert_linear_time


def _is_in_coverage_collector(frame):
    # A signal can also interrupt a Python callback below the collector.
    while frame is not None:
        if frame.f_globals.get("__name__") == "coverage.collector":
            return True
        frame = frame.f_back
    return False


def _call_with_deadline(call, label, timeout=5.0):
    """-> call(), failing within `timeout` instead of hanging if it never returns.

    CI runs the unit shard without a per-test timeout, so a mutation that makes
    a scanner loop forever would hold the whole shard instead of failing it.
    This helper bounds every scanner call the new tests make, so such a mutant
    fails the test instead of the job.

    POSIX uses SIGALRM so the call is interrupted in place, leaving no thread
    behind. A thread-based deadline was tried first and is NOT safe here: the
    scanner tests share one process, and an abandoned thread still spinning in
    `_paired_spans` raced the tests that followed, so the same mutant sometimes
    finished and sometimes hung. SIGALRM has no such orphan.

    Windows has no SIGALRM, and mutation testing is POSIX-only
    (`tools/mutation_check.sh`), so the Windows fallback runs the call on a
    joinable daemon thread. It still turns a hang into a failure; the orphan
    dies with the process.
    """
    if hasattr(signal, "setitimer"):
        class DeadlineExpired(KeyboardInterrupt):
            """Escape subtests and inner calls without swallowing their alarms."""

        # A scanner can be nested inside another deadline. Keep the earlier
        # alarm first and charge the elapsed time to the enclosing runner.
        previous = signal.getsignal(signal.SIGALRM)
        remaining, interval = signal.setitimer(signal.ITIMER_REAL, 0)
        started = time.monotonic()
        deadline = started + timeout
        outer = started + remaining if remaining else None
        deferrals = 0

        def arm():
            due = min(deadline, outer) if outer is not None else deadline
            signal.setitimer(signal.ITIMER_REAL, max(due - time.monotonic(), 1e-6))

        def expire(signum, frame):
            nonlocal outer, deferrals
            # Raising between coverage's lock_data and unlock_data deadlocks
            # the next traced call (#4498). Retry delivery without changing
            # either deadline.
            if _is_in_coverage_collector(frame):
                # Count the retries that ran, not the seconds that passed: a
                # process that got no CPU has not shown a stuck collector.
                deferrals += 1
                if deferrals > 1000:
                    # A stuck collector cannot safely run even test teardown.
                    try:
                        os.write(2, f"Deadline expired inside coverage during {label}\n".encode())
                    finally:
                        os._exit(1)
                signal.setitimer(signal.ITIMER_REAL, .001)
                return
            deferrals = 0
            if outer is not None and outer <= deadline:
                outer = outer + interval if interval else None
                # Both deadlines may now be overdue. Let our enclosing
                # handler raise first. Arming this scan for the next microsecond
                # can interrupt it and hide the whole-test timeout.
                if nested:
                    previous(signum, frame)
                    arm()
                    return
                arm()
                if callable(previous):
                    previous(signum, frame)
                elif previous == signal.SIG_DFL:
                    signal.signal(signum, previous)
                    signal.raise_signal(signum)
                return
            raise DeadlineExpired

        nested = isinstance(previous, type(expire)) and previous.__code__ is expire.__code__
        signal.signal(signal.SIGALRM, expire)
        try:
            arm()
            try:
                return call()
            finally:
                # Stop the timer while DeadlineExpired is still caught below. An
                # alarm in the outer finally would escape as a raw interrupt and
                # skip the restore of the caller's handler (#4556).
                signal.setitimer(signal.ITIMER_REAL, 0)
                # A fast return (or exception) can beat the retry. Deliver
                # the pending alarm here before restoring the caller's timer.
                if deferrals:
                    expire(signal.SIGALRM, sys._getframe())
        except DeadlineExpired:
            raise AssertionError(f"{label} did not return within {timeout:g}s") from None
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)
            if outer is not None:
                signal.setitimer(signal.ITIMER_REAL, max(outer - time.monotonic(), 1e-6), interval)

    outcome = {}

    def target():
        try:
            outcome["value"] = call()
        except BaseException as error:  # re-raised on the calling thread
            outcome["error"] = error

    worker = threading.Thread(target=target, name=f"deadline:{label}", daemon=True)
    worker.start()
    worker.join(timeout)
    if worker.is_alive():
        raise AssertionError(f"{label} did not return within {timeout:g}s")
    if "error" in outcome:
        raise outcome["error"]
    return outcome["value"]


_scanner_test_hung = False   # a whole test of this module used up its limit


class _ScannerTestCase(unittest.TestCase):
    # End a scan that hangs, including calls made indirectly by the map. This is no
    # limit for the speed: assert_linear_time compares growth, on any computer.
    # Keep the shorter per-call guards on individual large inputs.
    def _callTestMethod(self, method):
        global _scanner_test_hung
        invoke = super()._callTestMethod
        # A fault that hangs one test often hangs many, and CI could stop the job before it
        # reports. So the tests after the first hang get less time (see tests.lock_watch).
        limit = 15 if _scanner_test_hung else HANG_SECONDS
        try:
            _call_with_deadline(lambda: invoke(method), self.id(), limit)
        except AssertionError as error:
            # Not by the clock: a timed wait on Windows can end before the clock shows the limit.
            if str(error) == f"{self.id()} did not return within {limit:g}s":
                _scanner_test_hung = True
            raise


class ScannerDeadlineTests(unittest.TestCase):
    def setUp(self):
        # A test here can set the flag, and a real hang before it must not change the result.
        flag = patch(__name__ + "._scanner_test_hung", False)
        flag.start()
        self.addCleanup(flag.stop)

    def test_only_a_hang_gives_the_tests_after_it_the_short_limit(self):
        release, skipped, limits, run_in_time = threading.Event(), [0], [], _call_with_deadline
        self.addCleanup(release.set)

        def note(call, label, timeout=5.0):
            limits.append(timeout)
            return run_in_time(call, label, timeout)

        def get_failure(end, seconds=0):
            """Run a test that takes `seconds` and then calls end(). -> its message, or None."""
            class Case(_ScannerTestCase):
                def runTest(self):
                    skipped[0] += seconds
                    end()
            try:
                Case().debug()
            except AssertionError as error:
                return str(error).partition("runTest ")[2] or str(error)
            return None

        def succeed():
            pass

        def fail():
            raise AssertionError("ordinary")

        slow, clock = HANG_SECONDS - 10, time.monotonic
        with patch(__name__ + "._call_with_deadline", side_effect=note), \
                patch(__name__ + ".time", SimpleNamespace(monotonic=lambda: clock() + skipped[0])):
            failures = [get_failure(succeed, slow), get_failure(fail), get_failure(fail, slow)]
            with patch(__name__ + ".HANG_SECONDS", .05):
                failures.append(get_failure(lambda: release.wait(5)))
            failures += [get_failure(succeed), get_failure(fail), get_failure(succeed)]
        self.assertEqual([None, "ordinary", "ordinary", "did not return within 0.05s", None, "ordinary", None],
                         failures)
        self.assertEqual([HANG_SECONDS] * 3 + [.05] + [15] * 3, limits)

    def test_a_hang_counts_without_a_signal_and_with_a_wait_that_ends_early(self):
        release = threading.Event()
        self.addCleanup(release.set)

        class Hung(_ScannerTestCase):
            def runTest(self):
                release.wait(5)

        # No setitimer, as on Windows, and a clock on which the wait took no time at all.
        with patch(__name__ + ".signal", SimpleNamespace()), patch(__name__ + ".HANG_SECONDS", .05), \
                patch(__name__ + ".time", SimpleNamespace(monotonic=lambda: 0.0)), \
                self.assertRaisesRegex(AssertionError, "runTest did not return within 0.05s"):
            Hung().debug()
        self.assertTrue(_scanner_test_hung)

    def test_a_hang_in_these_tests_does_not_shorten_the_tests_after_them(self):
        class Hung(ScannerDeadlineTests):
            def runTest(self):
                globals()["_scanner_test_hung"] = True

        result = unittest.TestResult()
        Hung().run(result)
        self.assertEqual((1, True), (result.testsRun, result.wasSuccessful()))
        self.assertFalse(_scanner_test_hung)

    def test_the_whole_test_gets_no_less_time_than_a_scan_in_it(self):
        # #3694: 15 seconds for the whole test ended the growth tests on a slow computer
        # with coverage, before they could compare the two sizes.
        class Growth(_ScannerTestCase):
            def runTest(self):
                assert_linear_time(self, lambda text: _call_with_deadline(text.split, "scan", HANG_SECONDS),
                                   "word ".__mul__, 10)

        limits = {}

        def note(call, label, timeout=5.0):
            limits[label] = timeout
            return call()

        case = Growth()
        with patch(__name__ + "._call_with_deadline", side_effect=note):
            case.debug()
        self.assertEqual({case.id(), "scan"}, set(limits))
        self.assertGreaterEqual(limits[case.id()], limits["scan"])

    def test_a_longer_scan_deadline_cannot_postpone_the_outer_alarm(self):
        release = threading.Event()
        try:
            with self.assertRaisesRegex(AssertionError, "outer runner did not return"):
                _call_with_deadline(
                    lambda: _call_with_deadline(lambda: release.wait(2), "inner scan", timeout=1),
                    "outer runner", timeout=0.05)
        finally:
            release.set()

    def test_a_deadline_in_coverage_survives_unlock_and_a_quick_return(self):
        # Deliver the alarm between the tracer's two callbacks, even on a
        # machine without coverage or SIGALRM. Raising here strands the lock.
        collector = SimpleNamespace(f_globals={"__name__": "coverage.collector"}, f_back=None)
        callback = SimpleNamespace(f_globals=globals(), f_back=collector)

        def check(resume, outer_first):
            clock = SimpleNamespace(handler=None, remaining=0, now=0)
            lock = threading.Lock()
            retries = []

            def set_timer(_, seconds, interval=0):
                old, clock.remaining = clock.remaining, seconds
                if 0 < seconds <= 1e-6:  # an overdue timer can interrupt the very next call
                    fire(sys._getframe())
                return old, 0

            def fire(frame):
                self.assertGreater(clock.remaining, 0)
                clock.remaining = 0
                clock.handler(1, frame)

            def scan():
                lock.acquire()
                # When the outer alarm came first, let the scan's own
                # deadline pass too before the collector releases its lock.
                clock.now = 2 if outer_first else 1
                fire(callback)
                lock.release()
                retries.append(clock.remaining)
                if resume:
                    fire(sys._getframe())
                    retries.append(clock.remaining)

            timer = SimpleNamespace(SIGALRM=1, ITIMER_REAL=0, setitimer=set_timer,
                                    getsignal=lambda _: clock.handler,
                                    signal=lambda _, handler: setattr(clock, "handler", handler))
            first = "outer" if outer_first else "scan"
            with patch(__name__ + ".signal", timer), \
                    patch(__name__ + ".time", SimpleNamespace(monotonic=lambda: clock.now)), \
                    self.assertRaisesRegex(AssertionError, f"{first} did not return within 1s"):
                _call_with_deadline(lambda: _call_with_deadline(scan, "scan", 2 if outer_first else 1),
                                    "outer", 1 if outer_first else 2)
            self.assertFalse(lock.locked())
            self.assertEqual(1, len(retries))
            self.assertGreater(retries[0], 0)
            self.assertLess(retries[0], .05)
            self.assertIsNone(clock.handler)
            self.assertEqual(0, clock.remaining)

        for resume, outer_first in ((False, False), (True, False), (False, True), (True, True)):
            with self.subTest(resume=resume, outer_first=outer_first):
                check(resume, outer_first)

    def test_a_stuck_coverage_collector_cannot_defer_the_deadline_forever(self):
        collector = SimpleNamespace(f_globals={"__name__": "coverage.collector"}, f_back=None)
        exits_before_the_last_retry = []

        def scan():
            handler = timer.signal.call_args.args[1]
            handler(timer.SIGALRM, collector)
            # An hour without CPU is not a stuck collector. A thousand
            # retries that all ran inside it are.
            clock.monotonic.return_value += 3600
            for _ in range(999):
                handler(timer.SIGALRM, collector)
            exits_before_the_last_retry.append(process._exit.call_count)
            handler(timer.SIGALRM, collector)

        with patch(__name__ + ".signal") as timer, patch(__name__ + ".time") as clock, \
                patch(__name__ + ".os") as process:
            timer.setitimer.return_value = (0, 0)
            clock.monotonic.return_value = 0
            # Only the mock returns from _exit, reaching the pending alarm.
            with self.assertRaisesRegex(AssertionError, "stuck scan did not return"):
                _call_with_deadline(scan, "stuck scan")
            self.assertEqual([0], exits_before_the_last_retry)
            process._exit.assert_called_once_with(1)
            self.assertIn(b"stuck scan", process.write.call_args.args[1])

    def test_only_a_collector_frame_defers_a_deadline(self):
        def frame(name, back=None):
            return SimpleNamespace(f_globals={"__name__": name}, f_back=back)

        self.assertTrue(_is_in_coverage_collector(frame("threading", frame("coverage.collector"))))
        # `coverage run` leaves coverage's command line under every frame.
        # Deferring there would turn each deadline into a forced exit.
        for name in ("coverage", "coverage.cmdline", "coverage.collector_data", "tests.coverage.collector"):
            with self.subTest(name=name):
                self.assertFalse(_is_in_coverage_collector(frame(__name__, frame(name))))

    def test_a_deadline_delivered_by_hand_cancels_its_retry_first(self):
        # A retry still armed after the hand delivery would fire while the
        # helper unwinds, and leave it as a raw interrupt.
        collector = SimpleNamespace(f_globals={"__name__": "coverage.collector"}, f_back=None)
        clock = SimpleNamespace(handler=None, remaining=0)

        def set_timer(_, seconds, interval=0):
            pending, clock.remaining = clock.remaining, seconds
            if pending == .001:  # the retry lands as the timer is next touched
                clock.handler(1, sys._getframe())
            return pending, 0

        timer = SimpleNamespace(SIGALRM=1, ITIMER_REAL=0, setitimer=set_timer, getsignal=lambda _: None,
                                signal=lambda _, handler: setattr(clock, "handler", handler))
        with patch(__name__ + ".signal", timer), patch(__name__ + ".time", SimpleNamespace(monotonic=lambda: 0)):
            try:
                _call_with_deadline(lambda: clock.handler(1, collector), "scan", 1)
                outcome = "returned"
            except AssertionError as error:
                outcome = str(error)
            except KeyboardInterrupt as error:  # the raw deadline is an interrupt, not an Exception
                outcome = type(error).__name__
        self.assertEqual("scan did not return within 1s", outcome)

    def test_an_alarm_between_a_return_and_the_disarm_is_still_a_timeout(self):
        # #4556: the scan is done, but its alarm lands as the timer is next touched.
        def restore(signum, frame):
            self.fail("the enclosing alarm was not due")

        def check(scan):
            clock = SimpleNamespace(handler=restore, remaining=0, returned=False)

            def set_timer(_, seconds, interval=0):
                pending, clock.remaining = clock.remaining, seconds
                if pending and clock.returned:
                    clock.returned = False
                    clock.handler(1, sys._getframe())
                return pending, 0

            def call():
                clock.returned = True
                return scan()

            timer = SimpleNamespace(SIGALRM=1, ITIMER_REAL=0, setitimer=set_timer, getsignal=lambda _: restore,
                                    signal=lambda _, handler: setattr(clock, "handler", handler))
            with patch(__name__ + ".signal", timer), \
                    patch(__name__ + ".time", SimpleNamespace(monotonic=lambda: 0)):
                try:
                    outcome = _call_with_deadline(call, "scan", 1)
                except (AssertionError, ValueError, KeyboardInterrupt) as error:  # the raw deadline is an interrupt
                    outcome = f"{type(error).__name__}: {error}"
            self.assertEqual("AssertionError: scan did not return within 1s", outcome)
            self.assertIs(restore, clock.handler)
            self.assertEqual(0, clock.remaining)

        def fail():
            raise ValueError("ordinary")

        for name, scan in (("value", lambda: "value"), ("error", fail)):
            with self.subTest(scan=name):
                check(scan)

    def test_stalled_scan_fails_and_restores_the_enclosing_deadline(self):
        release = threading.Event()

        def check_nested_calls():
            if hasattr(signal, "setitimer"):
                handler = signal.getsignal(signal.SIGALRM)
                before, interval = signal.getitimer(signal.ITIMER_REAL)
            with patch_family([aisha_quote_conventions, aisha_dash_dialogue, dialogue_spans],
                              "_paired_spans", side_effect=lambda text: release.wait(5)):
                try:
                    with self.assertRaisesRegex(AssertionError, "stalled scan did not return"):
                        _call_with_deadline(lambda: spoken_spans('"Hello."', "paired_quotes"),
                                            "stalled scan", timeout=0.05)
                finally:
                    release.set()
            self.assertEqual([(1, 7)], _call_with_deadline(
                lambda: spoken_spans('"Hello."', "paired_quotes"), "normal return"))
            if hasattr(signal, "setitimer"):
                self.assertIs(handler, signal.getsignal(signal.SIGALRM))
                after, restored_interval = signal.getitimer(signal.ITIMER_REAL)
                self.assertGreater(after, 0)
                self.assertLess(after, before)
                self.assertEqual(interval, restored_interval)

        _call_with_deadline(check_nested_calls, "outer runner", timeout=10)


# Outputs a #94/#671-class scanner regression changes while the current code is
# correct. Shared by the standalone regression tests and the linearity guards
# below, so a regression fails on the output BEFORE the large linearity call
# (which it would otherwise make spin) is ever reached.
_SHARED_MARK_SCAN_SOURCE = "„He said “Hi” to me.“"
_SHARED_MARK_SCAN_SPANS = [(1, len(_SHARED_MARK_SCAN_SOURCE) - 1)]
_STRAIGHT_PAIR_SCAN_SOURCE = '"A" "B" "C" "D" A""x,,'
_STRAIGHT_PAIR_SCAN_SPANS = [(1, 2), (5, 6), (9, 10), (13, 14)]


def _assert_straight_pair_scan_is_sane(case):
    """-> fail fast on a #651-class reverse-scan regression.

    An off-by-one on `_paired_spans`' reverse range raises `IndexError` on a
    plain straight pair, so this cheap assertion aborts the calling test
    BEFORE it feeds the scanner an empty pair, which that regression loops on.
    The result: #651 fails immediately instead of spending two 5 s deadlines.
    A regression that only loops on an empty pair still fails via the deadline
    in `_call_with_deadline`.
    """
    spans = spoken_spans('"Hi"', "paired_quotes")
    if spans != [(1, 3)]:
        raise AssertionError(f"{case}: plain straight pair returned {spans!r}")


# Frozen copies of origin/main's (b219e63f9) pattern tables for the frozen-main
# differential below (#2447 gate 1 low 2). Head's tables add `»…«`, `›…‹` and
# `--`; main's control flow must see main's tables so a table-driven difference
# is visible instead of hidden.
_MAIN_OTHER_PAIRED = (
    re.compile(r"‘((?:[^‘’\n]|’(?=\w))+)’(?!\w)"),
    re.compile(r"«([^«»]+)»"),
    re.compile(r"‹([^‹›\n]+)›"),
    re.compile(r"‚([^‚‘\n]+)‘"),
    re.compile(r"„([^„“\n]+)“"),
    re.compile(r"„([^„”\n]+)”"),
)
_MAIN_DASH_LINE = re.compile(r"^[ \t]*[—–][ \t]*(\S.*)$", re.M)


def _main_get_other_speech_spans(text, convention):
    """Frozen origin/main (b219e63f9) original, used only as a differential.

    #2360 is the only known difference: this version appends an unclosed
    opener even when its paragraph body is empty or whitespace-only, which
    returns the zero-length (start, start) range validate_spoken_spans refuses.

    The two pattern tables are FROZEN COPIES of main's, not head's live
    attributes (#2447 gate 1 low 2): reading `dialogue_spans.OTHER_PAIRED` and
    `.DASH_LINE` would run main's control flow over head's tables, hiding every
    difference the tables themselves cause (the added `»…«`/`›…‹` directions
    and the `--` dash). The dedicated #2395/#2399 tests own those differences;
    `_owns_intentional_difference` excludes their inputs from this comparison.
    """
    if convention is None:
        return []
    pairs = sorted(dialogue_spans._paired_spans(text))
    closed = {stop for _begin, stop in pairs}
    merged = []
    for begin, stop in pairs:
        if merged and begin <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], stop))
        else:
            merged.append((begin, stop))
    starts = [begin for begin, _stop in merged]

    def inside_primary(start, end):
        index = dialogue_spans.bisect_right(starts, start) - 1
        return index >= 0 and merged[index][1] >= end

    spans = [(match.start(1), match.end(1))
             for pattern in _MAIN_OTHER_PAIRED
             for match in pattern.finditer(text)
             if dialogue_spans.BLANK_LINE.search(text, match.start(1), match.end(1)) is None
             and not inside_primary(match.start(1), match.end(1))]
    if convention != "dash_lines":
        spans += [(match.start(1), match.end(1))
                  for match in _MAIN_DASH_LINE.finditer(text)]
    if convention != "paired_quotes":
        spans += pairs
    else:
        for opener, closer in dialogue_spans.UNCLOSED_OPENERS.items():
            paragraph_break = None
            for match in re.finditer(re.escape(opener), text):
                start = match.start() + 1
                if text.startswith(closer, start):
                    continue
                if match.start() in closed:
                    continue
                index = dialogue_spans.bisect_right(starts, start) - 1
                if index >= 0 and merged[index][1] >= start:
                    continue
                if paragraph_break is None or 0 <= paragraph_break < start:
                    paragraph_break = dialogue_spans._next_blank_line(text, start)
                spans.append((start, len(text) if paragraph_break == -1 else paragraph_break))
    return spans


def _has_paragraph_body(text, start, end):
    return _NON_WHITESPACE.search(text, start, end) is not None


def _owns_intentional_difference(text):
    """-> True when #2395/#2399 deliberately changed this input.

    The frozen-main differentials below must compare the rest of the language
    against main; these inputs are owned by the dedicated #2395 (ASCII `--`
    line dashes, attribution/signature lines) and #2399 (a guillemet match
    whose delimiter is already a primary pair boundary, or the added `›…‹`
    pattern) tests instead, so pinning them here would only compare head with
    a copy of itself. The exclusion is explicit rather than inferred from a
    failing diff.
    """
    for match in dialogue_spans.DASH_LINE.finditer(text):
        if (match.group(0).lstrip().startswith("--")
                or dialogue_spans.is_dash_attribution(match.group(1))):
            return True
    pairs = sorted(dialogue_spans._paired_spans(text))
    primary = {offset for begin, stop in pairs for offset in (begin - 1, stop)}
    for pattern, opener, _closer, kind in dialogue_spans._OTHER_PAIRED_SPECS:
        if kind == "single_guillemet" and opener == "›" and pattern.search(text):
            return True
        if kind == "double_guillemet":
            # The `»…«` direction itself is head-only (main has only `«…»`),
            # so any text it matches is owned by the dedicated #2399 tests.
            if opener == "»" and pattern.search(text):
                return True
            for match in pattern.finditer(text):
                if (match.start() in primary
                        or match.end() - 1 in primary):
                    return True
    return False


_NON_WHITESPACE = re.compile(r"\S")


class ConventionTest(_ScannerTestCase):
    def test_one_character_utterances_are_counted_and_located_for_each_quote_style(self):
        for opener, closer in dialogue_spans.PAIRED:
            with self.subTest(opener=opener, closer=closer):
                words = list('AIえあ!?')
                text = '\n'.join(opener + word + closer for word in words)
                self.assertEqual('paired_quotes', detect_convention(text))
                self.assertEqual(words, [text[a:b] for a, b in spoken_spans(text)])
                self.assertEqual([], spoken_spans(opener + closer, 'paired_quotes'))

        # Low-high single marks are secondary speech, like «»: recognised so
        # the line is not called narration, without being the convention that
        # carries the book's dialogue. That is the same line this module draws
        # for every single mark, whose closer is also an apostrophe.
        source = "Er zögerte. ‚Komm her!‘ sagte er."
        self.assertEqual([], [source[a:b] for a, b in spoken_spans(source, "paired_quotes")])
        self.assertEqual(["Komm her!"], [source[a:b] for a, b in
                                         get_other_speech_spans(source, "paired_quotes")])

    def test_curly_quotes_are_recognised(self):
        text = "\n".join(f"He paused. “Line number {i}, spoken aloud.”" for i in range(6))
        self.assertEqual("paired_quotes", detect_convention(text))

    def test_corner_brackets_are_recognised(self):
        text = "\n".join(f"「セリフ{i}です」と言った。" for i in range(6))
        self.assertEqual("paired_quotes", detect_convention(text))

    def test_an_em_dash_convention_is_recognised(self):
        """Quote marks are one tool. Continental typography opens a line with
        a dash and no quotes at all."""
        text = "\n".join(f"— Line number {i}, spoken aloud." for i in range(6))
        self.assertEqual("dash_lines", detect_convention(text))

    def test_a_script_style_label_is_recognised(self):
        text = "\n".join(f"ANNA: line number {i} spoken aloud." for i in range(6))
        self.assertEqual("label_lines", detect_convention(text))

    def test_a_text_with_no_convention_says_so(self):
        # "None" is a third answer: an empty map would read as "no dialogue",
        # which is the mistake that recorded a 6,925-quote book as unmarked.
        self.assertIsNone(detect_convention("Plain narration with no speech at all. " * 20))


class SpanTest(_ScannerTestCase):
    # The convention is passed explicitly in these: detection needs five
    # markers before it will name one, deliberately, so a three-line fixture
    # has no convention to find. The unit under test here is the span maths.
    def test_spans_cover_the_words_and_not_the_marks(self):
        text = 'She waited. “Get down!” he shouted.'
        (start, end), = spoken_spans(text, "paired_quotes")
        self.assertEqual("Get down!", text[start:end])

    def test_narration_between_two_quotes_is_not_included(self):
        text = '“First line.” Marcus pulled on his coat. “Second line.”'
        spans = spoken_spans(text, "paired_quotes")
        self.assertEqual(["First line.", "Second line."],
                         [text[a:b] for a, b in spans])

    def test_inches_before_dialogue_do_not_shift_speech_into_narration(self):
        for measurement in ('5"', '12.5"'):
            with self.subTest(measurement=measurement):
                source = f'A board measured {measurement} tall. She said "Hello." Then he answered "Bye."'
                self.assertEqual(['Hello.', 'Bye.'], [source[a:b] for a, b in spoken_spans(source, 'paired_quotes')])
                mapped = mark_entries([{'text': text} for text in ('tall. She said', 'Hello.', 'Then he answered', 'Bye.')], source, 'paired_quotes')
                self.assertEqual([False, True, False, True], [row['spoken'] for row in mapped])
        source = 'She said "I am 5" and he said "I am 6".'
        self.assertEqual(['I am 5', 'I am 6'], [source[a:b] for a, b in spoken_spans(source, 'paired_quotes')])

    def test_an_inch_mark_inside_speech_does_not_split_the_span(self):
        cases = [
            ('"The board is 6" wide," he said. "Good," she said.',
             ['The board is 6" wide,', 'Good,']),
            ('"It is 6" by 4" wide," he said.',
             ['It is 6" by 4" wide,']),
            ('"I counted 5" he said. "Next."',
             ['I counted 5', 'Next.']),
            ('"I am 5\'10"," he said.', ['I am 5\'10",']),
            ('He said "it was 6" and left 5" of rope. "Ok."',
             ['it was 6', 'Ok.']),
            ('"Only 5"', ['Only 5']),
            ('＂The board is 6＂ wide,＂ he said. ＂Good,＂ she said.',
             ['The board is 6＂ wide,', 'Good,']),
        ]
        for source, expected in cases:
            with self.subTest(source=source):
                self.assertEqual(expected, [source[a:b] for a, b in
                                            spoken_spans(source, "paired_quotes")])

    def test_a_straight_inch_mark_inside_another_marks_speech_stays_spoken(self):
        cases = [
            ('“The board is 6" wide,” he said. “Good,” she said.',
             ['The board is 6" wide,', 'Good,']),
            ('„Es ist 6" breit“, sagte er. „Gut.“', ['Es ist 6" breit', 'Gut.']),
            ('«C\'est 6" de large», dit-il.', ["C'est 6\" de large"]),
            ('「6"の板」と言った。', ['6"の板']),
        ]
        for source, expected in cases:
            with self.subTest(source=source):
                self.assertEqual(expected, [source[a:b] for a, b in
                                            spoken_spans(source, "paired_quotes")])

    def test_a_curly_inch_mark_is_not_a_closer(self):
        cases = [
            ('“The board is 6” wide,” he said. “Good,” she said.',
             ['The board is 6” wide,', 'Good,']),
            ('The board was 6” wide. “Good,” she said.', ['Good,']),
            ('“He is 5’10” tall,” she said.', ['He is 5’10” tall,']),
            ('“I am 12” he said. “Good.”', ['I am 12', 'Good.']),
        ]
        for source, expected in cases:
            with self.subTest(source=source):
                self.assertEqual(expected, [source[a:b] for a, b in
                                            spoken_spans(source, "paired_quotes")])

    def test_a_real_closer_after_a_digit_beats_a_later_inch_mark(self):
        # A later inch mark of the same character, with no opener between,
        # must not turn the real closer after a digit into one (#2314 review).
        for opener, closer in dialogue_spans.PAIRED:
            with self.subTest(opener=opener, closer=closer):
                source = (f'{opener}I am 12{closer} she said. '
                          f'The board was 6{closer} wide.')
                self.assertEqual(
                    ['I am 12'],
                    [source[a:b] for a, b in spoken_spans(source, "paired_quotes")])

    def test_a_later_speech_after_a_digit_closer_is_still_speech(self):
        cases = [
            ('"I am 12" she said. "The board was 6" wide."',
             ['I am 12', 'The board was 6" wide.']),
            ('“I am 12” she said. “The board was 6” wide.”',
             ['I am 12', 'The board was 6” wide.']),
            ('「I am 12」 she said. 「The board was 6」 wide.」',
             ['I am 12', 'The board was 6」 wide.']),
            ('«I am 12» she said. «The board was 6» wide.»',
             ['I am 12', 'The board was 6» wide.']),
        ]
        for source, expected in cases:
            with self.subTest(source=source):
                self.assertEqual(expected, [source[a:b] for a, b in
                                            spoken_spans(source, "paired_quotes")])

    def test_when_every_later_closer_is_digit_preceded_the_continuation_decides(self):
        # No real closer is left, so a bare digit end must close
        # (`12" she said`) unless the text after it is still a measurement
        # (`6" by 8"`, `6" wide and 8"`).
        cases = [
            ('"I am 12" she said. The board was 6" wide.', ['I am 12']),
            ('"It is 6" by 8", he said.', ['It is 6" by 8']),
            ('"It is 6" wide and 8"', ['It is 6" wide and 8']),
            ('“I am 12” she said. The board was 6” wide.', ['I am 12']),
            ('“It is 6” by 8”, he said.', ['It is 6” by 8']),
            ('“It is 6” wide and 8”', ['It is 6” wide and 8']),
        ]
        for source, expected in cases:
            with self.subTest(source=source):
                self.assertEqual(expected, [source[a:b] for a, b in
                                            spoken_spans(source, "paired_quotes")])

    def test_a_digit_final_speech_closes_when_no_later_mark_can_close_it(self):
        # A mark with no later closer in the paragraph is the only thing that
        # can close this speech, so the word after it cannot make it an inch
        # mark. Main already answered this way; the inch fix must not undo it.
        cases = [
            ('“It was 1945” long ago.', ['It was 1945']),
            ('"It was 1945" long ago.', ['It was 1945']),
            ('“We counted 20” high up on the wall.', ['We counted 20']),
            ('"We counted 20" high up on the wall.', ['We counted 20']),
            ('“Chapter 7” to 9 were missing.', ['Chapter 7']),
            ('“He is 12” and 13 is old.', ['He is 12']),
            ('“Agent 47” across the hall waved.', ['Agent 47']),
            ('He wrote “1984” long before.', ['1984']),
            ('He wrote "1984" long before.', ['1984']),
            ('“Room 12” deep in the cellar was cold.', ['Room 12']),
            ('She said “10” and 12 people laughed.', ['10']),
            ('She said "10" and 12 people laughed.', ['10']),
            ('“It was 1945” long ago, she wrote.', ['It was 1945']),
        ]
        for source, expected in cases:
            with self.subTest(source=source):
                self.assertEqual(expected, [source[a:b] for a, b in
                                            spoken_spans(source, "paired_quotes")])

    def test_a_later_number_mark_behind_a_new_opener_cannot_close(self):
        # Only the second speech's closer is number-preceded, and it belongs
        # to that speech, so the first speech still closes at its own mark.
        for source, expected in [
                ('“Catch 22” high and low, she searched. “Area 51” too.',
                 ['Catch 22', 'Area 51']),
                ('"Catch 22" high and low, she searched. "Area 51" too.',
                 ['Catch 22', 'Area 51']),
                ('“We counted 20” high up on the wall. “Good,” she said.',
                 ['We counted 20', 'Good,'])]:
            with self.subTest(source=source):
                self.assertEqual(expected, [source[a:b] for a, b in
                                            spoken_spans(source, "paired_quotes")])
        # A number mark before the new opener can still close the speech, so
        # the measurement before it stays in the speech.
        source = '“It is 6” wide and 8” He said so. “Fine.”'
        self.assertEqual(['It is 6” wide and 8', 'Fine.'],
                         [source[a:b] for a, b in
                          spoken_spans(source, "paired_quotes")])

    def test_a_digit_final_speech_before_a_new_speaker_keeps_its_close(self):
        # The narration after the digit and the next speaker's speech both sit
        # in the same convention, so the only question is whether this mark
        # closes. It does: the next paragraph re-opening the quote cannot
        # prove the speech continued, and main closes here (#2318).
        cases = [
            ('“Give me 5” high above his head, Tom raised a palm.\n\n'
             '“Ha!” said Ann.', ['Give me 5', 'Ha!']),
            ('“Table for 2” and 3 more chairs arrived.\n\n'
             '“Thanks,” she said.', ['Table for 2', 'Thanks,']),
            ('"Give me 5" high above his head, Tom raised a palm.\n\n'
             '"Ha!" said Ann.', ['Give me 5', 'Ha!']),
            ('"Table for 2" and 3 more chairs arrived.\n\n'
             '"Thanks," she said.', ['Table for 2', 'Thanks,']),
            ('„Give me 5“ high above his head, Tom raised a palm.\n\n'
             '„Ha!“ said Ann.', ['Give me 5', 'Ha!']),
            ('«Give me 5» high above his head, Tom raised a palm.\n\n'
             '«Ha!» said Ann.', ['Give me 5', 'Ha!']),
            ('「Give me 5」 high above his head, Tom raised a palm.\n\n'
             '「Ha!」 said Ann.', ['Give me 5', 'Ha!']),
        ]
        for source, expected in cases:
            with self.subTest(source=source):
                self.assertEqual(expected, [source[a:b] for a, b in
                                            spoken_spans(source, "paired_quotes")])

    def test_a_mark_after_a_dash_colon_or_bracket_opens_the_next_speech(self):
        # A mark followed by `…`, `.` or `'` looked closer-shaped, so the next
        # speech merged into the first. A mark right after `—`, `:` or `(`
        # is opener-shaped whatever follows it, so the digit mark closes
        # (#2318).
        prefixes = [' he said—', ' she said:', ' (he said—',
                    ' he said, then:', ' (she said:', ' he said (a pause —',
                    ' per the note:']
        leaders = ['…', '.', "'"]
        for opener, closer in (('"', '"'), ('＂', '＂')):
            for prefix in prefixes:
                for leader in leaders:
                    source = (f'{opener}Room 5{closer}{prefix}'
                              f'{opener}{leader}no, wait.{closer}')
                    with self.subTest(source=source):
                        self.assertEqual(
                            ['Room 5', f'{leader}no, wait.'],
                            [source[a:b] for a, b in
                             spoken_spans(source, "paired_quotes")])

    def test_link_and_number_in_narration_do_not_keep_the_close(self):
        # `and 3` / `by 8` after the digit read like `6" by 8"`, so the
        # paragraph's later real inch mark kept the closer and swallowed the
        # narration. A link counts only when the second number is itself
        # followed by the mark (#2318).
        for opener, closer in dialogue_spans.PAIRED:
            for link in ('and', 'by', 'to', 'x'):
                source = (f'{opener}We leave at 5{closer} {link} 3 of them '
                          f'nodded. The shelf was 12{closer} deep.')
                with self.subTest(source=source):
                    self.assertEqual(
                        ['We leave at 5'],
                        [source[a:b] for a, b in
                         spoken_spans(source, "paired_quotes")])
        # The `,` and `×` separators are links too, so the second number must
        # also carry the mark to be a measurement, as `6", 8"` does.
        for source, expected in [
                ('“It is 6”, 8 people came. The shelf was 12” deep.',
                 ['It is 6']),
                ('“It is 6” × 8 people came. The shelf was 12” deep.',
                 ['It is 6']),
                ('“It is 6”, 8” wide” she said.', ['It is 6”, 8” wide'])]:
            with self.subTest(source=source):
                self.assertEqual(expected, [source[a:b] for a, b in
                                            spoken_spans(source, "paired_quotes")])

    def test_a_reply_mark_after_any_narration_punctuation_opens_a_speech(self):
        # Round 6 recognised only a mark right after `—`, `:` or `(`. The
        # shape is the same after every dash, bracket, other punctuation or
        # symbol, spaced or glued, and after a full stop with no space: the
        # mark is glued to the reply and no letter or digit precedes it, so it
        # opens a speech and cannot close this one (#2318).
        separators = [
            # Pd, Ps, Po, Sm: the four categories the reply mark follows.
            '–', '—', '‒', '―', '-',
            '[', '(', '{', '［', '（',
            '/', ';', '…', '*', '.', '!', '?', '&', ':', '，', '。', '：',
            '+', '=', '±', '×', '÷', '<', '>', '|', '~',
        ]
        leaders = ['...', '…', '.', "'", 'N']
        for opener, closer in (('"', '"'), ('＂', '＂')):
            for separator in separators:
                forms = [f'he said{separator}', f'he said {separator} ']
                for narration in forms:
                    for leader in leaders:
                        source = (f'{opener}Room 5{closer}{narration}'
                                  f'{opener}{leader}no, wait.{closer}')
                        with self.subTest(source=source):
                            self.assertEqual(
                                ['Room 5', f'{leader}no, wait.'],
                                [source[a:b] for a, b in
                                 spoken_spans(source, "paired_quotes")])
        # No separator at all: the narration runs into the reply's mark.
        for leader in leaders:
            source = f'"Room 5"he said"{leader}no, wait."'
            with self.subTest(source=source):
                self.assertEqual(['Room 5', f'{leader}no, wait.'],
                                 [source[a:b] for a, b in
                                  spoken_spans(source, "paired_quotes")])

    def test_a_unit_word_does_not_keep_the_close_when_narration_follows(self):
        # A unit word after the digit kept the mark as an inch mark even when
        # the next word began narration, so a later real inch mark in the
        # paragraph became this speech's closer and swallowed everything
        # between. The unit branch needs the same confirmation the link branch
        # has: a mark, or a linked number a mark follows, inside the clause
        # (#2318).
        continuations = ['in the cellar', 'after midnight', 'open',
                         'above the door', 'across the yard']
        for opener, closer in dialogue_spans.PAIRED:
            for unit in sorted(dialogue_spans._MEASURE_UNITS):
                for continuation in continuations:
                    source = (f'{opener}Room 12{closer} {unit} '
                              f'{continuation}, the shelf was cold. '
                              f'The board was 8{closer} deep.')
                    with self.subTest(source=source):
                        self.assertEqual(
                            ['Room 12'],
                            [source[a:b] for a, b in
                             spoken_spans(source, "paired_quotes")])
        # What follows the unit word may still confirm the measurement: the
        # speech's closer, or a linked number the closer follows.
        for source, expected in [
                ('"It is 6" wide and 8"', 'It is 6" wide and 8'),
                ('“It is 6” wide and 8”', 'It is 6” wide and 8'),
                ('"Cut it 3½" wide and 12" long," he said.',
                 'Cut it 3½" wide and 12" long,'),
                ('"Make it 12" long and 4" deep," he said.',
                 'Make it 12" long and 4" deep,'),
                ('"Room 9" by 2"', 'Room 9" by 2')]:
            with self.subTest(source=source):
                self.assertEqual([expected], [source[a:b] for a, b in
                                              spoken_spans(source, "paired_quotes")])

    def test_an_english_reply_inside_brackets_does_not_hold_a_german_speech_open(self):
        # `(“nein”)` inside a German low-high paragraph opens an English
        # speech, so its mark cannot close the German one: `„Zimmer 5“` is
        # spoken on its own (#2318).
        german = ('„Hallo.“ sagte er.\n\n„Guten Tag.“ sagte sie.\n\n'
                  '„Wie geht es?“ fragte er.\n\n„Gut.“ sagte sie.\n\n')
        source = german + '„Zimmer 5“ sagte er. (“nein”).'
        self.assertEqual(['Hallo.', 'Guten Tag.', 'Wie geht es?', 'Gut.',
                          'Zimmer 5', 'nein'],
                         [source[a:b] for a, b in
                          spoken_spans(source, "paired_quotes")])

    def test_a_bracketed_english_reply_is_not_a_later_german_closer(self):
        # With no sentence end between the digit mark and the bracket reply
        # (`sagte er (“nein”).`), only the bracket branch of
        # `is_closer_shaped_german` stops `(“` from being read as a later
        # German closer for `5“`. All three bracket kinds equal `main`, with
        # and without a closing `”`.
        cases = [
            ('„Zimmer 5“ sagte er (“nein”).',
             [('SPOKEN', 'Zimmer 5'), ('NARRATOR', 'sagte er ('),
              ('SPOKEN', 'nein'), ('NARRATOR', ').')]),
            ('„Zimmer 5“ sagte er [“nein”].',
             [('SPOKEN', 'Zimmer 5'), ('NARRATOR', 'sagte er ['),
              ('SPOKEN', 'nein'), ('NARRATOR', '].')]),
            ('„Zimmer 5“ sagte er {“nein”}.',
             [('SPOKEN', 'Zimmer 5'), ('NARRATOR', 'sagte er {'),
              ('SPOKEN', 'nein'), ('NARRATOR', '}.')]),
            ('„Zimmer 5“ sagte er (“nein',
             [('SPOKEN', 'Zimmer 5'), ('NARRATOR', 'sagte er ('),
              ('SPOKEN', 'nein')]),
            ('„Zimmer 5“ sagte er [“nein',
             [('SPOKEN', 'Zimmer 5'), ('NARRATOR', 'sagte er ['),
              ('SPOKEN', 'nein')]),
            ('„Zimmer 5“ sagte er {“nein',
             [('SPOKEN', 'Zimmer 5'), ('NARRATOR', 'sagte er {'),
              ('SPOKEN', 'nein')]),
        ]
        for source, expected in cases:
            with self.subTest(source=source):
                self.assertEqual(
                    expected,
                    [(row["type"], row["text"]) for row in
                     analyze_outer_quote_regions(source)["regions"]])

    def test_a_german_speech_holding_an_inch_mark_keeps_full_speech(self):
        # German low-high (`„…“`) shares `“` with the English opener `“…”`:
        # `classify_german_high_marks` decides closer vs opener vs inch mark in
        # one place (#2357). A digit-adjacent `“` is an inch mark only when a
        # later closer in the same paragraph and segment can close the speech;
        # `„We leave at 6“.” he said` has none and closes at `6“`.
        prefix = '„Hallo.“ sagte er.\n\n„Guten Tag.“ sagte sie.\n\n'
        for body, spoken in [
                ('„It is 6“ wide“ she said.', 'It is 6“ wide'),
                ('„It is 6“ wide“, sagte er.', 'It is 6“ wide'),
                ('„It is 6“ wide.“ Er ging.', 'It is 6“ wide.'),
                ('„It is 6“ wide“... Er ging.', 'It is 6“ wide'),
                ('„It is 6“ by 8“ board“ he said.', 'It is 6“ by 8“ board'),
                ('„It is 6“ by 8“', 'It is 6“ by 8'),
                ('„We leave at 6“.” he said', 'We leave at 6')]:
            with self.subTest(body=body):
                source = prefix + body
                self.assertEqual(['Hallo.', 'Guten Tag.', spoken],
                                 [source[a:b] for a, b in
                                  spoken_spans(source, "paired_quotes")])
        # The gate's five-pair German prefix crosses MIN_CONVENTION_PAIRS.
        many = ''.join(f'„Wort{i} hier.“ sagte er.\n\n' for i in range(5))
        source = many + '„It is 6“ wide“ she said.'
        self.assertIn('It is 6“ wide', [source[a:b] for a, b in
                                        spoken_spans(source, "paired_quotes")])

    def test_a_multi_paragraph_german_speech_keeps_mains_pairing(self):
        # B1 (#2463 r1): a single-opener German speech whose closer is in a
        # later paragraph pairs exactly as on `main`. Only the inch lookahead
        # is paragraph-bounded; ordinary pairing is not, so the narration
        # after the real closer must stay NARRATOR (#2357).
        source = ('„A“, sagte er. „B“, sagte sie. „C.“ „D.“ „E.“ '
                  '„Erster Absatz.\n\nZweiter Absatz.“ Danach ging er.')
        self.assertEqual(
            ['A', 'B', 'C.', 'D.', 'E.'],
            [source[a:b] for a, b in spoken_spans(source, "paired_quotes")])
        analysis = analyze_outer_quote_regions(source)
        self.assertEqual(
            [('SPOKEN', 'Erster Absatz.'), ('SPOKEN', 'Zweiter Absatz.'),
             ('NARRATOR', 'Danach ging er.')],
            [(row["type"], row["text"]) for row in analysis["regions"]][-3:])
        self.assertEqual([], analysis["repairs"])
        entries = [{"type": "SPOKEN", "text": "A"},
                   {"type": "NARRATOR", "text": ", sagte er."},
                   {"type": "SPOKEN", "text": "B"},
                   {"type": "NARRATOR", "text": ", sagte sie."},
                   {"type": "SPOKEN", "text": "C."},
                   {"type": "SPOKEN", "text": "D."},
                   {"type": "SPOKEN", "text": "E."},
                   {"type": "SPOKEN", "text": "Erster Absatz."},
                   {"type": "SPOKEN", "text": "Zweiter Absatz."},
                   {"type": "NARRATOR", "text": "Danach ging er."}]
        self.assertTrue(
            validate_segment_quality(source, entries)["passed"])

    def test_polish_low_high_inch_mark_matches_main(self):
        # B2 (#2463 r1, finding 1): the new inch decision is scoped to German
        # low-high (`„` closed by `“`). Every Polish `„…”` shape must stay
        # byte-identical to `main`; the analyzer's regions and repairs are
        # pinned in `test_pass_quality.test_polish_low_high_region_matches_main`
        # so the same source is not asserted twice (rev2 nit 8).
        prefix = '\n\n'.join(f'„Witaj{i}”, powiedziała.'
                             for i in range(5)) + '\n\n'
        source = prefix + 'The board is 6“ wide, he said. “Fine,” she said.'
        self.assertEqual(
            ['Witaj0', 'Witaj1', 'Witaj2', 'Witaj3', 'Witaj4', 'Fine,'],
            [source[a:b] for a, b in spoken_spans(source, "paired_quotes")])
        # The review's rev2 reproducer (`„Na 6“”`) and its sibling with a
        # sentence after the stray `”`. `main` pairs the Polish prefix's first
        # `„` with the digit mark, so the pinned span is that merge; the
        # analyzer is what the repair restored, and it is byte-identical too.
        for body, expected in [
                ('„Na 6“” powiedziała.',
                 prefix[1:] + '„Na 6'),
                ('„To ma 6“”. Dalej był tekst.',
                 prefix[1:] + '„To ma 6')]:
            with self.subTest(body=body):
                case = prefix + body
                self.assertEqual(
                    [expected],
                    [case[a:b] for a, b in
                     spoken_spans(case, "paired_quotes")])
        # Rev3 finding 1: the same reproducers without a German/Polish prefix
        # are byte-identical to `main` too. `main` pairs the digit mark as the
        # Polish closer and keeps the following text in the speech. Rev4 nit 4:
        # the spans alone are inert, so assert the analyzer's regions and
        # repairs here too; that makes this test kill the empty-gap mutant
        # (`M_empty_gap`) on its own instead of relying on `test_pass_quality`.
        for body, expected, spoken in [
                ('„Na 6“” powiedziała.', 'Na 6', 'Na 6 powiedziała.'),
                ('„To ma 6“”. Dalej był tekst.', 'To ma 6',
                 'To ma 6. Dalej był tekst.')]:
            with self.subTest(bare=body):
                self.assertEqual(
                    [expected],
                    [body[a:b] for a, b in
                     spoken_spans(body, "paired_quotes")])
                analysis = analyze_outer_quote_regions(body)
                self.assertEqual(
                    [('SPOKEN', spoken)],
                    [(row["type"], row["text"])
                     for row in analysis["regions"]])
                self.assertEqual(
                    ["inferred_missing_close_quote"],
                    [repair["code"] for repair in analysis["repairs"]])

    def test_is_inch_mark_has_one_answer_without_german_low_high(self):
        # L3 (#2463 r1): with no `„` in the text, `is_inch_mark` keeps main's
        # answer; an unrelated later `„` cannot flip the same token.
        for source in ('Er kauft ein 6“ Brett.',
                       'Er kauft ein 6“ Brett.\n\n„Hallo“, sagte er.'):
            with self.subTest(source=source):
                self.assertFalse(dialogue_spans.is_inch_mark(
                    source, 14, '“'))
                self.assertFalse(dialogue_spans.is_inch_mark(
                    source, 14, '“', True, opener='„'))

    def test_unrelated_german_speech_in_the_same_paragraph_keeps_the_token(self):
        # L4 (#2463 rev2 finding 3, mutant M_de_stack): the digit mark is
        # outside any open speech (the earlier `„A“` closed), so a `“` later
        # in the SAME paragraph must not make it an inch mark. Deleting
        # `de_stack` from the inch branch flips this token and is killed here;
        # the L3 test only puts the unrelated `„` in a later paragraph, where
        # the paragraph/segment key hides the same bug.
        source = '„A“ und 6“ breit und Ende“'
        for inside in (False, True):
            with self.subTest(inside=inside):
                self.assertFalse(dialogue_spans.is_inch_mark(
                    source, 9, '“', inside, opener='„'))
        self.assertEqual(
            ['A'],
            [source[a:b] for a, b in spoken_spans(source, "paired_quotes")])
        self.assertEqual(
            [('SPOKEN', 'A'), ('NARRATOR', 'und 6'),
             ('SPOKEN', 'breit und Ende')],
            [(row["type"], row["text"]) for row in
             analyze_outer_quote_regions(source)["regions"]])

    def test_a_digit_closer_that_is_not_a_measurement_closes_the_speech(self):
        # L4 (#2463 rev2 finding 3, mutant M_measurement_always): the only
        # closer ahead of `6“` is another digit-adjacent `“`, and `lang 8“`
        # is not a measurement continuation, so the speech must close at
        # `6“` exactly as on `main`. Accepting the digit closer
        # unconditionally keeps the speech to the second mark.
        source = '„Es ist 6“ lang 8“'
        self.assertEqual(
            ['Es ist 6'],
            [source[a:b] for a, b in spoken_spans(source, "paired_quotes")])
        self.assertEqual(
            [('SPOKEN', 'Es ist 6'), ('NARRATOR', 'lang 8')],
            [(row["type"], row["text"]) for row in
             analyze_outer_quote_regions(source)["regions"]])
        self.assertFalse(dialogue_spans.is_inch_mark(
            source, 9, '“', True, opener='„'))

    def test_a_dropped_german_opener_keeps_mains_reading(self):
        # L2 (#2463 r1, rev2 finding 2): a sentence end followed by more words
        # between the digit-adjacent `“` and the later `“` is dropped-opener
        # narration, not a measurement, so the speech closes at `6“` exactly
        # as on `main`. The sentence end is recognised with or without
        # whitespace after the punctuation.
        cases = [
            ('„Seite 6“ sagte er. Komm“, sagte sie.',
             [('SPOKEN', 'Seite 6'), ('NARRATOR', 'sagte er. Komm'),
              ('SPOKEN', ', sagte sie.')]),
            ('„Seite 6“ sagte er. Ja“, meinte sie.',
             [('SPOKEN', 'Seite 6'), ('NARRATOR', 'sagte er. Ja'),
              ('SPOKEN', ', meinte sie.')]),
            ('„Seite 6“ sagte er.Komm“, sagte sie.',
             [('SPOKEN', 'Seite 6'), ('NARRATOR', 'sagte er.Komm'),
              ('SPOKEN', ', sagte sie.')]),
            ('„Seite 6“ sagte er!Komm“, sagte sie.',
             [('SPOKEN', 'Seite 6'), ('NARRATOR', 'sagte er!Komm'),
              ('SPOKEN', ', sagte sie.')]),
            ('„Seite 6“ sagte er?Komm“, sagte sie.',
             [('SPOKEN', 'Seite 6'), ('NARRATOR', 'sagte er?Komm'),
              ('SPOKEN', ', sagte sie.')]),
            # Rev3 finding 2: the next speech's opening `“` may sit between
            # the sentence end and its first word, with or without a space.
            # main closes at `6“`; the guard must see the sentence end there.
            ('„Seite 6“ sagte er. “Komm“, sagte sie.',
             [('SPOKEN', 'Seite 6'), ('NARRATOR', 'sagte er.'),
              ('SPOKEN', 'Komm, sagte sie.')]),
            ('„Seite 6“ sagte er.“Komm“, sagte sie.',
             [('SPOKEN', 'Seite 6'), ('NARRATOR', 'sagte er.'),
              ('SPOKEN', 'Komm, sagte sie.')]),
            # Rev4 low 1: the opening quote can be glued to the sentence end
            # (so it is the lookahead's target) and be followed by any amount
            # of whitespace before the next word. A fixed window stopped one
            # character short and still merged the narration.
            ('„Seite 6“ sagte er.“ Komm“, sagte sie.',
             [('SPOKEN', 'Seite 6'), ('NARRATOR', 'sagte er.'),
              ('SPOKEN', 'Komm, sagte sie.')]),
            ('„Seite 6“ sagte er.“  Komm“, sagte sie.',
             [('SPOKEN', 'Seite 6'), ('NARRATOR', 'sagte er.'),
              ('SPOKEN', 'Komm, sagte sie.')]),
            ('„Seite 6“ sagte er.“\tKomm“, sagte sie.',
             [('SPOKEN', 'Seite 6'), ('NARRATOR', 'sagte er.'),
              ('SPOKEN', 'Komm, sagte sie.')]),
            ('„Seite 6“ sagte er.“\nKomm“, sagte sie.',
             [('SPOKEN', 'Seite 6'), ('NARRATOR', 'sagte er.'),
              ('SPOKEN', 'Komm, sagte sie.')]),
            ('„Seite 6“ sagte er!“ Komm“, sagte sie.',
             [('SPOKEN', 'Seite 6'), ('NARRATOR', 'sagte er!'),
              ('SPOKEN', 'Komm, sagte sie.')]),
            ('„Seite 6“ sagte er?“  Komm“, sagte sie.',
             [('SPOKEN', 'Seite 6'), ('NARRATOR', 'sagte er?'),
              ('SPOKEN', 'Komm, sagte sie.')]),
            ('„Seite 6“ sagte er…“\nKomm“, sagte sie.',
             [('SPOKEN', 'Seite 6'), ('NARRATOR', 'sagte er…'),
              ('SPOKEN', 'Komm, sagte sie.')]),
            # Rev5 low 1: the next speech's closing quote can itself be
            # digit-adjacent (a speech that ends in a number). The guard now
            # looks between the digit mark and the closer that really ends the
            # speech, so these fall back to main exactly like the plain forms.
            ('„Seite 6“ sagte er.“ Ich zähle bis 8“ sagte sie.',
             [('SPOKEN', 'Seite 6'), ('NARRATOR', 'sagte er.'),
              ('SPOKEN', 'Ich zähle bis 8 sagte sie.')]),
            ('„Seite 6“ sagte er.“  Ich zähle bis 8“ sagte sie.',
             [('SPOKEN', 'Seite 6'), ('NARRATOR', 'sagte er.'),
              ('SPOKEN', 'Ich zähle bis 8 sagte sie.')]),
            ('„Seite 6“ sagte er.“\nIch zähle bis 8“ sagte sie.',
             [('SPOKEN', 'Seite 6'), ('NARRATOR', 'sagte er.'),
              ('SPOKEN', 'Ich zähle bis 8 sagte sie.')]),
            ('„Seite 6“ sagte er.“ 8“',
             [('SPOKEN', 'Seite 6'), ('NARRATOR', 'sagte er.'),
              ('SPOKEN', '8')]),
            ('„Seite 6“ sagte er.“8“',
             [('SPOKEN', 'Seite 6'), ('NARRATOR', 'sagte er.'),
              ('SPOKEN', '8')]),
        ]
        for source, expected in cases:
            with self.subTest(source=source):
                self.assertEqual(
                    expected,
                    [(row["type"], row["text"]) for row in
                     analyze_outer_quote_regions(source)["regions"]])

    def test_a_sentence_end_before_a_dash_bracket_or_second_quote_keeps_mains_reading(self):
        # Rev6 Low 1: the r5 regex needed a word right after the sentence end,
        # so a dash, bracket, parenthesis or second quote before the word hid
        # it and narration stayed SPOKEN. The r6 rule counts ANY `.`, `!`, `?`
        # or `…` between the digit mark and the closer, whatever follows it;
        # only the terminal run immediately before the closer is exempt. All
        # of these are byte-identical to `main`.
        cases = [
            ('„Seite 6“ sagte er. – Komm“, sagte sie.',
             [('SPOKEN', 'Seite 6'), ('NARRATOR', 'sagte er. – Komm'),
              ('SPOKEN', ', sagte sie.')]),
            ('„Seite 6“ sagte er. — Komm“, sagte sie.',
             [('SPOKEN', 'Seite 6'), ('NARRATOR', 'sagte er. — Komm'),
              ('SPOKEN', ', sagte sie.')]),
            ('„Seite 6“ sagte er! – Komm“, sagte sie.',
             [('SPOKEN', 'Seite 6'), ('NARRATOR', 'sagte er! – Komm'),
              ('SPOKEN', ', sagte sie.')]),
            ('„Seite 6“ sagte er? – Komm“, sagte sie.',
             [('SPOKEN', 'Seite 6'), ('NARRATOR', 'sagte er? – Komm'),
              ('SPOKEN', ', sagte sie.')]),
            ('„Seite 6“ sagte er… – Komm“, sagte sie.',
             [('SPOKEN', 'Seite 6'), ('NARRATOR', 'sagte er… – Komm'),
              ('SPOKEN', ', sagte sie.')]),
            ('„Seite 6“ sagte er. (Komm)“, sagte sie.',
             [('SPOKEN', 'Seite 6'), ('NARRATOR', 'sagte er. (Komm)'),
              ('SPOKEN', ', sagte sie.')]),
            # The `.)` shape from rev5 nit 3.
            ('„Seite 6“ sagte er.)Komm“, sagte sie.',
             [('SPOKEN', 'Seite 6'), ('NARRATOR', 'sagte er.)Komm'),
              ('SPOKEN', ', sagte sie.')]),
            ('„Seite 6“ sagte er. [Komm]“, sagte sie.',
             [('SPOKEN', 'Seite 6'), ('NARRATOR', 'sagte er. [Komm]'),
              ('SPOKEN', ', sagte sie.')]),
            ('„Seite 6“ sagte er. »Komm“, sagte sie.',
             [('SPOKEN', 'Seite 6'), ('NARRATOR', 'sagte er.'),
              ('SPOKEN', 'Komm, sagte sie.')]),
            # A second quote character after the sentence end.
            ('„Seite 6“ sagte er.“ “Komm“, sagte sie.',
             [('SPOKEN', 'Seite 6'), ('NARRATOR', 'sagte er.'),
              ('SPOKEN', 'Komm, sagte sie.')]),
            # No further speech: the whole remainder is narration.
            ('„Seite 6“ sagte er. – Komm“',
             [('SPOKEN', 'Seite 6'), ('NARRATOR', 'sagte er. – Komm')]),
            ('„Seite 6“ sagte er.)Komm“',
             [('SPOKEN', 'Seite 6'), ('NARRATOR', 'sagte er.)Komm')]),
            ('„Seite 6“ sagte er. [Komm]“',
             [('SPOKEN', 'Seite 6'), ('NARRATOR', 'sagte er. [Komm]')]),
        ]
        for source, expected in cases:
            with self.subTest(source=source):
                self.assertEqual(
                    expected,
                    [(row["type"], row["text"]) for row in
                     analyze_outer_quote_regions(source)["regions"]])

    def test_a_terminal_run_with_whitespace_before_the_closer_keeps_the_inch(self):
        # The exemption covers the run of terminal punctuation plus optional
        # whitespace directly before the closer, so a space or tab between the
        # speech's own full stop and its closer does not abstain.
        cases = [
            ('„Es ist 6“ breit. “',
             [('SPOKEN', 'Es ist 6“ breit.')]),
            ('„Ein 6“ Brett. “',
             [('SPOKEN', 'Ein 6“ Brett.')]),
            ('„Es ist 6“ breit.\t“',
             [('SPOKEN', 'Es ist 6“ breit.')]),
            ('„Es ist 6“ breit. “ Dann ging er.',
             [('SPOKEN', 'Es ist 6“ breit.'), ('NARRATOR', 'Dann ging er.')]),
        ]
        for source, expected in cases:
            with self.subTest(source=source):
                self.assertEqual(
                    expected,
                    [(row["type"], row["text"]) for row in
                     analyze_outer_quote_regions(source)["regions"]])

    def test_a_speech_tag_directly_before_the_closer_reads_as_speech(self):
        # Rev6 nit 2, an accepted limit shared with `„Ein 6“ Brett.“`: a
        # sentence whose only content is a speech tag directly before the
        # closer has exactly the shape of a real inch mark followed by the
        # speech's own end, so no syntactic rule in this design separates
        # them. The inch reading is kept and the tag stays SPOKEN. Pinned so
        # the Limits entry in the PR body stays true.
        cases = [
            ('„Seite 6“ sagte er.“',
             [('SPOKEN', 'Seite 6“ sagte er.')]),
            ('„Seite 6“ sagte er!“',
             [('SPOKEN', 'Seite 6“ sagte er!')]),
            ('„Seite 6“ sagte er?“',
             [('SPOKEN', 'Seite 6“ sagte er?')]),
            ('„Seite 6“ sagte er…“',
             [('SPOKEN', 'Seite 6“ sagte er…')]),
            ('„Seite 6“ sagte er.“ „Komm“, sagte sie.',
             [('SPOKEN', 'Seite 6“ sagte er.'), ('SPOKEN', 'Komm'),
              ('NARRATOR', ', sagte sie.')]),
            ('„Seite 6“ sagte er!“ „Komm“, sagte sie.',
             [('SPOKEN', 'Seite 6“ sagte er!'), ('SPOKEN', 'Komm'),
              ('NARRATOR', ', sagte sie.')]),
            # Rev7 nit 10: the same exemption admits the whitespace tag forms
            # (a space or newline between the tag's period and the closer).
            ('„Seite 6“ sagte er. “',
             [('SPOKEN', 'Seite 6“ sagte er.')]),
            ('„Seite 6“ sagte er.\n“',
             [('SPOKEN', 'Seite 6“ sagte er.')]),
            # Rev7 Low 2 extends the same ambiguity one step: the tag's own
            # sentence end sits before the last closer of the segment, so the
            # walk ends the speech at the nearer closer and the tag stays
            # SPOKEN. Disclosed in the Limits; `main` splits here.
            ('„Seite 6“ sagte er.“ Komm.“',
             [('SPOKEN', 'Seite 6“ sagte er.'), ('NARRATOR', 'Komm.')]),
        ]
        for source, expected in cases:
            with self.subTest(source=source):
                self.assertEqual(
                    expected,
                    [(row["type"], row["text"]) for row in
                     analyze_outer_quote_regions(source)["regions"]])

    def test_the_guard_is_a_no_op_when_the_nearest_closer_ends_the_speech(self):
        # Rev5 nit 2: a later plain closer that belongs to another sentence
        # (`Komm“` after `Dann sagte er.`) must not turn the real closer into a
        # dropped opener. The rev4 head kept these inch marks; the r4 extension
        # reverted them to main. The one rule keeps them again.
        for source, expected in [
                ('„Ein 6“ Brett.“ Dann sagte er. Komm“ sagte sie.',
                 [('SPOKEN', 'Ein 6“ Brett.'),
                  ('NARRATOR', 'Dann sagte er. Komm'),
                  ('SPOKEN', 'sagte sie.')]),
                ('„Ein 6“ Brett.“ Dann sagte er noch etwas. Komm“ sagte sie.',
                 [('SPOKEN', 'Ein 6“ Brett.'),
                  ('NARRATOR', 'Dann sagte er noch etwas. Komm'),
                  ('SPOKEN', 'sagte sie.')]),
                # The sentence end that separates the nearer closer from the
                # later mark can itself have lost its space (`.Komm`).
                ('„Ein 6“ Brett.“ Dann sagte er.Komm“ sagte sie.',
                 [('SPOKEN', 'Ein 6“ Brett.'),
                  ('NARRATOR', 'Dann sagte er.Komm'),
                  ('SPOKEN', 'sagte sie.')]),
                # The later speech's dropped opening quote sits behind a `“`
                # that is opener-shaped, so the nearer closer is still the one
                # that ends the speech; the sentence end before the next word
                # is seen through that quote (`. “Komm`).
                ('„Ein 6“ Brett.“ Dann sagte er. “Komm“ sagte sie.',
                 [('SPOKEN', 'Ein 6“ Brett.'),
                  ('NARRATOR', 'Dann sagte er.'),
                  ('SPOKEN', 'Komm sagte sie.')]),
        ]:
            with self.subTest(source=source):
                self.assertEqual(
                    expected,
                    [(row["type"], row["text"]) for row in
                     analyze_outer_quote_regions(source)["regions"]])

    def test_a_sentence_end_before_a_nearer_closer_that_opens_a_quote_keeps_the_inch(self):
        # Rev7 Low 2 replaces the r5/r6 nearer-closer abstention for this
        # shape. The walk asks the guard's sentence-end question, so a
        # sentence end in the text between two closer marks (`Dann sagte
        # er.`) is seen even when its punctuation sits directly before the
        # nearer closer, and the nearer closer ends this speech. The later
        # mark then opens the next speech (`Komm`), which is the reading
        # `main` cannot produce.
        for source, expected in [
                ('„Ein 6“ Brett.“ Dann sagte er.“ Komm“ sagte sie.',
                 [('SPOKEN', 'Ein 6“ Brett.'), ('NARRATOR', 'Dann sagte er.'),
                  ('SPOKEN', 'Komm sagte sie.')]),
                ('„Ein 6“ Brett.“ Dann sagte er!“ Komm“ sagte sie.',
                 [('SPOKEN', 'Ein 6“ Brett.'), ('NARRATOR', 'Dann sagte er!'),
                  ('SPOKEN', 'Komm sagte sie.')]),
                ('„Ein 6“ Brett.“ Dann.“ Komm“ sagte sie.',
                 [('SPOKEN', 'Ein 6“ Brett.'), ('NARRATOR', 'Dann.'),
                  ('SPOKEN', 'Komm sagte sie.')]),
                # The later mark closes nothing: the narration's own period
                # sits directly before it, so the sentence end between the
                # closers keeps the inch and the trailing `“` is stray.
                ('„Ein 6“ Brett.“ Dann sagte er.“',
                 [('SPOKEN', 'Ein 6“ Brett.'), ('NARRATOR', 'Dann sagte er.')]),
        ]:
            with self.subTest(source=source):
                self.assertEqual(
                    expected,
                    [(row["type"], row["text"]) for row in
                     analyze_outer_quote_regions(source)["regions"]])

    def test_a_sentence_end_before_every_separator_keeps_the_inch(self):
        # Rev7 Low 2, the separator matrix: `„Ein 6“ Brett.“ Dann sagte er`
        # + a sentence end + the separator + `Komm“`. The walk must see the
        # sentence end through every separator -- dash, bracket, parenthesis,
        # bracket, guillemet, slash, semicolon and a second `“` -- so the
        # closer after `Brett.` ends the speech and the inch is kept. Before
        # r7 the word-required regex hid the sentence end and the inch was
        # abandoned for the last nine shapes.
        for source, expected in [
                ('„Ein 6“ Brett.“ Dann sagte er. Komm“ sagte sie.',
                 [('SPOKEN', 'Ein 6“ Brett.'),
                  ('NARRATOR', 'Dann sagte er. Komm'), ('SPOKEN', 'sagte sie.')]),
                ('„Ein 6“ Brett.“ Dann sagte er.Komm“ sagte sie.',
                 [('SPOKEN', 'Ein 6“ Brett.'),
                  ('NARRATOR', 'Dann sagte er.Komm'), ('SPOKEN', 'sagte sie.')]),
                ('„Ein 6“ Brett.“ Dann sagte er! Komm“ sagte sie.',
                 [('SPOKEN', 'Ein 6“ Brett.'),
                  ('NARRATOR', 'Dann sagte er! Komm'), ('SPOKEN', 'sagte sie.')]),
                ('„Ein 6“ Brett.“ Dann sagte er? Komm“ sagte sie.',
                 [('SPOKEN', 'Ein 6“ Brett.'),
                  ('NARRATOR', 'Dann sagte er? Komm'), ('SPOKEN', 'sagte sie.')]),
                ('„Ein 6“ Brett.“ Dann sagte er… Komm“ sagte sie.',
                 [('SPOKEN', 'Ein 6“ Brett.'),
                  ('NARRATOR', 'Dann sagte er… Komm'), ('SPOKEN', 'sagte sie.')]),
                ('„Ein 6“ Brett.“ Dann sagte er. – Komm“ sagte sie.',
                 [('SPOKEN', 'Ein 6“ Brett.'),
                  ('NARRATOR', 'Dann sagte er. – Komm'), ('SPOKEN', 'sagte sie.')]),
                ('„Ein 6“ Brett.“ Dann sagte er. — Komm“ sagte sie.',
                 [('SPOKEN', 'Ein 6“ Brett.'),
                  ('NARRATOR', 'Dann sagte er. — Komm'), ('SPOKEN', 'sagte sie.')]),
                ('„Ein 6“ Brett.“ Dann sagte er. (Komm“ sagte sie.',
                 [('SPOKEN', 'Ein 6“ Brett.'),
                  ('NARRATOR', 'Dann sagte er. (Komm'), ('SPOKEN', 'sagte sie.')]),
                ('„Ein 6“ Brett.“ Dann sagte er.)Komm“ sagte sie.',
                 [('SPOKEN', 'Ein 6“ Brett.'),
                  ('NARRATOR', 'Dann sagte er.)Komm'), ('SPOKEN', 'sagte sie.')]),
                ('„Ein 6“ Brett.“ Dann sagte er. [Komm“ sagte sie.',
                 [('SPOKEN', 'Ein 6“ Brett.'),
                  ('NARRATOR', 'Dann sagte er. [Komm'), ('SPOKEN', 'sagte sie.')]),
                ('„Ein 6“ Brett.“ Dann sagte er. »Komm“ sagte sie.',
                 [('SPOKEN', 'Ein 6“ Brett.'), ('NARRATOR', 'Dann sagte er.'),
                  ('SPOKEN', 'Komm sagte sie.')]),
                ('„Ein 6“ Brett.“ Dann sagte er.“ Komm“ sagte sie.',
                 [('SPOKEN', 'Ein 6“ Brett.'), ('NARRATOR', 'Dann sagte er.'),
                  ('SPOKEN', 'Komm sagte sie.')]),
                ('„Ein 6“ Brett.“ Dann sagte er.  “Komm“ sagte sie.',
                 [('SPOKEN', 'Ein 6“ Brett.'), ('NARRATOR', 'Dann sagte er.'),
                  ('SPOKEN', 'Komm sagte sie.')]),
                ('„Ein 6“ Brett.“ Dann sagte er.\n“Komm“ sagte sie.',
                 [('SPOKEN', 'Ein 6“ Brett.'), ('NARRATOR', 'Dann sagte er.'),
                  ('SPOKEN', 'Komm sagte sie.')]),
                ('„Ein 6“ Brett.“ Dann sagte er. /Komm“ sagte sie.',
                 [('SPOKEN', 'Ein 6“ Brett.'),
                  ('NARRATOR', 'Dann sagte er. /Komm'), ('SPOKEN', 'sagte sie.')]),
                ('„Ein 6“ Brett.“ Dann sagte er. ; Komm“ sagte sie.',
                 [('SPOKEN', 'Ein 6“ Brett.'),
                  ('NARRATOR', 'Dann sagte er. ; Komm'), ('SPOKEN', 'sagte sie.')]),
        ]:
            with self.subTest(source=source):
                self.assertEqual(
                    expected,
                    [(row["type"], row["text"]) for row in
                     analyze_outer_quote_regions(source)["regions"]])

    def test_the_guard_skips_a_later_mark_that_is_a_measurement(self):
        # A later digit-adjacent `“` whose unit word finishes the measurement
        # (`8“ wide`, at the end of the text) is narration, not the closer of a
        # later quote, so it does not extend the guard past the real closer.
        source = '„It is 6“ wide.“ Dann war es 8“ wide'
        self.assertEqual(
            [('SPOKEN', 'It is 6“ wide.'), ('NARRATOR', 'Dann war es 8'),
             ('SPOKEN', 'wide')],
            [(row["type"], row["text"]) for row in
             analyze_outer_quote_regions(source)["regions"]])

    def test_the_guard_gives_up_a_measurement_before_a_later_digit_closer(self):
        # Accepted loss of the stricter rule (rev5 low 1): when the nearest
        # closer ends the speech and the only mark after it is a digit-adjacent
        # `8“`, the rule cannot tell that `8“ breit` measures without a German
        # unit list, so it abstains and keeps main's pairing. Pinned so the
        # trade-off is deliberate, not a silent regression.
        for source, expected in [
                ('„Ein 6“ Brett.“ Dann war es 8“ breit.',
                 [('SPOKEN', 'Ein 6'), ('NARRATOR', 'Brett.'),
                  ('SPOKEN', 'Dann war es 8 breit.')]),
                ('„Ein 6“ Brett.“ Dann war es 8“ breit. Er ging.',
                 [('SPOKEN', 'Ein 6'), ('NARRATOR', 'Brett.'),
                  ('SPOKEN', 'Dann war es 8 breit. Er ging.')]),
        ]:
            with self.subTest(source=source):
                self.assertEqual(
                    expected,
                    [(row["type"], row["text"]) for row in
                     analyze_outer_quote_regions(source)["regions"]])

    def test_the_guard_abstains_ahead_of_a_clause_separator_like_main(self):
        # Rev7 Low 1: a comma, colon, semicolon, en or em dash between the
        # digit mark and the closer is a clause boundary, so the gap is
        # narration the source dropped an opener for. The guard abstains on
        # every one and keeps `main`'s pairing -- byte-identical to `main`,
        # where the r6 head merged the narration into SPOKEN. A bare hyphen
        # counts only with whitespace on one side of it.
        for source, expected in [
                ('„Seite 6“ sagte er, Komm“, sagte sie.',
                 [('SPOKEN', 'Seite 6'), ('NARRATOR', 'sagte er, Komm'),
                  ('SPOKEN', ', sagte sie.')]),
                ('„Seite 6“ sagte er: Komm“, sagte sie.',
                 [('SPOKEN', 'Seite 6'), ('NARRATOR', 'sagte er: Komm'),
                  ('SPOKEN', ', sagte sie.')]),
                ('„Seite 6“ sagte er; Komm“, sagte sie.',
                 [('SPOKEN', 'Seite 6'), ('NARRATOR', 'sagte er; Komm'),
                  ('SPOKEN', ', sagte sie.')]),
                ('„Seite 6“ sagte er – Komm“, sagte sie.',
                 [('SPOKEN', 'Seite 6'), ('NARRATOR', 'sagte er – Komm'),
                  ('SPOKEN', ', sagte sie.')]),
                ('„Seite 6“ sagte er — Komm“, sagte sie.',
                 [('SPOKEN', 'Seite 6'), ('NARRATOR', 'sagte er — Komm'),
                  ('SPOKEN', ', sagte sie.')]),
                ('„Seite 6“ sagte er - Komm“, sagte sie.',
                 [('SPOKEN', 'Seite 6'), ('NARRATOR', 'sagte er - Komm'),
                  ('SPOKEN', ', sagte sie.')]),
                # Whitespace on ONE side of the hyphen is enough.
                ('„Seite 6“ sagte er -Komm“, sagte sie.',
                 [('SPOKEN', 'Seite 6'), ('NARRATOR', 'sagte er -Komm'),
                  ('SPOKEN', ', sagte sie.')]),
                ('„Seite 6“ sagte er- Komm“, sagte sie.',
                 [('SPOKEN', 'Seite 6'), ('NARRATOR', 'sagte er- Komm'),
                  ('SPOKEN', ', sagte sie.')]),
                # The paragraph bound still decides the first speech. The
                # incomplete second quote cannot take Komm as a label (#2771).
                ('„Seite 6“ sagte er.“\n\nKomm“, sagte sie.',
                 [('SPOKEN', 'Seite 6“ sagte er.'), ('NARRATOR', 'Komm'),
                  ('SPOKEN', ', sagte sie.')]),
        ]:
            with self.subTest(source=source):
                self.assertEqual(
                    expected,
                    [(row["type"], row["text"]) for row in
                     analyze_outer_quote_regions(source)["regions"]])

    def test_the_guard_abstains_when_the_gap_holds_no_word(self):
        # Rev7 Low 1: a gap with no word character at all is not one speech
        # holding a measurement. `„Seite 6“:“` and `„Seite 6“,“` are caught by
        # the clause-separator rule as well, but `„Es ist 6““` has an empty
        # gap between two `“` marks -- the r3 empty-gap rule only ignored a
        # following `”` (the Polish shape), so this one needs the word rule.
        # All three now equal `main`.
        for source, expected in [
                ('„Seite 6“:“',
                 [('SPOKEN', 'Seite 6'), ('NARRATOR', ':')]),
                ('„Seite 6“,“',
                 [('SPOKEN', 'Seite 6'), ('NARRATOR', ',')]),
                ('„Es ist 6““',
                 [('SPOKEN', 'Es ist 6')]),
        ]:
            with self.subTest(source=source):
                self.assertEqual(
                    expected,
                    [(row["type"], row["text"]) for row in
                     analyze_outer_quote_regions(source)["regions"]])

    def test_the_no_separator_dropped_opener_keeps_the_inch_as_a_limit(self):
        # Rev7 Low 1, disclosed in the Limits: with no clause separator and no
        # sentence end before the closer, the shape cannot be told apart from
        # a real inch mark (`„Ein 6“ Brett.“`), so the inch reading is kept and
        # the narration is merged into the speech, unlike `main`.
        for source, expected in [
                ('„Seite 6“ sagte er Komm.“',
                 [('SPOKEN', 'Seite 6“ sagte er Komm.')]),
                # A hyphen glued to both words is a compound, not a
                # separator, so this is the same disclosed class.
                ('„Seite 6“ sagte er-Brett“, sagte sie.',
                 [('SPOKEN', 'Seite 6“ sagte er-Brett'),
                  ('NARRATOR', ', sagte sie.')]),
                # The nearer-closer sub-shape (rev8 nit 3): the glued closer
                # after `er` is a plain closer, a sentence ends after it, so
                # the walk keeps `sagte er` inside SPOKEN exactly as the
                # unglued `„Seite 6“ sagte er“` shape above. `main` and the
                # rev6 head keep `sagte er` as NARRATOR; this is the same
                # no-separator ambiguity, now named in the Limits.
                ('„Seite 6“ sagte er“Komm.“ Dann ging er.“',
                 [('SPOKEN', 'Seite 6“ sagte er'), ('NARRATOR', 'Komm.'),
                  ('SPOKEN', 'Dann ging er.')]),
        ]:
            with self.subTest(source=source):
                self.assertEqual(
                    expected,
                    [(row["type"], row["text"]) for row in
                     analyze_outer_quote_regions(source)["regions"]])

    def test_the_guard_abstains_when_an_unpaired_nested_quote_opens_before_the_closer(self):
        # Rev7: an inch reading must not span an UNPAIRED nested quote. When
        # an opener-shaped `“` with no `”` partner sits between the digit mark
        # and the closer, the nearer closer belongs to that nested quote, and
        # keeping the inch would swallow it into SPOKEN. The nested-opener
        # rule abstains and keeps head's/main's pairing (rev8 Low 1 narrowed
        # it: a nested quotation paired with `”` now keeps the inch).
        for source, expected in [
                ('„Seite 6“ sagte er “Komm.“ Dann ging er.“',
                 [('SPOKEN', 'Seite 6'), ('NARRATOR', 'sagte er'),
                  ('SPOKEN', 'Komm. Dann ging er.')]),
                ('„Seite 6“ sagte er “Komm.“',
                 [('SPOKEN', 'Seite 6'), ('NARRATOR', 'sagte er'),
                  ('SPOKEN', 'Komm.')]),
                # A paired nested quotation does not excuse a later UNPAIRED
                # opener in the same gap: the walk scans every nested opener,
                # not only the first. Brett stays audible before the term (#2771).
                ('„Ein 6“ Brett “Zitat” und “Komm“ lang“ sagte er.',
                 [('SPOKEN', 'Ein 6'), ('NARRATOR', 'Brett'), ('SPOKEN', 'Zitat'),
                  ('NARRATOR', 'und'), ('SPOKEN', 'Komm lang sagte er.')]),
        ]:
            with self.subTest(source=source):
                self.assertEqual(
                    expected,
                    [(row["type"], row["text"]) for row in
                     analyze_outer_quote_regions(source)["regions"]])

    def test_a_paired_nested_english_quotation_keeps_the_inch(self):
        # Rev8 Low 1: rev7 abstained whenever ANY opener-shaped `“` lay
        # before the closer, which lost a real inch mark when the speech held
        # an English quotation `“…”`. A nested opener whose own `”` closes it
        # before the closer is contained in the measured speech, so the inch
        # is kept — the reading the rev6 head had.
        for source, expected in [
                ('„Ein 6“ Brett “Mahagoni” lang“ sagte er.',
                 [('SPOKEN', 'Ein 6“ Brett Mahagoni lang'),
                  ('NARRATOR', 'sagte er.')]),
                ('„Es ist 6“ breit “Mahagoni” lang“ sagte er.',
                 [('SPOKEN', 'Es ist 6“ breit Mahagoni lang'),
                  ('NARRATOR', 'sagte er.')]),
                ('„Das Brett ist 6“ dick “Eiche” breit“ sagte er.',
                 [('SPOKEN', 'Das Brett ist 6“ dick Eiche breit'),
                  ('NARRATOR', 'sagte er.')]),
                ('„Ein 6“ Brett “zitiert” lang“ sagte er.',
                 [('SPOKEN', 'Ein 6“ Brett zitiert lang'),
                  ('NARRATOR', 'sagte er.')]),
                ('„Es ist 6“ breit “zitiert”“',
                 [('SPOKEN', 'Es ist 6“ breit zitiert')]),
                ('„Es ist 6“ breit “zitiert” und“',
                 [('SPOKEN', 'Es ist 6“ breit zitiert und')]),
        ]:
            with self.subTest(source=source):
                self.assertEqual(
                    expected,
                    [(row["type"], row["text"]) for row in
                     analyze_outer_quote_regions(source)["regions"]])

    def test_a_glued_empty_nested_pair_is_asked_the_german_pairing_question(self):
        # #2474 (M08): `holds_nested_opener` excuses a nested `“` only when
        # `can_close_german` says it cannot close the German speech. A `“`
        # glued to `”` CAN close it (`„…“”`), so `“”` in the gap is a dropped
        # closer, not a contained quotation, and the inch reading abstains.
        # Asking "is the partner a `”`?" instead excuses it and keeps the
        # inch; only this degenerate empty pair tells the two apart. The
        # `“Mahagoni”` control must keep its inch under both readings.
        for source, expected, inches in [
                ('„Es ist 6“ Brett “” lang“ sagte er.', ['Es ist 6'], set()),
                ('„Es ist 6“ Brett “Mahagoni” lang“ sagte er.',
                 ['Es ist 6“ Brett “Mahagoni” lang'], {9}),
        ]:
            with self.subTest(source=source):
                self.assertEqual(
                    inches, dialogue_spans.classify_german_high_marks(source)[2])
                self.assertEqual(
                    expected,
                    [source[a:b] for a, b in
                     spoken_spans(source, "paired_quotes")])

    def test_a_sentence_end_inside_a_paired_nested_quote_still_abstains(self):
        # Rev8 Low 1: pairing only excuses the nested opener. A sentence end
        # inside the paired quotation is still a sentence end in the gap, so
        # the inch reading abstains exactly as for any other mid-speech
        # period. Keep the noun before the lowercase quotation in narration
        # rather than dropping it as a printed cue (#2972).
        for source, expected in [
                ('„Ein 6“ Brett “zitiert.”“',
                 [('SPOKEN', 'Ein 6'), ('NARRATOR', 'Brett'), ('SPOKEN', 'zitiert.')]),
                ('„Ein 6“ Brett “zitiert.” Dann.“',
                 [('SPOKEN', 'Ein 6'), ('NARRATOR', 'Brett'), ('SPOKEN', 'zitiert.'),
                  ('NARRATOR', 'Dann.')]),
        ]:
            with self.subTest(source=source):
                self.assertEqual(set(), dialogue_spans.classify_german_high_marks(source)[2])
                self.assertEqual(
                    expected,
                    [(row["type"], row["text"]) for row in
                     analyze_outer_quote_regions(source)["regions"]])

    def test_a_digit_mark_with_text_before_a_stray_close_is_nested_english(self):
        # German low-high keeps main's nested-English reading: a `“` followed
        # by `”` with real content between opens an English quote, it does not
        # close the speech, even when the `“` is digit-adjacent. Only the
        # punctuation-only gap (`„We leave at 6“.”`) closes at `6“`. Removing
        # the alnum guard from the analyzer's digit-ended override splits this
        # speech, so the case pins the guard.
        source = ('„Erster Satz.“ sagte sie.\n\n'
                  '„Es ist 6“ breit” sagte er.')
        self.assertEqual(
            ['Erster Satz.', 'Es ist 6'],
            [source[a:b] for a, b in spoken_spans(source, "paired_quotes")])
        self.assertEqual(
            [('SPOKEN', 'Erster Satz.'), ('NARRATOR', 'sagte sie.'),
             ('SPOKEN', 'Es ist 6 breit sagte er.')],
            [(row["type"], row["text"]) for row in
             analyze_outer_quote_regions(source)["regions"]])
        self.assertEqual(
            ["inferred_missing_close_quote"],
            [repair["code"] for repair in
             analyze_outer_quote_regions(source)["repairs"]])

    def test_an_empty_gap_before_a_later_closer_abstains_like_the_analyzer(self):
        # Rev4 nit 3: the analyzer's digit-ended close abstains on an empty
        # gap (`6“”`), but the shared classifier still called the mark an inch
        # when the same paragraph held a later plain closer. The empty gap is
        # the bare Polish `„…”` shape, so the classifier must abstain there
        # too: the inch set stays empty and `main`'s ordinary pairing decides.
        for source, expected in [
                ('„Es ist 6“” breit“ sagte er.', ['Es ist 6']),
                ('„Es ist 6“” und 8“ breit“ sagte er.', ['Es ist 6'])]:
            with self.subTest(source=source):
                _closes, _opens, inches = (
                    dialogue_spans.classify_german_high_marks(source))
                self.assertEqual(set(), inches)
                self.assertEqual(
                    expected,
                    [source[a:b] for a, b in
                     spoken_spans(source, "paired_quotes")])

    def test_the_paragraph_bound_is_used_only_by_the_inch_lookahead(self):
        # M02 (#2463 r1): re-adding the paragraph bound to `can_close_german`
        # leaks the inch lookahead's scope into ordinary pairing. `main` pairs
        # this malformed pair across the blank line and yields no span; the
        # leak marks the padded `“` as an opener and yields a space span.
        source = '„ “A\n\n”'
        self.assertEqual(
            [], [source[a:b] for a, b in
                 spoken_spans(source, "paired_quotes")])

    def test_polish_membership_check_ignores_an_inch_mark(self):
        # L6 (#2463 r1): the Polish `„…”` membership check consults the shared
        # classifier's inch set, so measurement text does not cancel a pair.
        self.assertFalse(dialogue_spans._has_non_inch_high_mark(
            'x6“y"', 1, 4, {2}))
        self.assertTrue(dialogue_spans._has_non_inch_high_mark(
            'x6“y6“z', 1, 6, {2}))

    def test_an_inch_mark_does_not_cancel_a_nested_polish_pair(self):
        # #2474 (M22): the call site IS reachable. A nested `„` whose `”`
        # comes before the outer German closer leaves the outer `„` to the
        # German pass, so the Polish pass sees the inner one; its only `“` is
        # an inch mark, and the pair is kept. Searching for any `“` instead
        # cancels it. A word in place of the digit makes that `“` a real
        # English opener (`“ breit”`), which still cancels the Polish pair
        # under both readings (control: no `(4, 23)`).
        for source, pairs in [
                ('„A „Es ist 6“ breit” sagte er“', [(1, 29), (4, 19)]),
                ('„A „Es ist Sechs“ breit” sagte er“', [(1, 33), (17, 23)]),
        ]:
            with self.subTest(source=source):
                self.assertEqual(
                    pairs, sorted(dialogue_spans._paired_spans(source)))
        # Four German speeches outvote one English speech (#2946).
        # The nested Polish pair still casts no vote (#2668).
        book = ('„X“ a.\n\n„Y“ b.\n\n„Z“ c.\n\n„A „Es ist 6“ breit” sagte er“'
                '\n\n“Hi,” she said.')
        self.assertEqual(['X', 'Y', 'Z', 'A „Es ist 6“ breit” sagte er', 'Hi,'], _spoken_texts(book))
        self.assertEqual(5, dialogue_spans._count_convention_pairs(book))

    def test_a_low_high_majority_survives_below_five_pairs(self):
        for count in (2, 3, 4):
            english = ["A"] * (5 - count)
            german = [str(i) for i in range(1, count + 1)]
            source = '“A” x. ' * len(english) + ' '.join(f'„{n}“ y.' for n in german)
            with self.subTest(count=count):
                self.assertEqual(english + (german if count > 2 else []), _spoken_texts(source))

    def test_three_german_signs_outvote_two_english_speeches(self):
        source = '“Hi,” he said. The signs read „Ausgang“, „Eingang“ and „Kasse“. “Go,” she said.'
        self.assertEqual(['Hi,', 'Ausgang', 'Eingang', 'Kasse', 'Go,'], _spoken_texts(source))
        self.assertEqual('paired_quotes', detect_convention(source))

    def test_crossing_pairs_of_two_conventions_each_count(self):
        # `“I „j” k“` crosses a German pair with an English one; both count,
        # so the German speeches keep their convention.
        source = '„A“ b. „C“ d. „E“ f. „G“ h. “I „j” k“ l.'
        self.assertEqual(['A', 'C', 'E', 'G', 'I „j” k'], _spoken_texts(source))
        self.assertEqual('paired_quotes', detect_convention(source))

    def test_nested_quotes_do_not_vote_against_the_outer_convention(self):
        prefix = '„X“ a.\n\n„Y“ b.\n\n„Z“ c.\n\n'
        for title in ("»Es ist 6«", "»Es ist Sechs«", "Es ist 6"):
            body = f"A {title} breit sagte er"
            book = f"{prefix}„{body}“"
            with self.subTest(title=title):
                self.assertEqual(["X", "Y", "Z", body], _spoken_texts(book))
                self.assertIsNone(detect_convention(book))
        # A nested quote cannot survive as a separate speech if the
        # outer convention is dropped. Give English a majority.
        prefix = '“One” “Two” “Three” “Four” '
        english = ["One", "Two", "Three", "Four"]
        for word in ("6", "Sechs"):
            book = f'{prefix}„A „Es ist {word}“ breit” sagte er“\n\n“Hi,” she said.'
            self.assertEqual(english + ["Hi,"], _spoken_texts(book))
        book = prefix + '„A »title« B“ said. “Read »Hi« here.”'
        self.assertEqual(english + ["Read »Hi« here.", "Hi"],
                         [book[a:b] for a, b in sorted(dialogue_spans._paired_spans(book))])
        # Five separate speeches still establish the convention.
        self.assertEqual("paired_quotes", detect_convention("»Hi« " * 5))
        book = '„A »title« B“ ' * 5 + '»Hi« ' * 5
        self.assertEqual(["A »title« B"] * 5 + ["Hi"] * 5, _spoken_texts(book))

    def test_a_pair_glued_to_a_polish_closer_casts_no_german_vote(self):
        # #2474 (M21): `„6“”` reads as German `„…“` plus a stray `”` or as
        # Polish `„…”` with a measurement inside, so it votes for neither.
        # Tested on the vote itself, not through spans, where the Polish-pair
        # collapse (#2473) hides it. Counting it as German turns each of
        # these into a German win or tie. The control with a clear German
        # pair must stay German, and an ambiguous pair alone must not decide.
        for source, polish in [
                ('„A” b. „Na 6“” e.', True),
                ('„A” b. „C” d. „Na 6“” e. „Na 7“” f. '
                 '„We leave at 6“.” he said.', True),
                ('„A“ b. „Na 6“” e.', False),
                ('„Na 6“” e.', False),
        ]:
            with self.subTest(source=source):
                self.assertIs(
                    polish,
                    dialogue_spans.low_high_closes_with_polish_quote(source))

    def test_german_low_high_fast_path_and_cache_compute_the_same_roles(self):
        # L4 (#2463 r1, rev2 nit 5): the no-`„` fast path and the one-entry
        # cache are performance paths. Compare their answers with independent
        # computations instead of counting scans: a distinct string object
        # holding the same text is a cache miss and must recompute the same
        # sets, and a text with no `„` must answer the empty roles.
        # Rev3 nit 3: the curly-quote sample also pins the fast-path branch's
        # own return value — without it a full scan would call each `“` an
        # English opener, so the empty answer is not literally result-invariant
        # by construction.
        english = 'An English "quote" with no low-high mark.'
        curly = 'An English “quote” with no low-high mark.'
        for sample in (english, curly):
            with self.subTest(sample=sample):
                self.assertEqual(
                    (set(), set(), set()),
                    dialogue_spans.classify_german_high_marks(sample))
        self.assertEqual(
            (set(), set(), set()),
            dialogue_spans.classify_german_high_marks(' ' + english))
        unique = ('„Hallo“ sagte er.\n\n' * 5
                  + 'Dieser Text ist nur fuer den Cache-Test da.')
        first = dialogue_spans.classify_german_high_marks(unique)
        # `(' ' + unique)[1:]` is a new string object with the same characters:
        # the identity cache misses, so this is a second, independent scan.
        other = (' ' + unique)[1:]
        self.assertIsNot(other, unique)
        self.assertEqual(
            first, dialogue_spans.classify_german_high_marks(other))

    def test_german_low_high_inch_mark_keeps_measurement_and_later_speech(self):
        # Gate-8 cases (#2357): a digit-adjacent `“` inside German low-high
        # stays part of the speech while the real closer ends it, without
        # merging narration or dropping later speeches across blank lines.
        prefix = '„A“, sagte er. „B“, sagte sie. „C.“ „D.“ „E.“ '
        expected_prefix = ['A', 'B', 'C.', 'D.', 'E.']
        cases = [
            ('„Es ist 6“ breit“, sagte er. Dann „Komm“, sagte sie.',
             ['Es ist 6“ breit', 'Komm']),
            ('„Es ist 6“ breit“, sagte er.\n\n„Komm“, sagte sie.',
             ['Es ist 6“ breit', 'Komm']),
            ('„Es ist 6“ breit“, sagte er.\n\nEr ging. „Komm“, sagte sie.',
             ['Es ist 6“ breit', 'Komm']),
            ('„Ein 6“ Brett.“ Dann „Komm“, sagte sie.',
             ['Ein 6“ Brett.', 'Komm']),
            ('„Ein 6“ Brett.“\n\n„Komm“, sagte sie.',
             ['Ein 6“ Brett.', 'Komm']),
            ('„Ein 6“ Brett.“\n\nEr ging. „Komm“, sagte sie.',
             ['Ein 6“ Brett.', 'Komm']),
            ('„Er hat 6“ gesagt“, meinte sie. Dann „Komm“, sagte sie.',
             ['Er hat 6“ gesagt', 'Komm']),
            ('„Er hat 6“ gesagt“, meinte sie.\n\n„Komm“, sagte sie.',
             ['Er hat 6“ gesagt', 'Komm']),
            ('„Er hat 6“ gesagt“, meinte sie.\n\nEr ging. „Komm“, sagte sie.',
             ['Er hat 6“ gesagt', 'Komm']),
            ('„It is 6“ wide“ she said. „Fine.“',
             ['It is 6“ wide', 'Fine.']),
            ('„Es ist 6“ und 8“ breit“, sagte er.',
             ['Es ist 6“ und 8“ breit']),
            # Rev7 Low 1: the comma after `breit` is a clause separator, so
            # the inch reading abstains and `main`'s pairing is kept -- the
            # accepted comma loss listed in the Limits.
            ('„Es ist 6“ breit, “Hi” sagte er.“ Dann „Komm“, sagte sie.',
             ['Es ist 6', 'Hi', 'Komm']),
            # Never pair across a paragraph break.
            ('„Das Brett war 6“\n\nUnd noch ein Text.“',
             ['Das Brett war 6']),
            ('„Das Brett war 6“ breit\n\n„Zweiter Satz.“',
             ['Das Brett war 6', 'Zweiter Satz.']),
            # Re-opened multi-paragraph German speech with inch mark in para 2.
            ('„Erster Absatz.\n\n„Zweiter Absatz mit 6“ Brett.“ sagte er.',
             ['Erster Absatz.\n\n„Zweiter Absatz mit 6“ Brett.']),
            # Digit-ended speech followed by a narration measurement or unclosed English.
            ('„Zimmer 5“ sagte er. Das Brett war 8“ breit.',
             ['Zimmer 5']),
            ('„Zimmer 5“ sagte er. “Unclosed English',
             ['Zimmer 5']),
            ('„Zimmer 5“ sagte er. (“Unclosed English',
             ['Zimmer 5']),
            # Inch mark inside German speech followed by an English quote in the same paragraph.
            ('„Es ist 6“ breit“, sagte er. “Hi.”',
             ['Es ist 6“ breit', 'Hi.']),
        ]
        for body, expected_tail in cases:
            with self.subTest(body=body):
                source = prefix + body
                self.assertEqual(expected_prefix + expected_tail,
                                 [source[a:b] for a, b in
                                  spoken_spans(source, "paired_quotes")])
        self.assertTrue(dialogue_spans.is_inch_mark(
            '„Es ist 6“ breit“, sagte er.', 9, '“', True, opener='„'))
        self.assertFalse(dialogue_spans.is_inch_mark(
            '„We leave at 6“.” he said', 14, '“', True, opener='„'))
        # L3 (#2463 r1): without `„` the answer is exactly main's (False), so
        # the already-stripped single-region case is not special-cased.
        self.assertFalse(dialogue_spans.is_inch_mark(
            'Es ist 6“ breit', 8, '“', False))
        self.assertFalse(dialogue_spans.is_inch_mark(
            'Chapter 6“Hello”', 9, '“', False))
        self.assertFalse(dialogue_spans.is_inch_mark(
            'Room 6“ Hello”', 6, '“', False))

    def test_a_later_german_pair_does_not_reopen_the_reply_mark(self):
        # The bracket reply `(“nein”)` must not hold the German speech open
        # even when a later German pair follows (#2318 review, #2357).
        prefix = '„Hallo.“ sagte er.\n\n'
        source = prefix + '„Zimmer 5“ sagte er. (“nein”). „Gut.“ sagte sie.'
        self.assertEqual(['Hallo.', 'Zimmer 5', 'nein', 'Gut.'],
                         [source[a:b] for a, b in
                          spoken_spans(source, "paired_quotes")])
        # In curly high (`“…”`), an opener-shaped closer (`”no”`) later in the
        # paragraph must likewise not hold `“Room 5”` open (#2318).
        curly = '“Hello.” he said.\n\n“Room 5” he said. Later, ”no” came back.'
        self.assertEqual(['Hello.', 'Room 5'],
                         [curly[a:b] for a, b in
                          spoken_spans(curly, "paired_quotes")])

    def test_full_width_inch_mark_keeps_measurement_and_does_not_invert(self):
        # Full-width quotes (`＂…＂`) keep an interior inch mark as text both on
        # its own and when another full-width speech follows (#2318).
        for source, expected in [
                ('＂It is 6＂ wide＂, she said.', ['It is 6＂ wide']),
                ('＂It is 6＂ wide＂, she said. ＂Fine.＂',
                 ['It is 6＂ wide', 'Fine.'])]:
            with self.subTest(source=source):
                self.assertEqual(expected,
                                 [source[a:b] for a, b in
                                  spoken_spans(source, "paired_quotes")])

    def test_a_real_closer_before_a_sentence_end_stays_a_known_limit(self):
        # Known limit, identical on main and head: the shape rule reads a real
        # closer followed directly by `.`/`…`/`'` as an opener, so only the
        # text up to the inch mark is spoken. Fixing it would unpick the rule
        # that lets a reply follow a no-space stop (`he said."...No."`), and
        # the fallback for the German drop does not reach it (#2318 review).
        prefix = '"Hello." he said.\n\n'
        for body, expected in [
                ('"It is 6" wide". She left.', 'It is 6'),
                ('"It is 6" wide"... She left.', 'It is 6'),
                ('"It is 6" wide"\'s fine.', 'It is 6')]:
            with self.subTest(body=body):
                source = prefix + body
                self.assertEqual(['Hello.', expected],
                                 [source[a:b] for a, b in
                                  spoken_spans(source, "paired_quotes")])

    def test_a_continued_speech_is_the_only_reason_to_keep_the_mark(self):
        # The name records the round that added the paragraph-reopen
        # exception; #2318 removed it. A next paragraph that re-opens the same
        # mark reads identically whether the speech continues or a new speaker
        # answers, so it is no evidence, and the digit-preceded mark closes as
        # main has always read it.
        for opener, closer in (('“', '”'), ('"', '"')):
            source = (opener + 'The board is 6' + closer + ' wide and\n\n'
                      + opener + 'it is heavy,' + closer + ' he said.')
            with self.subTest(source=source):
                start = source.index('it is heavy,')
                self.assertEqual(
                    [(1, 1 + len('The board is 6')),
                     (start, start + len('it is heavy,'))],
                    spoken_spans(source, "paired_quotes"))
        # The same break with no measurement word after the digit closes.
        for opener, closer in (('“', '”'), ('"', '"')):
            source = (opener + 'I am 12' + closer + ' she said\n\n'
                      + opener + 'Good,' + closer + ' he said.')
            with self.subTest(source=source):
                start = source.index('Good,')
                self.assertEqual(
                    [(1, 1 + len('I am 12')), (start, start + len('Good,'))],
                    spoken_spans(source, "paired_quotes"))
        # A paragraph beginning with something else is not a continuation,
        # even when the word after the digit is a unit.
        for source in ('“It was 1945” long ago.\n\nHe left.',
                       '"It was 1945" long ago.\n\nHe left.'):
            with self.subTest(source=source):
                self.assertEqual(['It was 1945'],
                                 [source[a:b] for a, b in
                                  spoken_spans(source, "paired_quotes")])
        source = '“It was 1945” long ago.\n\n"Good," he said.'
        self.assertEqual(['It was 1945', 'Good,'],
                         [source[a:b] for a, b in
                          spoken_spans(source, "paired_quotes")])

    def test_measurement_continuation_forms_keep_the_mark(self):
        cases = [
            ('“It is 6” by 8”', 'It is 6” by 8'),
            ('“It is 6”, 8”', 'It is 6”, 8'),
            ('“It is 6” × 8”', 'It is 6” × 8'),
            ('“It is 6” x 8”', 'It is 6” x 8'),
            ('“It is 6” to 8”', 'It is 6” to 8'),
            ('“It is 6” and 8”', 'It is 6” and 8'),
            ('“It is 6” wide and 8”', 'It is 6” wide and 8'),
            # The link's second number may end with a different mark than the
            # straight inch mark that opened the measurement.
            ('“It is 6" and 8”', 'It is 6" and 8'),
            ('«It is 6" by 8»', 'It is 6" by 8'),
            ('»It is 6" x 8«', 'It is 6" x 8'),
        ]
        for source, expected in cases:
            with self.subTest(source=source):
                self.assertEqual([expected], [source[a:b] for a, b in
                                              spoken_spans(source, "paired_quotes")])
        # A different closer right after the inch mark is the real closer, not
        # a duplicate of it, so the inch mark stays and the speech ends.
        source = "«C'est 6\"», dit-il."
        self.assertEqual(["C'est 6\""],
                         [source[a:b] for a, b in spoken_spans(source, "paired_quotes")])

    def test_a_duplicate_curly_closer_keeps_the_first_closing(self):
        cases = [
            ('“I am 12”” she said.', ['I am 12']),
            ('“I am 12””', ['I am 12']),
        ]
        for source, expected in cases:
            with self.subTest(source=source):
                self.assertEqual(expected, [source[a:b] for a, b in
                                            spoken_spans(source, "paired_quotes")])

    def test_a_real_closer_after_a_unicode_number_is_not_an_inch_mark(self):
        self.assertTrue(dialogue_spans.is_inch_mark('It is 3½” long', 8, '”'))
        self.assertTrue(dialogue_spans.is_inch_mark('It is 8²" long', 8, '"'))
        self.assertFalse(dialogue_spans.is_inch_mark('「三」', 2, '」'))

    def test_an_inch_mark_at_a_line_end_outside_speech_starts_no_span(self):
        cases = [
            ('The board was 6"', []),
            ('He wrote 5"\nShe read it. "Go," she said.', ['Go,']),
            ('A 12"', []),
        ]
        for source, expected in cases:
            with self.subTest(source=source):
                self.assertEqual(expected, [source[a:b] for a, b in
                                            spoken_spans(source, "paired_quotes")])

    def test_adjacent_straight_marks_after_a_close_keep_todays_spans(self):
        source = '"I counted 5""Next," she said.'
        self.assertEqual(['I counted 5', 'Next,'], [source[a:b] for a, b in
                                                    spoken_spans(source, "paired_quotes")])

    def test_an_unmatched_straight_quote_does_not_swallow_the_book(self):
        text = '"Only one mark here, and then a great deal of narration. ' + "x " * 500
        self.assertEqual([], spoken_spans(text, "paired_quotes"))

    def test_a_long_one_paragraph_speech_is_spoken(self):
        # #1533: a single speech past 2,000 characters matched no span, so
        # every entry inside it was recorded as narration. Dorian Gray has nine.
        for opener, closer in (("“", "”"), ('"', '"'), ("「", "」")):
            for size in (1900, 2000, 2001, 3300):
                with self.subTest(mark=opener, size=size):
                    speech = ("word " * size)[:size]
                    text = f"He said, {opener}{speech}{closer} and left."
                    self.assertEqual([speech.rstrip()],
                                     [text[a:b] for a, b in spoken_spans(text, "paired_quotes")])

    def test_a_pair_across_narration_is_refused_whatever_its_length(self):
        # A break the next paragraph does not re-open is narration, so a pair
        # reaching across it is refused and the real pair after it is found.
        # A chain that re-opens the mark at every paragraph is a speech, not a
        # swallow - and costs one indexed pass, not a walk per opener.
        narration = "The narrator went on at great length. " * 60
        text = f"“Never closed.\n\n{narration}\n\n“Real line.” she said."
        self.assertEqual(["Real line."], [text[a:b] for a, b in spoken_spans(text, "paired_quotes")])

        class MeasuredSource(str):
            def __new__(cls, value):
                result = super().__new__(cls, value)
                result.search_extent = result.copied_characters = 0
                return result

            def find(self, needle, start=0, end=None):
                stop = len(self) if end is None else end
                result = super().find(needle, start, stop)
                # Logical prefix searched, not wall-clock time or instructions.
                self.search_extent += max(0, (result + len(needle) if result != -1 else stop) - start)
                return result

            def __getitem__(self, index):
                if isinstance(index, slice):
                    self.copied_characters += len(range(*index.indices(len(self))))
                return super().__getitem__(index)

        for opener, closer in (('“', '”'), ('「', '」'), ('『', '』')):
            for shape, value in [('many_breaks', (opener + '\n\n') * 4096 + 'x' + closer),
                                 ('distant_break', opener * 4096 + 'x' * 4000 + '\n\n' + closer)]:
                with self.subTest(mark=opener, shape=shape):
                    measured = MeasuredSource(value)
                    spans = spoken_spans(measured, 'paired_quotes')
                    # The trailing 'x' paragraph is narration, so every
                    # candidate crosses it - including the short pair the old
                    # 2,000-character exemption used to let through. Nothing
                    # here is spoken.
                    expected = []
                    self.assertEqual(expected, spans)
                    self.assertEqual(0, measured.copied_characters)
                    self.assertLessEqual(measured.search_extent, 8 * len(value))

    def test_an_orphan_closing_mark_does_not_swallow_narration(self):
        # A stray `”` after a German closer must not make that closer look like
        # an English opener — otherwise the German pair runs on over narration.
        source = "„German.“ narration ”orphan closer. “Real.”"
        self.assertEqual(["German.", "Real."],
            [source[a:b] for a, b in spoken_spans(source, "paired_quotes")])

    def test_a_straight_quote_inside_english_does_not_close_german(self):
        # Straight marks pair among themselves; they must not decide what the
        # next mark after a `“` is, or the utterance fragments at the `"` in
        # `5" wide`.
        source = "„He said “it's \"5\" wide” to me.“ end"
        self.assertEqual(["He said “it's \"5\" wide” to me."],
            [source[a:b] for a, b in spoken_spans(source, "paired_quotes")])

    def test_a_reprise_closer_after_a_digit_is_not_an_inch_mark(self):
        # The inch-mark rule only applies to a mark opening an inline expression
        # (5" wide). At the end of a paragraph it still closes the speech.
        source = '"Part one.\n\n"Part two ends 5"'
        self.assertEqual(['Part one.\n\n"Part two ends 5'],
            [source[a:b] for a, b in spoken_spans(source, "paired_quotes")])

    def test_the_inch_mark_predicate_matches_the_pairing_rule(self):
        # One shared predicate: _paired_spans and pass_quality both ask this
        # exact question (#2314).
        cases = [
            ('A 6" wide board', 3, False, True),
            ('A 12" wide board', 4, False, True),
            ('A 12""Next', 4, False, True),
            ('A 12" "Next', 4, False, True),
            ('A 12"\n"Next', 4, False, True),
            # Outside speech a line-ending mark is a measurement too; only the
            # parity-only caller can read a paragraph-final mark as a reprise
            # closer, and it does so only with an unmatched earlier mark.
            ('A 12"\nnext', 4, False, True),
            ('A 12"', 4, False, True),
            ('A six" wide', 5, False, False),
            ('"6 of us"', 0, False, False),
            # Inside open speech: the next non-digit-preceded mark decides.
            ('"A 6" wide," he said.', 4, True, True),
            ('"I counted 5" he said. "Next."', 12, True, False),
            ('"I counted 5" he said.', 12, True, False),
            ('"It is 6" by 4" wide," he said.', 8, True, True),
        ]
        for text, position, inside, expected in cases:
            with self.subTest(text=text, inside=inside):
                self.assertEqual(expected, dialogue_spans.is_inch_mark(
                    text, position, '"', inside))

    def test_a_paragraph_final_mark_is_a_reprise_closer_only_when_unbalanced(self):
        # `_paired_spans` has parity, not the analyzer's real depth. A
        # paragraph that re-opened the quote has no closer but its last mark,
        # so that mark still closes; with balanced earlier marks it cannot.
        for gap in ("\n\n", "\r\n\r\n"):
            reprise = f'"Part one.{gap}"Part two ends 5"'
            self.assertFalse(dialogue_spans.is_inch_mark(
                reprise, len(reprise) - 1, '"', False))
        self.assertTrue(dialogue_spans.is_inch_mark('A 12"', 4, '"', False))
        # A mark ending an ordinary line, not a paragraph, is a measurement.
        self.assertTrue(dialogue_spans.is_inch_mark('A 12"\nnext', 4, '"', False))
        # A paragraph-final measurement followed by a new quote stays a
        # measurement even when the paragraph holds an unmatched earlier mark;
        # main read it that way. Without this the odd-count rule would close.
        self.assertTrue(dialogue_spans.is_inch_mark(
            '"Part one. A 12"\n\n"Next"', 15, '"', False))

    def test_the_inch_mark_predicate_handles_a_different_opener(self):
        # Inside speech opened by a mark other than the one before the digit,
        # the opener's own closer decides whether this mark can close (#2314).
        cases = [
            ('“The board is 6" wide,” he said.', 15, '"', '“', True),
            ('„Es ist 5" breit“, sagte er.', 9, '"', '„', True),
            ('„Es ist 5" sagte er. „Gut."', 9, '"', '„', False),
            ('«C\'est 6" de large», dit-il.', 8, '"', '«', True),
            ('「6"の板」と言った。', 2, '"', '「', True),
            ('“I am 12" he said. “Good.”', 8, '"', '“', False),
        ]
        for text, position, mark, opener, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(expected, dialogue_spans.is_inch_mark(
                    text, position, mark, True, opener=opener))

    def test_the_inch_mark_predicate_handles_a_curly_closer(self):
        # Direction is known for `”`: another `”` later in the paragraph makes
        # this one a measurement; a `“` makes it the closer.
        cases = [
            ('“The board is 6” wide,” he said.', 15, True, '“', True),
            ('“I am 12” he said. “Good.”', 8, True, '“', False),
            ('“He said ‘it is 6” wide’ to me,” she said.', 17, True, '“', True),
            ('The board was 6” wide.', 15, False, None, True),
            ('The board was 6”', 15, False, None, True),
        ]
        for text, position, inside, opener, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(expected, dialogue_spans.is_inch_mark(
                    text, position, '”', inside, opener=opener))

    def test_the_number_test_covers_unicode_numbers_but_not_cjk_numerals(self):
        for char in ("7", "½", "²", "①"):
            with self.subTest(char=char):
                self.assertTrue(dialogue_spans.is_number_char(char))
        # A CJK numeral is a letter (Lo), a Roman numeral is a letter number
        # (Nl), and a prime mark is punctuation (Po), so a quote after any of
        # them is treated as a delimiter rather than an inch mark.
        for char in ("三", "Ⅻ", "′"):
            with self.subTest(char=char):
                self.assertFalse(dialogue_spans.is_number_char(char))

    def test_a_stray_closer_after_german_speech_keeps_narration_out(self):
        # A `”` after narration, with no later `“`, must not flip the real
        # German closer into an English opener — otherwise the speech is lost
        # and the narration is marked spoken and voiced by a character.
        source = "„Ich bin da.“Er ging nach Hause”und schwieg."
        self.assertEqual(["Ich bin da."],
            [source[a:b] for a, b in spoken_spans(source, "paired_quotes")])
        marked = mark_entries([
            {"speaker": "OTHER", "text": "Ich bin da."},
            {"speaker": "HER", "text": "Er ging nach Hause"},
        ], source, "paired_quotes")
        self.assertTrue(marked[0]["spoken"])
        self.assertNotEqual(True, marked[1].get("spoken"))

    def test_a_later_german_pair_does_not_merge_an_earlier_speech(self):
        # The close-capable `“` of a SECOND German pair must not make the first
        # pair's closer look like an English opener. Otherwise the two speeches
        # merge and the narration between them is labelled as spoken.
        clean = "\n\n".join("„Clean speech " + str(i) + " here“ said he."
                            for i in range(6))
        source = clean + "\n\n„Red“ she muttered ”stray „Blue.“ he replied."
        rendered = [source[a:b] for a, b in spoken_spans(source)]
        self.assertIn("Red", rendered)
        self.assertIn("Blue.", rendered)
        self.assertFalse(any("she muttered" in span for span in rendered))

    def test_straight_quote_reprise_chain_is_linear(self):
        # A mark that opens a paragraph re-opens the quote, so the closer search
        # skips it. Restarting that scan at every opener was quadratic: 8k
        # marks took ~3.3s. A forward index keeps it linear (~0.02s).
        #
        # Assert the #671 output FIRST: that regression both invents spans and
        # spins this test, so without the guard the failure would surface only
        # as a hang (or a deadline) instead of the wrong result.
        _assert_straight_pair_scan_is_sane("reprise linearity guard")
        self.assertEqual(
            _STRAIGHT_PAIR_SCAN_SPANS,
            _call_with_deadline(lambda: spoken_spans(_STRAIGHT_PAIR_SCAN_SOURCE, "paired_quotes"),
                                "straight pair scan guard"),
        )
        for mark in ('"', '＂'):
            with self.subTest(mark=mark):
                # Every mark opens a paragraph, so none can close a pair.
                assert_linear_time(
                    self, lambda source, mark=mark: self.assertEqual([], _call_with_deadline(
                        lambda: spoken_spans(source, "paired_quotes"), f"reprise chain {mark}", HANG_SECONDS)),
                    lambda count, mark=mark: "\n\n".join(mark + "line" for _ in range(count)), 4000)

    def test_a_foreign_quote_density_stays_secondary_in_an_english_book(self):
        # Even at the detection threshold, low-high pairs fewer than the book's
        # English pairs stay other speech rather than getting character voices.
        english = "\n\n".join("“English " + str(i) + ".” said he." for i in range(6))
        german = "\n\n".join("„Wort" + str(i) + "“" for i in range(5))
        source = english + "\n\n" + german
        rendered = [source[a:b] for a, b in spoken_spans(source, "paired_quotes")]
        self.assertEqual(6, len(rendered))
        self.assertFalse(any("Wort" in span for span in rendered))

    def test_a_stray_german_opener_before_one_english_quote(self):
        # With a single English quote there is no later “ to disambiguate, so
        # the space before it identifies the stray `„`. Base gets this right.
        for source, expected in [
            ("„narrative words here “Real English.” end", "Real English."),
            ("He paused. „what now. “Actual speech here.” she said.",
             "Actual speech here."),
        ]:
            with self.subTest(source=source):
                self.assertEqual([expected],
                    [source[a:b] for a, b in spoken_spans(source, "paired_quotes")])

    def test_a_stray_german_opener_does_not_swallow_english_speech(self):
        # `„` is a stray mark here; both following “English” pairs are real
        # speech. Treating the first `“` as the German closer drops it and
        # marks the narration spoken — base gets both right.
        source = "„orphan stray “English one” and “English two” end"
        self.assertEqual(["English one", "English two"],
            [source[a:b] for a, b in spoken_spans(source, "paired_quotes")])
        marked = mark_entries([
            {"speaker": "A", "text": "English one"},
            {"speaker": "B", "text": "English two"},
            {"speaker": "N", "text": "orphan stray"},
        ], source, "paired_quotes")
        self.assertTrue(marked[0].get("spoken"))
        self.assertTrue(marked[1].get("spoken"))
        self.assertNotEqual(True, marked[2].get("spoken"))

    def test_padded_english_speech_nested_in_german_is_not_an_orphan(self):
        # Edge whitespace (including a newline) is not evidence of an orphan
        # `”` — a real English quote inside a German pair keeps the German
        # closer at the later `“`, so the whole utterance stays spoken.
        for source, expected in [
            ("„He said “ Hi ” to me.“ she said.", "He said “ Hi ” to me."),
            ("„He said “Hi ” to me.“ she said.", "He said “Hi ” to me."),
            ("„He said “\nHi” to me.“ she said.", "He said “\nHi” to me."),
        ]:
            with self.subTest(source=source):
                self.assertEqual([expected],
                    [source[a:b] for a, b in spoken_spans(source, "paired_quotes")])

    def test_an_orphan_closer_after_nesting_keeps_both_speeches(self):
        # An orphan `”` has empty or whitespace-padded content — it is not a
        # real English closer, so it must not turn the preceding German closer
        # into an English opener (which would drop nested speech or swallow a
        # later German speech into the narration).
        for source, expected in [
            ("„He said “Hi” to me.“ ”orphan", ["He said “Hi” to me."]),
            ("„A “B” C“ ”orphan „D.“", ["A “B” C", "D."]),
        ]:
            with self.subTest(source=source):
                self.assertEqual(expected,
                    [source[a:b] for a, b in spoken_spans(source, "paired_quotes")])

    def test_shared_mark_disambiguation_is_linear(self):
        # The shared-mark roles are resolved with position-indexed lookups. A
        # linear rescan per quote made a 20k-pair text take seconds.
        #
        # Assert the #94 output FIRST: that regression both truncates the pair
        # and spins this test, so without the guard the failure would surface
        # only as a hang (or a deadline) instead of the wrong result.
        self.assertEqual(
            _SHARED_MARK_SCAN_SPANS,
            _call_with_deadline(lambda: spoken_spans(_SHARED_MARK_SCAN_SOURCE, "paired_quotes"),
                                "shared mark scan guard"),
        )
        assert_linear_time(
            self, lambda source: self.assertEqual(source.count("„"), len(_call_with_deadline(
                lambda: spoken_spans(source, "paired_quotes"), "shared mark disambiguation chain", HANG_SECONDS))),
            lambda count: "\n\n".join("„Speech " + str(i) + " here“ said he." for i in range(count)), 5000)

    def test_guillemet_closers_do_not_pair_as_openers(self):
        # Both «…» and »…« are in PAIRED, but a text uses one direction. With
        # single newlines the narration between speeches must stay narration.
        for opener, closer in [('«', '»'), ('»', '«')]:
            with self.subTest(opener=opener):
                source = opener + "Bonjour" + closer + " then he left."
                self.assertEqual(["Bonjour"],
                    [source[a:b] for a, b in spoken_spans(source, "paired_quotes")])

    def test_a_stray_guillemet_before_the_first_speech_does_not_flip_direction(self):
        # A breadcrumb `»` ahead of the first `«` once chose `»…«` for the
        # whole text: every speech became narration and every gap between two
        # speeches became spoken. The marks' shape decides, not their order.
        speeches = ["Bonjour", "Ça va?", "Oui.", "Non.", "Peut-être."]
        for stray, opener, closer in [("Menu » Chapitre. ", "«", "»"),
                                      ("Menu « Kapitel. ", "»", "«")]:
            with self.subTest(opener=opener):
                source = stray + " ".join(opener + s + closer + ", dit-il."
                                          for s in speeches)
                self.assertEqual("paired_quotes", detect_convention(source))
                self.assertEqual(
                    speeches,
                    [source[a:b] for a, b in spoken_spans(source, "paired_quotes")])

    def test_guillemet_direction_falls_back_to_first_mark_on_a_tie(self):
        # Padded `« x »` mid-line casts no shape vote either way; the old
        # first-mark rule still decides it, so such books behave as before.
        self.assertEqual(("«", "»"), dialogue_spans.get_guillemet_direction("a « b » c"))
        self.assertEqual(("»", "«"), dialogue_spans.get_guillemet_direction("a » b « c"))
        self.assertEqual((None, None), dialogue_spans.get_guillemet_direction("no marks"))

    def test_a_stray_straight_mark_does_not_carry_a_pair_across_a_paragraph(self):
        # A reprise break (next paragraph opens with `"`) looks identical
        # after a stray mark in narration. Only an opener-shaped mark may
        # carry a pair across it; a padded stray must not swallow narration.
        source = 'He held a " thing up.\n\n"Go home," she said. "Now," she said.'
        self.assertEqual(
            ["Go home,", "Now,"],
            [source[a:b] for a, b in dialogue_spans._paired_spans(source)])
        # The real reprise is still one continued speech.
        reprise = '"First para of speech.\n\n"Second para," he said.'
        self.assertEqual(
            ['First para of speech.\n\n"Second para,'],
            [reprise[a:b] for a, b in dialogue_spans._paired_spans(reprise)])

    def test_guillemets_polish_and_danish_are_first_class_conventions(self):
        # French/Russian guillemets, Polish low-high and Danish reversed marks
        # must be detected and give every speech a spoken fact, not a narrator.
        for opener, closer in [('«', '»'), ('»', '«'), ('„', '”')]:
            with self.subTest(opener=opener):
                source = "\n\n".join(opener + "Speech " + str(i) + "." + closer
                                     for i in range(6))
                self.assertEqual("paired_quotes", detect_convention(source))
                self.assertEqual(6, len(spoken_spans(source, "paired_quotes")))

    def test_a_book_that_only_reopens_nowhere_is_deliberately_refused(self):
        # Documented trade-off: typography that opens a speech once and closes
        # it paragraphs later, without re-opening the mark, cannot be told from
        # a mis-pair swallowing narration. The strict rule refuses it; a bounded
        # fallback was tried and reinstated exactly the swallow this rule bans,
        # so the loss is accepted rather than repaired silently. The text is
        # still surfaced by get_other_speech_spans for review.
        source = "\n\n".join(
            "“" + ("word " * 120) + "\n\n" + ("word " * 120) + ".” she said."
            for _ in range(6))
        self.assertEqual([], spoken_spans(source, "paired_quotes"))
        self.assertIsNone(detect_convention(source))
        self.assertTrue(get_other_speech_spans(source, "paired_quotes"))

    def test_a_german_quote_in_an_english_book_is_not_given_a_voice(self):
        # A sign or foreign term is secondary speech, not dialogue. German only
        # carries the convention when it is dense enough to be the book's mark.
        english = "\n\n".join("“Line " + str(i) + ", ” he said." for i in range(6))
        source = english + "\n\nThe sign read „Ausgang“ and he left."
        rendered = [source[a:b] for a, b in spoken_spans(source, "paired_quotes")]
        self.assertEqual(6, len(rendered))
        self.assertFalse(any("Ausgang" in span for span in rendered))
        self.assertTrue(any("Ausgang" in source[a:b] for a, b in
                            get_other_speech_spans(source, "paired_quotes")))
        german = "\n\n".join("Er sagte „Zeile " + str(i) + " hier!“ und ging."
                             for i in range(6))
        self.assertEqual(6, len(spoken_spans(german, "paired_quotes")))
        self.assertEqual("paired_quotes", detect_convention(german))

    def test_an_inch_mark_before_a_dialogue_paragraph_does_not_start_the_span(self):
        source = 'The blade was 12"\n\n"Run now, he said."'
        self.assertEqual(["Run now, he said."],
            [source[a:b] for a, b in spoken_spans(source, "paired_quotes")])

    def test_a_blank_line_before_the_closing_mark_is_a_refused_candidate(self):
        # Deliberate scope of the rule: a blank line inside a pair must be
        # followed by the SAME mark. Here it is followed by the closer, so the
        # candidate is refused rather than treated as a continued speech — the
        # same refusal that bounds a chain of unclosed openers. The text is not
        # silently lost in every convention: other-speech detection may still
        # surface it for review, depending on the mark.
        for opener, closer in [('“', '”'), ('"', '"')]:
            with self.subTest(opener=opener):
                source = opener + "Hello\n\n" + closer + " she said."
                self.assertEqual([], [source[a:b] for a, b in spoken_spans(
                    source, "paired_quotes")])

    def test_a_short_multi_paragraph_speech_is_kept_by_the_reprise_rule(self):
        # Nothing to do with length: a speech whose paragraphs re-open the same
        # mark is one span, and was before the rule applied to every pair.
        text = "“First paragraph of the speech.\n\n“Second paragraph.” he said."
        self.assertEqual(["First paragraph of the speech.\n\n“Second paragraph."],
                         [text[a:b] for a, b in spoken_spans(text, "paired_quotes")])

    def test_a_long_speech_whose_paragraphs_reopen_the_quote_is_one_span(self):
        # The former length cap dropped the first paragraph of a long speech
        # and kept only the last; the reprise rule keeps the whole utterance.
        first, second = ("filler " * 200)[:1400], ("filler " * 200)[:1200]
        text = f"“{first}\n\n“{second}” he said."
        self.assertGreater(len(first) + len(second), 2000)
        self.assertEqual([text[1:text.index("”")]],
                         [text[a:b] for a, b in spoken_spans(text, "paired_quotes")])

    def test_german_and_full_width_marks_are_paired_and_stripped_for_matching(self):
        # German/Polish/Czech „…“ prints outside the marks this module paired
        # before, so the line was neither located nor stripped - it read as
        # narration with no error. Both halves are asserted here because
        # pairing without stripping still leaves every entry unlocated.
        source = "Er zögerte. „Komm sofort her!“ sagte er."
        (start, end), = spoken_spans(source, "paired_quotes")
        self.assertEqual("Komm sofort her!", source[start:end])
        marked = mark_entries([{"speaker": "A", "text": "Komm sofort her!"}],
                              source, "paired_quotes")
        self.assertTrue(marked[0]["spoken"])
        self.assertEqual("Komm sofort her!", source[slice(*marked[0]["source_span"])])

    def test_a_german_closer_is_not_mistaken_for_an_english_opener(self):
        # In a book mixing the two, `“` closes „…“ but also opens “…”. Treating
        # the German closer as an English opener paired it with the next English
        # closer and produced a phantom span over the narration between them.
        source = ("Er sagte „Komm her!“ und dann “Never mind.”\n\n"
                  "Er sagte „Geh jetzt!“ und dann “Too late.”")
        self.assertEqual(
            ["Komm her!", "Never mind.", "Geh jetzt!", "Too late."],
            [source[a:b] for a, b in spoken_spans(source, "paired_quotes")])

    def test_an_english_opener_is_not_taken_for_a_german_closer(self):
        # The reverse mistake: a `“` followed by `”` opens English speech even
        # while a German pair is pending. A greedy closer scan either drops it
        # or cuts the German utterance short; both lose real speech.
        for source, expected in [
            ("A stray „ mark here. “Real speech here.” she said.",
             ["Real speech here."]),
            ("„He said “Hi” to me.“ she said.",
             ["He said “Hi” to me."]),
        ]:
            with self.subTest(source=source):
                self.assertEqual(expected,
                    [source[a:b] for a, b in spoken_spans(source, "paired_quotes")])

    def test_a_detected_span_must_be_a_real_range_in_the_source(self):
        # The guard runs on raw detection, before the sort and merge, because
        # after the merge nothing can be wrong and a check there never fires.
        for spans in ([(4, 2)], [(2, 2)], [(-1, 2)], [(0, 11)], [(1.0, 2)],
                      [(1, True)]):
            with self.subTest(spans=spans):
                with self.assertRaises(ValueError):
                    validate_spoken_spans(spans, "0123456789")
        self.assertTrue(validate_spoken_spans([], "0123456789"))
        # Overlap and order are the merge's business: two conventions may mark
        # the same line, and only the merged map has to be ordered.
        self.assertTrue(validate_spoken_spans([(2, 5), (4, 6)], "0123456789"))
        self.assertTrue(validate_spoken_spans([(0, 5), (5, 10)], "0123456789"))

    def test_a_broken_detection_raises_before_the_merge_can_hide_it(self):
        # Not just the function: the guard sits on the path `spoken_spans`
        # takes, so a detection returning garbage raises instead of being
        # tidied into a plausible map.
        text = 'She waited. “Get down!” he shouted.'
        for broken in ([(5, 0)], [(-1, 3)], [(0, 500)], [(1.5, 3)]):
            with self.subTest(broken=broken):
                with patch_family([aisha_quote_conventions, aisha_dash_dialogue, dialogue_spans],
                                  "_paired_spans", return_value=broken):
                    with self.assertRaises(ValueError):
                        spoken_spans(text, "paired_quotes")

    def test_a_short_pair_across_narration_is_refused_too(self):
        # The length cap exempted this: a short pair could swallow a narration
        # paragraph sitting between two speeches. Length is not evidence.
        text = '“Hello.\n\nShe left without answering.\n\n“Goodbye.”'
        self.assertEqual(["Goodbye."],
                         [text[a:b] for a, b in spoken_spans(text, "paired_quotes")])

    def test_a_blank_line_is_a_break_however_the_source_spells_it(self):
        # `"\n\n"` alone was blind to a blank line carrying a space or tab,
        # and to CRLF, so on those sources the refusal below was silently
        # optional while every fixture here wrote "\n\n".
        for gap in ("\n\n", "\n \n", "\n\t\n", "\r\n\r\n", "\r\r"):
            with self.subTest(gap=gap):
                text = f"“One.{gap}Narration here.{gap}“Two.”"
                self.assertEqual(["Two."],
                                 [text[a:b] for a, b in spoken_spans(text, "paired_quotes")])
            with self.subTest(reopened=gap):
                text = f"“One.{gap}“Two.” he said."
                self.assertEqual([f"One.{gap}“Two."],
                                 [text[a:b] for a, b in spoken_spans(text, "paired_quotes")])

    def test_a_straight_or_full_width_speech_that_reopens_its_mark_is_one_span(self):
        # Straight quotes can only be paired by position, and the old rule
        # banned every blank line in a straight pair instead of asking who
        # re-opened it - so the first paragraph of every continued speech in
        # such a book was read as narration. A distinct-mark pair answers the
        # same question, and the full-width pair added here inherits it.
        for mark in ('"', "＂"):
            with self.subTest(mark=mark):
                text = f"{mark}One.\n\n{mark}Two.{mark} he said."
                self.assertEqual([f"One.\n\n{mark}Two."],
                                 [text[a:b] for a, b in spoken_spans(text, "paired_quotes")])

    def test_a_straight_pair_across_narration_is_still_refused(self):
        # The seriesa18 failure the old blanket rule existed for: a shifted
        # pair must not swallow narration. The break it crosses is not
        # re-opened, so the check that keeps a continued speech refuses it, and
        # the real pair after it survives.
        text = '"Never closed.\n\nNarration here.\n\n"Real line." she said.'
        self.assertEqual(["Real line."],
                         [text[a:b] for a, b in spoken_spans(text, "paired_quotes")])

    def test_narration_after_a_german_speech_is_narration_not_other_speech(self):
        # German puts the closing mark where English puts the opening one.
        # Reading every “ as an unclosed opener marked the rest of its
        # paragraph as speech-by-another-convention: neither spoken nor
        # narration, so apply_source_narration had nothing to correct and every
        # speech logged a phantom review.
        source = "Er zögerte. „Komm sofort her!“ sagte er leise.\n\nDann ging er weg.\n"
        self.assertEqual(["Komm sofort her!"],
                         [source[a:b] for a, b in spoken_spans(source, "paired_quotes")])
        self.assertEqual([], [source[a:b] for a, b in
                              get_other_speech_spans(source, "paired_quotes")])
        marked = mark_entries([{"speaker": "ALICE", "text": "sagte er leise."}],
                              source, "paired_quotes")
        self.assertIs(False, marked[0]["spoken"])
        self.assertNotIn("dialogue_ambiguity", marked[0])

    def test_a_printed_name_before_every_opening_mark_is_found(self):
        # The label lookahead listed only the marks paired when it was written,
        # so a German transcript's own `Name „line“` got no label at all -
        # the one exact attribution signal those files print.
        for mark in ("“", "„", "＂", "「"):
            with self.subTest(mark=mark):
                source = "\n".join(f"Alice {mark}Line {i}.{mark}" for i in range(6))
                self.assertEqual(6, len(speaker_labels(source, speaker_names=["ALICE"])))

    def test_a_multi_paragraph_speech_that_does_not_reopen_the_quote_is_refused(self):
        # The cost of the rule, stated rather than discovered later: typography
        # that opens a speech once and closes it paragraphs later is refused.
        # End to end the first paragraph is flagged `other_convention` with no
        # spoken verdict (it keeps its character voice, pending review), while
        # later paragraphs go to NARRATOR unless every row has that same voice
        # (#3532); a book whose refusals drop it below the detection threshold
        # gets no speech map at all. Kept below the old 2,000-character cap;
        # nothing here claims that was wrong.
        text = '“This speech runs on.\n\nAnd on, in a second paragraph,\n\nand closes here.” he said.'
        self.assertEqual([], spoken_spans(text, "paired_quotes"))

    def test_a_tag_after_a_broken_straight_quote_is_not_speech(self):
        # #3667: the mark that closes a speech with no repeated opener was
        # paired with the next opener, so the tag between them was speech.
        for rest, spoken in (
                ('." he said.\n"Fourth."', ["Fourth."]),
                ('." he said. "Fourth." "Fifth."', ["Fourth.", "Fifth."]),
                ('," he said, "Fourth.\n\n"Fifth."', ['Fourth.\n\n"Fifth.']),
                ('?"\nhe asked.\n"Fourth."', ["Fourth."]),
                ('" he said. "Fourth."', ["Fourth."]),
                ('."—he said. "Fourth."', ["Fourth."]),
                ('."— "Fourth."', ["Fourth."]),
                ('." (He rose.) "Fourth."', ["Fourth."]),
                ('." he said. "Two.\n\nThree." she said. "Fourth."', ["Fourth."]),
                ('." he said. "Fourth.', [])):
            source = '"Wait here.\n\nI will stay inside.\n\nGo now' + rest
            for form in (source, '" ' + source[1:], source.replace("\n", "\r\n"), source.replace('"', "＂")):
                with self.subTest(source=form):
                    found = [form[a:b] for a, b in spoken_spans(form, "paired_quotes")]
                    self.assertEqual(spoken, [t.replace("\r\n", "\n").replace("＂", '"') for t in found])

    STRAY_MARK = ('The lamb was warm and began to bleat"\n'
                  'She sat by the fire. "One more hour," said Ada.\n'
                  'He lay down. "Then wake me," said Ben.\n'
                  'She nodded. "I will," said Ada.\n'
                  'He closed his eyes. "Good night," said Ben.\n'
                  'The clock struck two. "Wake up," said Ada.\n')
    GLUED_MARK = '"Wait here.\n\nThe tide turned. He said:"...come on ", and left. "Now," she said.'

    def test_a_stray_closing_mark_does_not_swap_speech_and_narration(self):
        # #3691: marks were paired by position, so one stray mark called every
        # later line of narration speech.
        speech = ["One more hour,", "Then wake me,", "I will,", "Good night,", "Wake up,"]
        lead = '"Hush." He listened. "Come in," she said.\n'
        last = 'The lamb began to bleat"\nHe sat up. "Come," he said.'
        self.assertEqual(["Come,"], [last[a:b] for a, b in spoken_spans(last, "paired_quotes")])
        for text, spoken in ((self.STRAY_MARK, speech), (lead + self.STRAY_MARK, ["Hush.", "Come in,", *speech])):
            for form in (text, text.replace("\n", "\r\n"), text.replace('"', "＂")):
                with self.subTest(source=form):
                    self.assertEqual(spoken, [form[a:b] for a, b in spoken_spans(form, "paired_quotes")])
        # The same holds in a book that prints its speech after dashes.
        dashes = "— Come in.\n— Not yet.\n— Then wait.\n\n" + self.STRAY_MARK
        found = [dashes[a:b].strip() for a, b in dialogue_spans.get_other_speech_spans(dashes, "dash_lines")]
        self.assertEqual(speech, found)

    def test_a_space_inside_a_quotation_does_not_swap_the_rest(self):
        # No mark is missing here. A closer with a space before it and a stop
        # after it looks like an opener.
        tail = 'Elle posa la lampe et dit : " Pas encore ". Il ferma la porte et dit : " Il est tard ".'
        for text, spoken in (
                (f'Paul rit (" Jamais ! ") et sortit. Ada le suivit (" Demain ! ") puis revint. {tail}',
                 ["Jamais !", "Demain !", "Pas encore", "Il est tard"]),
                (f'Il dit :" Jamais ". Ada sortit et dit :" Demain ". {tail}', ["Jamais", "Demain", "Pas encore", "Il est tard"]),
                ('He said," Come here ". She left. He said," Wait there ", and sat. "Fine," she said.',
                 ["Come here", "Wait there", "Fine,"])):
            for form in (text, text.replace(". ", ".\n"), text.replace('"', "＂"), text.replace('" ', '"\xa0')):
                with self.subTest(source=form):
                    self.assertEqual(spoken, [form[a:b].strip() for a, b in spoken_spans(form, "paired_quotes")])
        # A reply that begins with an ellipsis is still an opener.
        text = 'The lamb began to bleat"\nHe sat up. "...come," he said.'
        self.assertEqual(["...come,"], [text[a:b] for a, b in spoken_spans(text, "paired_quotes")])

    def test_what_follows_a_spaced_closing_mark_does_not_swap_the_rest(self):
        # No mark is missing here either. The space lies inside the marks.
        def get_found(text):
            return [text[a:b].strip() for a, b in spoken_spans(text, "paired_quotes")]
        spoken = ["Viens ici", "Jamais", "Pas encore"]
        for before in (":", "(", ",", "*"):
            for after in (".", ",", ";", ":", "!", "?", ")", "]", "}", "...", "…", "— ", "*", "_", "**, "):
                text = "".join(f'{lead}{before}" {speech} "{after} et sortit. ' for lead, speech in zip(("Il cria", "Elle dit", "Paul rit"), spoken, strict=True))
                with self.subTest(source=text):
                    self.assertEqual(spoken, get_found(text))
        text = "".join(f'{lead}:" {speech} "[{n}] et sortit. ' for n, (lead, speech) in enumerate(zip(("Il cria", "Elle dit", "Paul rit"), spoken, strict=True)))
        self.assertEqual(spoken, get_found(text))
        spoken = ["你过来", "我不走。", "灯在哪里？"]
        for before in ("：", "，", ""):
            for after in ("。", "，", "；", "！", "？", "）", "、", "……", "……他", "他"):
                for space in (" ", "\xa0", "\u3000"):
                    text = "".join(f'{lead}{before}"{space}{speech}{space}"{after}走了。\n' for lead, speech in zip(("他说", "她回答", "他问"), spoken, strict=True))
                    with self.subTest(source=text):
                        self.assertEqual(spoken, get_found(text))
        text = '彼は言った。" ここに来て "と。彼女は座った。" 行かない。 "\n雨がやんだ。" どこ？ "と彼は聞いた。'
        self.assertEqual(["ここに来て", "行かない。", "どこ？"], get_found(text))

    def test_a_space_inside_every_quotation_never_swaps_the_rest(self):
        # No mark is missing. What follows the closing mark does not matter,
        # and neither does the kind of space or the language.
        speeches = ["过来", "我不走。", "灯在哪里？"]
        for after in ("Tom走了", "3号走了", "ﾄﾑ走了", "𠮷田走了", "</i>走了", "<br>走了", "他走了"):
            for space in (" ", "\u2009", "\u3000"):
                for gap in ("。", "。\n", "。\n\n"):
                    text = gap.join(f'他又说了一句"{space}{speech}{space}"{after}' for speech in speeches) + "。"
                    with self.subTest(source=text):
                        self.assertEqual(speeches, [text[a:b].strip() for a, b in spoken_spans(text, "paired_quotes")])
        # A lost mark at the end leaves an odd count, but the lines show the spacing.
        for line in ('" {0} "Tom说。他又说" {0} "Tom走了，还说" {0} "Tom走了', '　　" {0} "Tom说。他又说" {0} "Tom走了，还说" {0} "Tom走了',
                     '他说" {0} "Tom走了，又说" {0} "Tom走了，还说" {0} "'):
            text = "\n".join(line.format(speech) for speech in speeches) + '\n他说" 走吧。'
            with self.subTest(source=text):
                self.assertEqual([speech for speech in speeches for _ in range(3)],
                                 [text[a:b].strip() for a, b in spoken_spans(text, "paired_quotes")])
        text = '他说" 过来 "Tom走了，又说" 过来 "Tom走了。\n" 我不走。 "Tom说。\n" 灯在哪里？ "Tom说。\n他说" 走吧。'
        self.assertEqual(["过来", *speeches], [text[a:b].strip() for a, b in spoken_spans(text, "paired_quotes")])
        text = 'เขาพูดว่า" มานี่ "แล้วเธอตอบว่า" ฉันไม่ไป "แล้วเดินออกไป'
        self.assertEqual(["มานี่", "ฉันไม่ไป"], [text[a:b].strip() for a, b in spoken_spans(text, "paired_quotes")])

    def test_stray_marks_are_found_with_and_without_marks_at_line_edges(self):
        # An even count, but the line ends show quotes without a space inside.
        text = 'The lamb bleated"\nShe sat. "One," said Ada.\nThe dog barked"\nHe sat. "Two," said Ben.\n'
        self.assertEqual(["One,", "Two,"], [text[a:b] for a, b in spoken_spans(text, "paired_quotes")])
        # No mark at a line edge, and an odd count in each paragraph.
        text = 'The lamb bleated" and ran. She sat. "One," said Ada. He rose. "Two," said Ben.'
        for source, count in ((text, 1), (text + "\n\n" + text, 2)):
            with self.subTest(source=source):
                self.assertEqual(["One,", "Two,"] * count, [source[a:b] for a, b in spoken_spans(source, "paired_quotes")])

    def test_a_mark_glued_to_its_reply_is_not_stray(self):
        # The opening mark follows a dash or a comma, and the speech holds a
        # quotation in the same marks. No mark is missing.
        for before in ("—", "--", ",", "/"):
            for reply in ("_You_ call that", "*You* call that", "£5 for that", "(Low) Take that", "¿Quién? La", "[He] saw that"):
                text = f'Ben cried{before}"{reply} "good" horse!" He left.\n"Fine," said Ada.\n"Go," said Ben.'
                with self.subTest(source=text):
                    self.assertEqual([f'{reply} "good" horse!', "Fine,", "Go,"],
                                     [text[a:b].strip() for a, b in spoken_spans(text, "paired_quotes")])

    def test_no_stop_of_any_script_begins_a_reply(self):
        # A mark before a stop or a closing bracket closes a speech.
        for stop in ".,;:!?)]}。，、；：！？）］｝」』】》〉»؟،۔·":
            with self.subTest(stop=stop):
                self.assertIsNone(dialogue_spans._REPLY_START.match(stop + "word"))
        for start in ("word", "话", "كلمة", "...word", "—word", "¿word"):
            with self.subTest(start=start):
                self.assertIsNotNone(dialogue_spans._REPLY_START.match(start))

    def test_a_reply_after_a_stray_mark_can_begin_with_a_mark(self):
        for reply in ("...come,", "…come,", "...", "…", "—come,", "'Tis late,", "’Tis late,", "¿Dónde?", "*Go* now,", "_Go_ now,", "(low) Yes,", "$5,", "5,"):
            text = f'The lamb began to bleat"\nHe sat up. "{reply}" he said. "Fine," she said.'
            with self.subTest(source=text):
                self.assertEqual([reply, "Fine,"], [text[a:b] for a, b in spoken_spans(text, "paired_quotes")])
        # A space on one side only: before a Chinese reply, or after the stray mark.
        for text in ('羊羔叫了起来"，她坐在火边。 "再等一个小时。"\n他躺下了。 "到时候叫醒我。"\n雨停了。',
                     '羊羔叫了起来" 她坐在火边。\n"再等一个小时。"\n他躺下了。\n"到时候叫醒我。"\n雨停了。'):
            with self.subTest(source=text):
                self.assertEqual(["再等一个小时。", "到时候叫醒我。"], [text[a:b] for a, b in spoken_spans(text, "paired_quotes")])

    def test_a_stray_mark_after_a_quotation_inside_a_speech_does_not_swap_the_rest(self):
        text = '"She said "go home" to me," said Ada. The lamb began to bleat" She sat. "One," said Ben. He rose. "Two," he said.'
        self.assertEqual(['She said "go home" to me,', "One,", "Two,"], [text[a:b].strip() for a, b in spoken_spans(text, "paired_quotes")])

    def test_marks_that_open_a_quotation_inside_a_speech_pair_as_before(self):
        for text, spoken in (
                ('"She told me "I am going" and then left," said Ada. "Good."', ['She told me "I am going" and then left,', "Good."]),
                ('"He said:"Stay" and then "Go" to me," said Ada. "Good."', ['He said:"Stay" and then "Go" to me,', "Good."]),
                ('She read--"Jack is here"--and then "Come," said Ada.', ["Jack is here", "Come,"]),
                # A mark before three dots can close or open.
                ('He said:"...I heard "Go home," and left."', ['...I heard "Go home," and left.']),
                ('He left" and "she said:"...go," he said.', ["...go,"]),
                ('The sign" said "closed " and "open " by turns.', ["closed", "open"]),
                ('The door shut" and she said:"Wait," then "Come," and he rose.', ["Wait,", "Come,"])):
            with self.subTest(source=text):
                self.assertEqual(spoken, [text[a:b] for a, b in spoken_spans(text, "paired_quotes")])

    def test_a_mark_glued_to_a_colon_opens_the_next_speech(self):
        # #3712: after a missing closing mark, `:"` was taken for the closer.
        for form in (self.GLUED_MARK, self.GLUED_MARK.replace("\n", "\r\n"), self.GLUED_MARK.replace('"', "＂")):
            with self.subTest(source=form):
                self.assertEqual(["...come on", "Now,"], [form[a:b] for a, b in spoken_spans(form, "paired_quotes")])

    def test_raw_bounds_and_the_pair_count_ignore_the_shape_of_the_marks(self):
        # Chunk cuts, saved checkpoints and preflight read these.
        for text, raw in (
                (self.STRAY_MARK, ["\nShe sat by the fire. ", " said Ada.\nHe lay down. ", " said Ben.\nShe nodded. ",
                                   " said Ada.\nHe closed his eyes. ", " said Ben.\nThe clock struck two. "]),
                (self.GLUED_MARK, [", and left. "]),
                ('　　老人想了很久才慢慢地说："走吧，船已经准备\n好了，好！\n　　"走吧，好，好，谁拿了我的外衣，"风起来了\n。',
                 ["走吧，船已经准备\n好了，好！\n　　"])):
            with self.subTest(source=text):
                self.assertEqual(raw, [text[a:b] for a, b in spoken_spans(text, "paired_quotes", strip_edges=False)])
                self.assertEqual(len(raw), dialogue_spans._count_convention_pairs(text))

    def test_other_marks_after_a_broken_straight_quote_pair_as_before(self):
        for rest, spoken in (
                # The second mark opens the next speech, or the third closes it.
                ('. "Come with me," he said.', ["Come with me,"]),
                ('."Come with me, "he said.', ["Come with me,"]),
                ('." Come with me, " he said.', ["Come with me,"]),
                # Nothing stands between the two marks, so one of them is stray.
                ('." "he said. "Come."', ["Come."]),
                # A tag that no later mark follows was never paired.
                ('." he said.', []),
                ('." he said.\n\n"Come," she said.', ["Come,"])):
            # The same holds at the end of a chapter with hundreds of marks.
            for count in (0, 130):
                source = '"One." ' * count + '\n\n"I will go.\n\nHe turned' + rest
                with self.subTest(rest=rest, count=count):
                    self.assertEqual(["One."] * count + spoken,
                                     [source[a:b] for a, b in spoken_spans(source, "paired_quotes")])


class UnclosedOpenerTest(_ScannerTestCase):
    """#2360: an unclosed opener with no paragraph body is not speech."""

    OPENERS = ("“", "「", "『", "„")

    def _no_body_texts(self):
        for opener in self.OPENERS:
            yield "alone", opener
            yield "end of text", "text " + opener
            yield "before a blank line", opener + "\n\nmore"
            yield "before a whitespace-only paragraph", opener + "   \n\nmore"
            yield "before trailing whitespace", opener + " \t "

    def test_every_unclosed_opener_with_no_body_yields_no_span(self):
        # The issue's three shapes, for each of the four openers the module
        # treats as unclosed: alone, at the end of the text, and immediately
        # before a blank line.
        for opener in self.OPENERS:
            for shape, text in (("alone", opener),
                                ("end of text", "text " + opener),
                                ("before a blank line", opener + "\n\nmore")):
                with self.subTest(opener=opener, shape=shape):
                    spans = get_other_speech_spans(text, "paired_quotes")
                    self.assertEqual([], spans)
                    self.assertIs(True, validate_spoken_spans(spans, text))

    def test_an_opener_before_a_whitespace_only_paragraph_yields_no_span(self):
        # mark_entries normalizes and strips whitespace before matching, so a
        # whitespace-only body has no words to speak and is treated as empty.
        for opener in self.OPENERS:
            for body in (" ", "   ", "\t", " \t "):
                for text in (f"{opener}{body}\n\nmore", f"{opener}{body}"):
                    with self.subTest(opener=opener, body=body, text=text):
                        self.assertEqual(
                            [], get_other_speech_spans(text, "paired_quotes"))

    def test_an_unclosed_opener_with_a_body_still_yields_its_span(self):
        # Unchanged behaviour: the words after the mark are still another
        # convention's speech, up to the paragraph end.
        for text, expected in (("“Wait for me", "Wait for me"),
                               ("“Wait for me\n\nNext paragraph.", "Wait for me"),
                               ("「待って", "待って"),
                               ("『まって", "まって"),
                               ("„Warte", "Warte")):
            with self.subTest(text=text):
                spans = get_other_speech_spans(text, "paired_quotes")
                self.assertEqual([expected], [text[start:end] for start, end in spans])
                self.assertIs(True, validate_spoken_spans(spans, text))

    def test_membership_is_tested_against_the_merged_primary_pairs(self):
        # #2420: both membership questions use the primary pairs merged into
        # one range wherever they nest or overlap. In each case the mark sits
        # inside the union but not inside the pair that starts last before
        # it, so testing unmerged pairs reports it as other speech. The
        # controls sit outside every pair and are still reported.
        for text, expected in (
                # an unclosed opener after a nested pair, inside the outer one
                ("“Go «now» then 「wait” he said.", []),
                # a secondary pair straddling two overlapping primary pairs
                ("“Go ‘now «please” fast’ he» said.", []),
                ("“Go «now» then” 「wait", ["wait"]),
                ("“Go” he said ‘now’ fast.", ["now"])):
            with self.subTest(text=text):
                self.assertEqual(
                    expected,
                    [text[start:end] for start, end in
                     get_other_speech_spans(text, "paired_quotes")])

    def test_only_whitespace_makes_an_unclosed_opener_body_empty(self):
        # #2420: the no-body test is whitespace only. Characters that
        # mark_entries' normalization removes (U+2060 WORD JOINER, U+00AD
        # SOFT HYPHEN, a quote mark such as ＂) still yield a span, and so do
        # the other zero-width characters, which normalization keeps.
        for body, normalized_away in (("⁠", True), ("­", True),
                                      ("＂", True), ("​", False),
                                      ("‍", False), ("﻿", False)):
            text = f"“A.” b. “{body}\n\nNext."
            with self.subTest(body=hex(ord(body))):
                self.assertEqual([(9, 10)],
                                 get_other_speech_spans(text, "paired_quotes"))
                self.assertIs(normalized_away,
                              dialogue_spans._normalize(body) == "")

    def test_a_line_straddling_a_no_body_opener_keeps_mains_verdict(self):
        # Gate 1 (#2380 repair): mark_entries' overlap test is keyed on the
        # ENTRY's end, so main marked a line straddling a zero-length span
        # "other_convention", not narration. Returning no span must not change
        # what reaches the audio, so the line is still ambiguous. The last two
        # cases show the boundary: a line that stops at the mark is narration,
        # and a line inside a real pair stays spoken.
        for text, texts, verdicts in (
                ('He said “\n\nHello there.',
                 ["He said Hello there.", "said Hello"],
                 ["other_convention", "other_convention"]),
                ('He said “   \n\nHello there.', ["said Hello"],
                 ["other_convention"]),
                ('“A” he said “\n\n“B” she said.',
                 ["A", "he said B", "she said."],
                 ["spoken", "spoken", "narration"]),
                ('He said “', ["He said"], ["narration"])):
            with self.subTest(text=text):
                self.assertEqual([], get_other_speech_spans(text, "paired_quotes"))
                marked = mark_entries([{"text": entry_text} for entry_text in texts],
                                      text, "paired_quotes")
                actual = ["other_convention" if row.get("dialogue_ambiguity")
                          else "spoken" if row.get("spoken") else "narration"
                          for row in marked]
                self.assertEqual(verdicts, actual)

    _STRADDLE_PREFIXES = ("He said ", "She said ", "Tom muttered ", "Er sagte ",
                          "“A” then ", "“A” he said ")
    _STRADDLE_SUFFIXES = ("Hello there.", "Hello", "there.", "Wait for me",
                          "Zimmer fünf", "A")

    def _straddling_cases(self, count):
        """-> (text, entries) pairs whose entries cross an empty unclosed opener."""
        rng = random.Random(2380)
        cases = [('He said “\n\nHello there.', [{"text": "He said Hello there."}]),
                 ('He said “\n\nHello there.', [{"text": "said Hello"}]),
                 ('He said “   \n\nHello there.', [{"text": "said Hello"}])]
        for _ in range(count):
            opener = rng.choice(self.OPENERS)
            body = rng.choice(("", " ", "\t", "   ", " \t ", "　", "\u00a0"))
            prefix = rng.choice(self._STRADDLE_PREFIXES)
            suffix = rng.choice(self._STRADDLE_SUFFIXES)
            text = (prefix + opener + body
                    + rng.choice(("\n\n", "\n \n", ""))
                    + suffix
                    + rng.choice(("", "\n\n“B” she said.", "\n\nmore words.")))
            cases.append((text, [
                {"speaker": "A", "text": prefix.strip() + " " + suffix},
                {"speaker": "A", "text": prefix.strip()},
                {"speaker": "B", "text": suffix},
            ]))
        return cases

    def test_mark_entries_matches_origin_main_on_straddling_lines(self):
        # Gate 1 differential (#2380 repair): entries built deliberately to
        # straddle an unclosed opener with no body. main marked these lines
        # "other_convention"; the contract fix must leave every entry's output
        # byte-identical, including source_span and speaker fields.
        for index, (text, entries) in enumerate(self._straddling_cases(600)):
            with self.subTest(index=index, text=text):
                used = []

                def frozen_main(value, convention, weak_dash=None, _used=used):
                    _used.append(value)
                    return _main_get_other_speech_spans(value, convention), [], []

                with patch.object(dialogue_spans, "_other_speech_spans", frozen_main):
                    expected = mark_entries([dict(entry) for entry in entries],
                                            text, "paired_quotes")
                actual = mark_entries([dict(entry) for entry in entries], text,
                                      "paired_quotes")
                self.assertTrue(used, "mark_entries did not read the span source")
                self.assertEqual(expected, actual)

    @staticmethod
    def _fixture_text(path):
        raw = Path(path).read_bytes()
        for encoding in ("utf-8", "cp1252"):
            try:
                return raw.decode(encoding)
            except UnicodeDecodeError:
                continue
        return raw.decode("utf-8", "replace")

    def _repo_fixture_texts(self):
        # Synthetic fixtures already in the repo: the text-import fuzz seeds,
        # and the synthetic dialogue-continuity passage joined into one source.
        root = Path(__file__).resolve().parents[2]
        seeds = sorted((root / "tools" / "fuzz" / "corpus" / "txt_import").glob("*.txt"))
        self.assertGreaterEqual(len(seeds), 4)
        texts = [self._fixture_text(path) for path in seeds]
        passage = root / "app" / "experiments" / "fixtures" / "dialogue_continuity_passage.json"
        entries = json.loads(passage.read_text(encoding="utf-8"))["entries"]
        texts.append("\n\n".join(entry["text"] for entry in entries))
        return texts

    _GENERATED_ALPHABET = ("abcXYZ.,;:!?…—–-'\"0123456789\t\n\r"
                           + "".join(dict.fromkeys(
                               mark for pair in dialogue_spans.PAIRED for mark in pair)))

    def _generated_texts(self, count):
        rng = random.Random(2360)
        alphabet = self._GENERATED_ALPHABET
        return ["".join(rng.choice(alphabet) for _ in range(rng.randint(0, 90)))
                for _ in range(count)]

    def test_a_mark_that_closes_a_german_speech_opens_nothing(self):
        # #3692: the pair crosses a blank line, so it is refused. Its closer
        # then opened an unclosed speech, and the tag after it was in doubt.
        speech = "Ich komme morgen.\n\nIch bringe das Buch mit."
        for text, expected in ((f"„{speech}“ sagte er.", ["Ich komme morgen."]),
                               (f"„{speech}“ sagte er.\n\n„Gut.“", ["Ich komme morgen."]),
                               # An opener that nothing closes still counts.
                               (f"„{speech}", ["Ich komme morgen."]),
                               (f"„Gut.“ “{speech}", ["Ich komme morgen."]),
                               (f"“{speech}“ he said.", ["Ich komme morgen.", " he said."])):
            for form in (text, text.replace("\n", "\r\n")):
                with self.subTest(source=form):
                    self.assertEqual(expected, [form[a:b] for a, b in get_other_speech_spans(form, "paired_quotes")])
        source = f"„{speech}“ sagte er."
        rows = [dict(text=t, type="SPOKEN", speaker="ADA") for t in (*speech.split("\n\n"), "sagte er.")]
        after, _ = apply_source_narration(mark_entries(rows, source, "paired_quotes"))
        self.assertEqual(["ADA", "NARRATOR", "NARRATOR"], [row["speaker"] for row in after])

    def test_an_english_speech_after_an_unclosed_german_one_keeps_its_voice(self):
        source = "„Gut.\n\n“It's late.\n\n“We wait here.”" + "\n\n„Ja.“" * 5
        rows = [dict(text=t, type="SPOKEN", speaker="ADA") for t in ("Gut.", "It's late.", "We wait here.", *["Ja."] * 5)]
        for form in (source, source.replace("\n", "\r\n")):
            with self.subTest(source=form):
                self.assertEqual({"ADA"}, {row["speaker"] for row in apply_dialogue_map(rows, form)["entries"]})

    def test_non_empty_spans_are_byte_identical_to_origin_main(self):
        # Differential against a frozen origin/main original. Only spans whose
        # paragraph body is empty or whitespace-only may disappear; every other
        # span must have the same offsets, in the same order.
        texts = (self._repo_fixture_texts()
                 + self._generated_texts(600)
                 + [text for _shape, text in self._no_body_texts()])
        self.assertGreaterEqual(len(texts), 500)
        for index, text in enumerate(texts):
            if _owns_intentional_difference(text):
                # #2395/#2399 inputs, owned by their dedicated tests above.
                continue
            # Main opened a speech at the closer of a refused German pair (#3692).
            closers = dialogue_spans._ambiguous_mark_roles(text)[0]
            expected = [(start, end)
                        for start, end in _main_get_other_speech_spans(text, "paired_quotes")
                        if _has_paragraph_body(text, start, end) and start - 1 not in closers]
            actual = get_other_speech_spans(text, "paired_quotes")
            self.assertEqual(expected, actual, f"text #{index}: {text!r}")


class DialogueEvidenceTests(_ScannerTestCase):
    def test_german_indefinites_do_not_name_a_reporting_speaker(self):
        for clause in ("Niemand antwortete.", "Jemand rief.", "Keiner sagte.", "JEDER fragte.",
                       "sagte Jemand.", "antwortete Niemand.", "erklärte Keiner.",
                       "sagte Irgendjemand.", "sagte Irgendwer.", "sagte Jedes.",
                       "Irgendjemand flüsterte.", "Jede erwiderte.", "Keines murmelte.",
                       "Irgendwer meinte.", "antwortete Niemand — und ging."):
            self.assertFalse(dialogue_spans._has_reporting_clause(clause), clause)
        for clause in ("Herr Niemand antwortete.", "Frau Keiner sagte.", "Dr. Jemand rief.",
                       "antwortete Herr Niemand.", "antwortete Frau Niemand.", "fragte Dr. Jeder.",
                       "Dr. Niemand-Stein antwortete.", "antwortete Dr. Niemand-Stein.",
                       "antwortete Niemand-Stein.", "sagte Jemand-Lenz.", "erklärte Keiner-Wendt.",
                       "antwortete Niemand\u2010Stein.", "antwortete Niemand\u2011Stein.",
                       "antwortete Niemand\u2012Stein.", "antwortete Niemand\u2013Stein.",
                       "antwortete Niemand\u2014Stein.", "antwortete Niemand\u2212Stein.",
                       "sagte Jemand's.", "entgegnete Jemand’", "sagte Niemandʼs.", "sagte Niemands.",
                       "Niemand-Stein antwortete.", "Jemand-Lenz sagte.", "Keiner-Wendt erklärte.",
                       "Hans rief.", "Er sagte.", "Niemand antwortete. Rosa rief.",
                       "Niemand said.", "dijo Rosa.", "он сказал."):
            self.assertTrue(dialogue_spans._has_reporting_clause(clause), clause)
        parts = ("Je dois retourner.", "Tu peux prendre la clé.", "Nous allons rentrer.")
        speech = "« " + "\n\n".join(parts) + " »"
        for lead in ("antwortete Niemand-Stein ", "sagte Jemand-Lenz ", "erklärte Keiner-Wendt ",
                     "antwortete Niemand\u2011Stein ", "Niemand-Stein antwortete ",
                     "antwortete Herr Niemand "):
            source = "En haut.\n\n" + lead + "« Avant.\n\n" + speech
            result = self._map_rows(source, parts)
            self.assertEqual(["NARRATOR"] * 3, [r["speaker"] for r in result["entries"]], lead)
            self.assertEqual(3, len(result["narration_changes"]), lead)
        for lead in ("antwortete Niemand ", "Niemand flüsterte "):
            source = "En haut.\n\n" + lead + "« Avant.\n\n" + speech
            result = self._map_rows(source, parts)
            self.assertEqual(["ADA"] * 3, [r["speaker"] for r in result["entries"]], lead)
            self.assertEqual(3, result["ambiguous"], lead)

    def test_german_titled_and_compound_surnames_remain_reporting_clauses(self):
        for title in ("Dr.", "Prof.", "Hr.", "Fr.", "Frl.", "Mr.", "Mrs.", "Ms.",
                      "St.", "Rev.", "Gen.", "Col.", "Lt.", "Capt.", "Sgt.", "Mag.",
                      "Ing.", "Dipl.", "Mme.", "Mlle.", "Sra.", "Sr.", "Srta.",
                      "Insp.", "Det.", "Sen.", "Msgr.", "Comdr.", "M.",
                      "Prof. Dr.", "Fr. Prof. Dr.", "Herr Prof.", "Frau Dr.",
                      "Dipl.-Ing.", "Dr. med.", "Dr. phil.", "Dr. jur.", "Dr. rer. nat."):
            clause = f"{title} Jemand rief."
            self.assertTrue(dialogue_spans._has_reporting_clause(clause), clause)
        for clause in ("Hr. Niemand antwortete.", "Prof. Dr. Jemand von Stein rief.",
                       "Dr. Jemand von Stein rief.", "Und Prof. Jemand rief.",
                       "Prof. Alle sagten.", "Pr\u00adof. Jemand rief.",
                       "rief Prof. Jemand.", "antwortete Hr. Niemand.",
                       "rief Jemand von Stein.", "rief Niemand\u00adStein.",
                       "rief Niemand\u2060Stein.", "rief Niemand\u200bStein.",
                       "rief Niemand\u0301.", "rief Jemand Müller.", "rief Niemand Stein.",
                       "rief Niemand zu Berg.", "rief Niemand zum Berg.",
                       "rief Niemand zur Linde.",
                       "rief Jemand van Berg.", "rief Niemand van der Berg.",
                       "rief Niemand van den Berg.", "rief Jemand van de Berg.",
                       "rief Jemand von und zu Guttenberg.",
                       "rief Jemand de Vries.", "rief Niemand de la Cruz.",
                       "rief Jemand de los Santos.", "rief Jemand de las Casas.",
                       "rief Jemand de le Roi.", "rief Jemand del Rio.",
                       "rief Niemand della Rovere.", "rief Jemand da Silva.",
                       "rief Niemand di Caprio.", "rief Jemand du Bois.",
                       "rief Niemand des Champs.", "rief Jemand d'Artagnan.",
                       "rief Jemand d’Artagnan.", "rief Alle von Stein.",
                       "Jemand von Stein rief.", "Jemand Müller rief.",
                       "Niemand zu Berg antwortete.", "Niemand\u00adStein rief.",
                       "Niemand\u2060Stein rief.", "word " * 60 + "Prof. Jemand rief."):
            self.assertTrue(dialogue_spans._has_reporting_clause(clause), clause)
        for clause in ("Alle sagten.", "sagten Alle.", "sagten alle.",
                       "Nie\u00admand rief.", "rief Jemand.", "rief Jemand\u00ad.",
                       "rief Niemand\u200b.", "sagte Niemand leise.",
                       "antwortete jemand, der wartete.", "antwortete Jemand, der wartete.",
                       "sagte Niemand ein Wort.", "rief Jemand im Dunkeln.",
                       "rief Jemand von uns.", "rief Niemand zu spät.",
                       "rief Jemand von.", "rief Jemand von der.",
                       "rief Jemand von der straße.", "rief Jemand von einem Berg.",
                       "rief Jemand der Alte.",
                       "rief Jemand und Anna.", "rief Jemand (Stein).",
                       "rief Jemand von (Stein).", "rief Jemand 123 Stein.",
                       "Er wartete. Jemand rief.", "Er weiß, was er mag. Jemand rief.",
                       "Miss. Jemand rief.", "Prof, Jemand rief.",
                       "Prof: Jemand rief.", "Prof; Jemand rief.",
                       "Prof? Jemand rief.", "Prof… Jemand rief.",
                       "Prof. (Prof). Jemand rief.", "Prof.\nJemand rief.",
                       "Prof. ... Jemand rief.", "Prof. Jemand. Niemand antwortete.",
                       "med. Jemand rief.", "Dr. und med. Jemand rief.",
                       "Dr. a b med. Jemand rief.", "Prof. Rief Jemand? Jemand sagte.",
                       ". Jemand rief."):
            self.assertFalse(dialogue_spans._has_reporting_clause(clause), clause)
        for clause, delimiter in (("Prof:", ":"), (".", "."), ("(Prof).", "."), ("Prof", ".")):
            self.assertIs(dialogue_spans._is_reporting_title_clause(clause, delimiter), False, clause)
        for rest in (".", " leise.", " von (Stein).", " von einem Berg.", " von.",
                     "", " ", " von", " von der"):
            self.assertIs(dialogue_spans._has_german_surname_continuation(rest), False, rest)
        with self.assertRaises(TypeError):
            dialogue_spans._is_reporting_title_clause("Prof.", ".", False)
        with self.assertRaises(TypeError):
            dialogue_spans._resolve_german_indefinite_clause("Jemand rief.", False)
        with self.assertRaises(TypeError):
            dialogue_spans._has_german_surname_continuation(" Stein", True)
        parts = ("Je dois chercher le sac.", "Tu peux attendre ici.", "Nous allons repartir.")
        speech = "« " + "\n\n".join(parts) + " »"
        for lead in ("Prof. Jemand rief", "Hr. Niemand antwortete", "Prof. Dr. Jemand rief",
                     "rief Jemand von Stein", "rief Niemand\u00adStein", "rief Jemand Müller",
                     "rief Niemand zu Berg", "Jemand von Stein rief", "Niemand\u00adStein rief"):
            for pad in ("", " "):
                source = f"Intro.\n\n{lead} «{pad}Avant.\n\n{speech}"
                result = self._map_rows(source, parts)
                self.assertEqual(["NARRATOR"] * 3, [r["speaker"] for r in result["entries"]], (lead, pad))
                self.assertEqual(0, result["ambiguous"], (lead, pad))
        for lead in ("Jemand rief", "Niemand antwortete", "Alle sagten",
                     "rief Jemand", "sagte Niemand leise"):
            source = f"Intro.\n\n{lead} « Avant.\n\n{speech}"
            result = self._map_rows(source, parts)
            self.assertEqual(["ADA"] * 3, [r["speaker"] for r in result["entries"]], lead)
            self.assertEqual(3, result["ambiguous"], lead)

    def test_academic_qualifiers_stay_with_the_reporting_name(self):
        for title in ("Dr. h.c.", "Dr. habil.", "Prof. Dr. rer. nat.", "Dr. Dr. h. c. mult.",
                      "Dokt.", "Prof. Dr. J.", "Dr.-Ing.",
                      "Dr. med. dent.", "Dr. iur.", "Dr. sc. hum.", "Dr. h.\u202fc."):
            for tag in (f"{title} Jemand rief.", f"antwortete {title} Niemand."):
                self.assertTrue(dialogue_spans._has_reporting_clause(tag), tag)
        self.assertTrue(dialogue_spans._has_reporting_clause("Es war still. A. Jemand rief."))
        for tag in ("Das war gut. Jemand rief.", "h.c. Niemand rief.", "Dr. h.c.\nJemand rief.",
                    "Dr. habil. Er ging. Niemand rief.", "Dr. med. jemand rief.",
                    "Dr. rief. Jemand rief.", "Dr. jemand. Niemand rief."):
            self.assertFalse(dialogue_spans._has_reporting_clause(tag), tag)

    def test_compound_reporting_names_need_a_capitalized_head_in_both_orders(self):
        for suffix in ("de l’Orme", "de l'Orme", "ter Horst", "ten Brink", "dell’Olio",
                       "van der Waals", "van den Berg", "af Geijerstam", "dos Santos",
                       "von und zu Stein", "van 't Hoff", "van ’t Hoff"):
            for tag in (f"rief Jemand {suffix}.", f"Niemand {suffix} antwortete."):
                self.assertTrue(dialogue_spans._has_reporting_clause(tag), tag)
        self.assertTrue(dialogue_spans._has_reporting_clause("Jemand zur Lippe flüsterte."))
        self.assertTrue(dialogue_spans._has_reporting_clause("rief Jemand ter Horst leise."))
        self.assertTrue(dialogue_spans._has_reporting_clause("Jemand de la Vallée Poussin rief."))
        self.assertFalse(dialogue_spans._has_reporting_clause("Jemand von Stein und dann rief."))
        for suffix in ("von uns", "von dort", "aus dem Haus", "zu mir", "ter horst",
                       "de l’orme", "de la", "im Dunkeln", "in Berlin", "der Alte"):
            for tag in (f"rief Jemand {suffix}.", f"Niemand {suffix} antwortete."):
                self.assertFalse(dialogue_spans._has_reporting_clause(tag), tag)

    def test_german_articles_and_prepositional_phrases_stay_unresolved_after_indefinites(self):
        parts = ("Je dois rendre le livre.", "Tu peux garder la lampe.", "Nous allons fermer la porte.")
        speech = "« " + "\n\n".join(parts) + " »"
        for suffix in ("von der Polizei", "von der Feuerwehr", "von der Post",
                       "von der Straße", "von der Firma", "von der Leyen",
                       "von dem Kind", "von dem Haus", "von dem Bussche",
                       "von den Nachbarn", "vom Amt", "vom Stein",
                       "den Namen", "den Arzt", "den Satz", "den ganzen Satz",
                       "dem Kind", "der Lehrerin", "die Nummer", "das Wort", "das Neves",
                       "aus der Stadt", "vor der Tür", "zu der Tür", "zu dem Haus",
                       "zu den Leuten"):
            for tag in (f"Jemand {suffix} rief", f"rief Jemand {suffix}",
                        f"Niemand {suffix} rief", f"rief Niemand {suffix}"):
                self.assertFalse(dialogue_spans._has_reporting_clause(tag), tag)
                self.assertFalse(dialogue_spans._has_reporting_clause(tag + "."), tag)
        for tag in ("jemand von Berg rief.", "rief jemand von Berg.",
                    "Jemand von Stein und Anna rief.",
                    "Jemand von Stein leise rief.", "Jemand von und zu rief."):
            self.assertFalse(dialogue_spans._has_reporting_clause(tag), tag)
        self.assertIsNone(dialogue_spans._resolve_german_indefinite_clause(
            "Jemand von der Polizei rief.", titled=False))
        self.assertIsNone(dialogue_spans._resolve_german_indefinite_clause(
            "Jemand rief.", titled=False))
        self.assertIsNone(dialogue_spans._resolve_german_indefinite_clause(
            "rief Jemand den Namen.", titled=False))
        for lead in ("Jemand von der Polizei rief", "rief Jemand den Namen",
                     "Jemand von dem Kind rief", "Jemand von den Nachbarn rief",
                     "Jemand vom Amt rief", "Jemand aus der Stadt rief",
                     "rief Jemand dem Kind", "rief Jemand die Nummer",
                     "rief Jemand das Wort"):
            source = f"Intro.\n\n{lead} « Avant.\n\n{speech}"
            result = self._map_rows(source, parts)
            self.assertEqual(["ADA"] * 3, [r["speaker"] for r in result["entries"]], lead)
            self.assertEqual(3, result["ambiguous"], lead)
            self.assertEqual([], result["narration_changes"], lead)
        for lead in ("Jemand von Berg rief", "rief Jemand von Berg",
                     "Jemand zu Berg rief", "Jemand de l’Orme rief",
                     "rief Jemand de l’Orme", "Jemand ter Horst rief",
                     "Jemand van Berg rief", "Jemand van Den Berg rief",
                     "Jemand de La Fontaine rief", "Jemand van de Berg rief",
                     "Jemand van 't Veer rief", "Jemand von und zu Hohenberg rief",
                     "Jemand de los Ríos rief", "Jemand Vega Morales rief",
                     "Jemand Smith O’Connor rief", "Jemand d’Ávila rief",
                     "Jemand D’Almeida rief", "Jemand del Toro rief"):
            self.assertTrue(dialogue_spans._has_reporting_clause(lead + "."), lead)
            source = f"Intro.\n\n{lead} « Avant.\n\n{speech}"
            result = self._map_rows(source, parts)
            self.assertEqual(["NARRATOR"] * 3, [r["speaker"] for r in result["entries"]], lead)
            self.assertEqual(0, result["ambiguous"], lead)
            self.assertEqual(3, len(result["narration_changes"]), lead)

    def test_subject_first_extended_indefinites_enforce_shared_predicate_checks(self):
        parts = ("Je dois rendre le livre.", "Tu peux garder la lampe.", "Nous allons fermer la porte.")
        speech = "« " + "\n\n".join(parts) + " »"
        for lead in ("Jemand von Berg rief den Arzt an",
                     "Jemand von Berg rief an",
                     "Jemand von Berg rief nach Hilfe",
                     "Jemand von Stein rief den Namen",
                     "Dr. Jemand rief den Arzt an",
                     "Dr. med. Jemand rief den Arzt",
                     "Dr. h.c. Jemand von Berg rief den Arzt an",
                     "Jemand de l’Orme rief seinen Bruder an",
                     "Jemand von Berg sagte kein Wort",
                     "Jemand von Berg fragte nach dem Weg",
                     "Jemand von Berg rief leise"):
            self.assertFalse(dialogue_spans._has_reporting_clause(lead), lead)
            self.assertFalse(dialogue_spans._has_reporting_clause(lead + "."), lead)
            source = f"Intro.\n\n{lead} « Avant.\n\n{speech}"
            result = self._map_rows(source, parts)
            self.assertEqual(["ADA"] * 3, [r["speaker"] for r in result["entries"]], lead)
            self.assertEqual(3, result["ambiguous"], lead)
            self.assertEqual([], result["narration_changes"], lead)
        for lead in ("Jemand von Berg rief", "Jemand de l’Orme flüsterte",
                     "Jemand von und zu Hohenberg antwortete",
                     "Dr. med. Jemand rief", "rief Jemand von Berg leise"):
            self.assertTrue(dialogue_spans._has_reporting_clause(lead), lead)
            self.assertTrue(dialogue_spans._has_reporting_clause(lead + "."), lead)
            source = f"Intro.\n\n{lead} « Avant.\n\n{speech}"
            result = self._map_rows(source, parts)
            self.assertEqual(["NARRATOR"] * 3, [r["speaker"] for r in result["entries"]], lead)
            self.assertEqual(0, result["ambiguous"], lead)
            self.assertEqual(3, len(result["narration_changes"]), lead)

    def test_title_qualifiers_accept_case_and_unicode_variants_only(self):
        parts = ("Je dois rendre le livre.", "Tu peux garder la lampe.", "Nous allons fermer la porte.")
        speech = "« " + "\n\n".join(parts) + " »"
        for title in ("Dr. Med.", "Dr. Phil.", "Dr. Jur.", "Dr. Rer. Nat.",
                      "Dr. Habil.", "Dr. Mult.", "Prof. Dr. H.C.",
                      "Dr. med. univ.", "Prof. Dr. rer. soc.",
                      "Dr. med. É.", "Dr. med. E\u0301.", "Dr. med. J\u0301.",
                      "Dr. h.\u2009c. mult.", "Dr. h.\u00a0c. mult.",
                      "Dr. h.\u202fc. mult.", "Dr. ès sci.", "Dr. e\u0300s sci.",
                      "Dr. med. M.-L.", "Dr. med. M.\u2010L.",
                      "Dr. med.-dent.", "Dr. med.\u2010dent.", "Dr. med.\u2011dent."):
            lead = f"{title} Jemand flüsterte"
            self.assertTrue(dialogue_spans._has_reporting_clause(lead), lead)
            self.assertTrue(dialogue_spans._has_reporting_clause(lead + "."), lead)
            source = f"Intro.\n\n{lead} « Avant.\n\n{speech}"
            result = self._map_rows(source, parts)
            self.assertEqual(["NARRATOR"] * 3, [r["speaker"] for r in result["entries"]], lead)
            self.assertEqual(0, result["ambiguous"], lead)
            self.assertEqual(3, len(result["narration_changes"]), lead)
        for lead in ("Das war gut. Jemand rief", "Dr. Gut. Jemand rief",
                     "Dr. und. Jemand rief", "Dr. etc. Jemand rief",
                     "Dr. 1. Jemand rief", "Dr. ès. Jemand rief",
                     "Dr. — Jemand rief", "Dr. h.c.\nJemand rief",
                     "Dr.\nh.c. Jemand rief", "Dr. h.\nc. Jemand rief",
                     "Dr. Med. Jemand rief den Arzt"):
            self.assertFalse(dialogue_spans._has_reporting_clause(lead), lead)
            self.assertFalse(dialogue_spans._has_reporting_clause(lead + "."), lead)
            source = f"Intro.\n\n{lead} « Avant.\n\n{speech}"
            result = self._map_rows(source, parts)
            self.assertEqual(["ADA"] * 3, [r["speaker"] for r in result["entries"]], lead)
            self.assertEqual(3, result["ambiguous"], lead)
            self.assertEqual([], result["narration_changes"], lead)

    def test_qualified_reporters_block_recovery_after_a_spaced_opener(self):
        parts = ("Je dois rentrer.", "Tu peux rester ici.", "Nous allons partir.")
        speech = "« " + "\n\n".join(parts) + " »"
        for lead in ("Dr. h.c. Jemand rief", "Dr. habil. Niemand rief", "rief Jemand de l’Orme",
                     "rief Niemand ter Horst", "Jemand van den Berg rief"):
            source = f"Intro.\n\n{lead} « Avant.\n\n{speech}"
            result = self._map_rows(source, parts)
            self.assertEqual(["NARRATOR"] * 3, [row["speaker"] for row in result["entries"]], lead)
            self.assertEqual(0, result["ambiguous"], lead)

    def test_persian_join_control_preserves_the_printed_label_and_anchor(self):
        name = "امیر\u200cعلی"
        self.assertEqual([(9, name)], speaker_labels(name + " “سلام.”", 1, [name]))
        self.assertEqual([], speaker_labels(name + " “سلام.”", 1, ["علی"]))
        self.assertEqual([], speaker_labels("ا\u200c “سلام.”", 1, ["ا\u200c"]))
        source = "\n".join(f"{name} “سلام{i}.”" for i in range(6))
        rows = [dict(text=f"سلام{i}.", speaker=name if i else "MIRA") for i in range(6)]
        mapped = apply_dialogue_map(rows, source)
        self.assertEqual(1, len(mapped["speaker_changes"]))
        for row in mapped["entries"]:
            self.assertEqual(name, row["speaker"])
            self.assertEqual(row["text"], source[slice(*row["source_span"])])

    def _map_rows(self, source, parts):
        rows = [dict(text=t, type="SPOKEN", speaker="ADA") for t in parts]
        result = apply_dialogue_map(rows, source + QuoteLineBreakRegionTests._ANCHORS)
        self.assertEqual(len(parts), result["located"])
        for row in result["entries"]:
            self.assertEqual(row["text"], source[slice(*row["source_span"])])
        return result

    def test_french_unreopened_paragraphs_keep_the_voice(self):
        parts = ("Vous pouvez ouvrir.", "Je vais tenir la porte.", "Nous devons partir.")
        for left in " \xa0\u202f":
            for right in " \xa0\u202f":
                source = "«" + left + "\n\n".join(parts) + right + "»"
                result = self._map_rows(source, parts)
                self.assertEqual(3, result["ambiguous"])
                self.assertEqual([], result["narration_changes"])
        for subject, verbs in (("Je", "peux dois vais"), ("Tu", "peux dois vas"),
                               ("Nous", "pouvons devons allons"), ("Vous", "pouvez devez allez")):
            for verb in verbs.split():
                self.assertTrue(dialogue_spans._is_plain_speech_row(f"{subject} {verb} rester."))
        for row in ("Tu vaseline ici.", "Il peut partir.", "Tu vais partir.", "Vous pouvez.", "Je dois.", "Nous allons."):
            self.assertFalse(dialogue_spans._is_plain_speech_row(row))
        closed = f"« {parts[0]} »\n\n{parts[1]}\n\n« {parts[2]} »"
        self.assertEqual(["ADA", "NARRATOR", "ADA"],
                         [r["speaker"] for r in self._map_rows(closed, parts)["entries"]])

    def test_spaced_repeated_opener_does_not_recover_a_partial_speech(self):
        parts = ("Tu vas rester ici.", "Nous pouvons attendre.", "Vous devez sortir.")
        speech = "« " + "\n\n".join(parts) + " »"
        for lead in ("", " " * 600, "Nora dit : ", "Nora dit ", "Elle entra. Nora dit ", "Texte : ",
                     "Nora se retourna. Elle répondit "):
            for space in (" ", "\t", "\xa0", "\u202f"):
                source = "Intro.\n\n" + lead + "«" + space + "Avant.\n\n" + speech
                self.assertEqual(3, len(self._map_rows(source, parts)["narration_changes"]), lead)
        self.assertIs(dialogue_spans._is_spaced_guillemet_opener("«Avant", 0), False)
        self.assertIs(dialogue_spans._is_spaced_guillemet_opener("«\tAvant.", 0), True)
        for lead in ("Note ", "Note" + " " * 600, "Nora dit" + " " * 513, "Note\n" + " " * 600):
            source = lead + "« Avant.\n\n" + speech
            self.assertEqual(3, self._map_rows(source, parts)["ambiguous"], lead)

    def test_spaced_opener_separates_paragraph_indent_from_bounded_lead(self):
        for lead, expected in (
                ("   ", True), ("Note" * 80 + "\n\n   ", True),
                ("Nora dit : " + " " * 510, True), ("Nora dit : " + " " * 511, False),
                ("   X", False), ("Go:", True)):
            source = lead + "« Avant."
            with self.subTest(lead=lead):
                self.assertIs(dialogue_spans._is_spaced_guillemet_opener(source, len(lead)), expected)

    def test_repeat_opener_only_blocks_its_own_damaged_pair(self):
        class PrintedText(str):
            # Equal marks need not share an object.
            def __getitem__(self, key):
                return PrintedText(super().__getitem__(key))

        def spans(source):
            return list(dialogue_spans._get_unreopened_spans(source, set(), lambda *_: False))

        for prefix, pair in (("“Lost.", "“”"), ("« Avant.", "«»"), ("6“…Lost.", "“”")):
            source = PrintedText(prefix + "\n\n" + pair[0] + "First.\n\nLast." + pair[1])
            self.assertEqual([], spans(source))
            more = source + "\n\n“New.\n\nEnd.”"
            self.assertEqual([(more.index("New."), len(more) - 1)], spans(more))
        for prefix, pair in (("「Lost.", "“”"), ("“Lost.", "「」"), ('" Lost.', '""')):
            source = prefix + "\n\n" + pair[0] + "First.\n\nLast." + pair[1]
            self.assertEqual([(source.index("First."), len(source) - 1)], spans(source))

    def test_dropped_g_progressive_keeps_its_voice_but_closing_quotes_stop_it(self):
        for middle in ("We’re comin’ soon.", "I'm headin' home.", "You’re goin' outside.",
                       "We’re settlin’ in.", "I’m goin’ home.", "You’re talkin’ fast.",
                       "I’m waitin’ here.", "I’m runnin’ late.", "WE’RE COMIN’.",
                       "I’M GOIN’ HOME.", "YOU’RE WAITIN’ HERE.", "we’re settlin’ in."):
            parts = ("You can wait.", middle, "I will stay.")
            result = self._map_rows("“" + "\n\n".join(parts) + "”", parts)
            self.assertEqual(3, result["ambiguous"], middle)
            self.assertEqual([], result["narration_changes"])
        for bad in ("We’re comin’ soon: wait.", "I can wait’ here.", "We’re comin’soon.", "We’re comin’ soon.’",
                    "‘We’re comin’ soon.’", "You’re callin’ [now].", "I can watch ‘you’.",
                    "I’m thinkin’ ‘no’.", "I’m thinkin’ ’bout it.", "I’m thinkin’ twice’ today.",
                    "I’m within’ reach.", "we’re within’ reach.", "you’re certain’ now.",
                    "I’m certain’ of it.", "You’re Berlin’ bound.",
                    "YOU’RE BERLIN’ BOUND.", "I’m cabin’ crazy.", "I’m captain’ now.",
                    "I’m begin’ now.", "You’re again’ late.", "I’m maudlin’ tonight.",
                    "I’m akin’ to him.", "I’m paladin’ class.", "I’m qxzpin’ now.",
                    "I’m Comin’ soon.", "We’re COMIN’ soon.", "WE’RE Comin’ soon.", "WE’RE comin’ soon."):
            source = f"“You can wait.\n\n{bad}\n\nI will stay.”"
            self.assertEqual([], list(dialogue_spans._get_unreopened_spans(source, set(), lambda *_: False)), bad)
        for row in ("I’m within’ reach.", "we’re within’ reach.", "you’re certain’ now.",
                    "I’m certain’ of it.", "We’re in Berlin’ today.",
                    "You’re Berlin’ bound.", "YOU’RE BERLIN’ BOUND.", "She’s in the cabin’ now.",
                    "I’m cabin’ crazy.", "He’s the captain’ here.", "I’m captain’ now.",
                    "We’ll begin’ soon.", "I’m begin’ now.", "Try again’ later.",
                    "You’re again’ late.", "I’m maudlin’ tonight.", "I’m akin’ to him.",
                    "I’m paladin’ class.", "I’m qxzpin’ now.", "I’m Comin’ soon.",
                    "We’re COMIN’ soon.", "WE’RE Comin’ soon.", "WE’RE comin’ soon.",
                    "She’s comin’ soon.", "He’s runnin’ late.", "They’re goin’ home.",
                    "Nothin’ to see.", "’Bout time we left.", "We’re comin’ she said."):
            self.assertFalse(dialogue_spans._is_plain_speech_row(row), row)
        for middle in ("Wait’ near the door.", "‘We’re comin’ soon.’", "We’re comin’ soon.’",
                       "We’re comin’soon.", "She’s comin’ soon.", "He’s runnin’ late.",
                       "They’re goin’ home.", "Nothin’ to see.", "We’re home’ now.",
                       "We’re comin’ [soon].", "We’re comin’ soon: wait.", "We’re comin’ she said.",
                       "I’m within’ reach.", "we’re within’ reach.", "you’re certain’ now.",
                       "I’m certain’ of it.", "We’re in Berlin’ today.",
                       "You’re Berlin’ bound.", "YOU’RE BERLIN’ BOUND.", "She’s in the cabin’ now.",
                       "He’s the captain’ here.", "We’ll begin’ soon.", "Try again’ later.",
                       "You’re again’ late.", "I’m Comin’ soon.", "We’re COMIN’ soon.",
                       "WE’RE Comin’ soon.", "I’m thinkin’ ‘no’.", "I’m thinkin’ ’bout it.",
                       "’Bout time we left."):
            parts = ("You can wait.", middle, "I will stay.")
            result = self._map_rows("“" + "\n\n".join(parts) + "”", parts)
            self.assertEqual("NARRATOR", result["entries"][-1]["speaker"], middle)
        for middle in ("we’re within’ reach.", "you’re certain’ now."):
            parts = ("You can wait.", middle, "I will stay.")
            source = "“" + "\n\n".join(parts) + "”"
            self.assertEqual([], list(dialogue_spans._get_unreopened_spans(source, set(), lambda *_: False)), middle)
            result = self._map_rows(source, parts)
            self.assertEqual(["ADA", "NARRATOR", "NARRATOR"],
                             [row["speaker"] for row in result["entries"]], middle)
            self.assertEqual(2, len(result["narration_changes"]), middle)
            self.assertEqual(1, result["ambiguous"], middle)


class MarkEntriesTest(_ScannerTestCase):
    SOURCE = ('Mirta looked over. “Did the parcel reach you, Vunaro?”\n\n'
              'He said nothing for a moment, thinking it over carefully.\n\n'
              '“It came on Friday,” he admitted at last.\n')

    def test_dialogue_map_compiles_with_warnings_as_errors(self):
        for mod in (aisha_quote_conventions, *aisha_quote_conventions._PARTS, aisha_dash_dialogue,
                    dialogue_spans):
            source = Path(mod.__file__)
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                compile(source.read_bytes(), str(source), "exec")

    def test_two_row_speech_keeps_the_original_map_and_raw_offsets(self):
        # Owner option B for #3048. The shared reader needs to distinguish
        # a second speech paragraph from a report before we can keep both.
        for pair, first, last, speakers in (
                ("「」", "最初の段落がここで終わる。", "次の段落も話が続いている。", ["TARO", "NARRATOR"]),
                ('""', "Check the new lock.", "Bring the brass key.", ["NARRATOR", "NARRATOR"])):
            for gap in ("\n\n", "\r\n\r\n", "\n\n\n\n", "\r\n \r\n"):
                source = pair[0] + first + gap + last + pair[1]
                with self.subTest(source=source):
                    regions = analyze_outer_quote_regions(source)["regions"]
                    self.assertEqual(["SPOKEN", "SPOKEN"], [r["type"] for r in regions])
                    rows = [dict(r, speaker="TARO") for r in regions]
                    marked = mark_entries(rows, source, "paired_quotes")
                    mapped, changes = apply_source_narration(marked)
                    self.assertEqual(speakers, [r["speaker"] for r in mapped])
                    reset = dict(type="source_narration", before="TARO", after="NARRATOR")
                    self.assertEqual([reset] * speakers.count("NARRATOR"), changes)
                    for row in mapped:
                        self.assertEqual(row["text"], source[slice(*row["source_span"])])
                        if row["speaker"] == "TARO":
                            self.assertNotIn("spoken", row)
                            self.assertEqual("other_convention", row["dialogue_ambiguity"])
                        else:
                            self.assertIs(row["spoken"], False)
                            self.assertNotIn("dialogue_ambiguity", row)
                    auto = apply_dialogue_map(rows, source + '\n\n"One." "Two." "Three." "Four." "Five."')
                    self.assertEqual((mapped, changes), (auto["entries"], auto["narration_changes"]))

        # Even two modal clauses lack the interior row that licenses a repair.
        self._assert_continuation_map(("I can wait here.", "We can go now."), False)
        self._assert_continuation_map(("I can wait here.", "We can stay.", "We can go now."), True)

    def test_splitting_a_paragraph_does_not_create_a_continuation(self):
        from badigadi_source_chunks import _safe_cut_points

        speech = ("I can help.", "We could stay low.", "You must wait.")
        for parts in (("Lift the pin.", "We could stay low.", "A guard bolted the door."), speech):
            first, middle, last = parts
            for gap in ("\n\n", "\r\n \r\n\r\n", "\n\n \t\n\n", "\u2029", "\n\n\u2060\n\n"):
                source = f"「{first}{gap}{middle} {last}」"
                for split in ((first, middle + " " + last), parts):
                    with self.subTest(source=source, split=split):
                        rows = [dict(text=t, speaker="ELI", type="SPOKEN") for t in split]
                        marked = mark_entries(rows, source, "paired_quotes")
                        after, changes = apply_source_narration(marked)
                        self.assertEqual(["ELI"] + ["NARRATOR"] * (len(split) - 1),
                                         [r["speaker"] for r in after])
                        self.assertEqual(split, tuple(source[slice(*r["source_span"])] for r in after))
                        auto = apply_dialogue_map(rows, source + '\n\n"One." "Two." "Three." "Four." "Five."')
                        self.assertEqual((after, changes), (auto["entries"], auto["narration_changes"]))
                        if gap == "\n\n" and first == "Lift the pin.":
                            self.assertEqual([14, 15, 34], _safe_cut_points(source, "paired_quotes"))
        self._assert_continuation_map(speech, True)

    def test_both_edges_need_speech_evidence(self):
        middle = "We could stay low."
        for report in ("と真帆はささやいた。", "沈宁低声回答道。", "Rowan answered breathlessly.",
                       "The motor hushed。 Rowan answered softly.", "erwiderte die Schaffnerin."):
            for partner in ("Lift the pin.", "You can wait here."):
                with self.subTest(report=report, partner=partner):
                    self._assert_continuation_map((report, middle, partner), False)
                    self._assert_continuation_map((partner, middle, report), False)
        self._assert_continuation_map(("Lift the pin.", middle, "Keep the door barred."), False)
        self._assert_continuation_map(("I can help.", middle, "You must wait."), True)

    def test_only_plain_whole_paragraphs_extend_an_unreopened_speech(self):
        anchors = '\n\n"One." "Two." "Three." "Four." "Five." "Six."'
        for opener, closer in dialogue_spans.PAIRED:
            for gap in ("\n\n", "\r\n \t\r\n", "\r\r", "\n\n \n\n", "\u2029"):
                with self.subTest(opener=opener, closer=closer, gap=gap):
                    lines = ("You can open it.", "I will hold it level.", "We can slide it back.")
                    source = opener + gap.join(lines) + closer
                    self.assertEqual([], spoken_spans(source, "paired_quotes"))
                    rows = [dict(text=t, speaker="ADA") for t in lines]
                    result = apply_dialogue_map(rows, source + anchors)
                    self.assertEqual(3, result["ambiguous"])
                    self.assertEqual([], result["narration_changes"])
                    for row in result["entries"]:
                        self.assertEqual("ADA", row["speaker"])
                        self.assertEqual(row["text"], source[slice(*row["source_span"])])
        for middle in ("Rue lifted the chain. ‘Leave!’ Eli caught her cuff.",
                       "‹Leave!›", "‚Leave!‘", "「待て！」", '"Wait!"', "6′ 3″", "6' wide",
                       "She said.", "ha dicho Ana.", "ha respondido Rosa.", "antwortete Rosa.",
                       "RUE: Stop.", "<i>Pause.</i>", "Wait.</em>", "[Pause.]", "— Wait!",
                       "﹁Stop!﹂", "﹃Stop!﹄", "〈Stop!〉", "❝Stop!❞", "Wait’ near the wall."):
            with self.subTest(middle=middle):
                source = f'“Listen.\n\n{middle}\n\nStay here.”'
                rows = [dict(text=t, speaker="ADA") for t in ("Listen.", middle, "Stay here.")]
                marked = mark_entries(rows, source, "paired_quotes")
                self.assertIs(marked[-1].get("spoken"), False)
                self.assertEqual([source.index("Stay here."), len(source) - 1], marked[-1]["source_span"])
        for middle in ("Stop, Rue replied, at once.", "と美奈が答えた。", "She said."):
            source = f'“Listen.\n\n{middle}\n\nStay here.”'
            self.assertNotIn((1, len(source) - 1), get_other_speech_spans(source, "paired_quotes"))
        # Establish the direction first so the stray final mark cannot
        # open a primary pair with one of the controls.
        source = '«One.» «Two.» «Three.»\n\n»Listen.\n\nStay here.«'
        rows = [dict(text=t, speaker="ADA") for t in ("Listen.", "Stay here.")]
        self.assertIs(mark_entries(rows, source, "paired_quotes")[-1].get("spoken"), False)
        # Even a speech reading cannot reverse the book's established direction.
        reading = analyze_outer_quote_regions(source.replace("»Listen.", "«Listen.")[:-1] + "»")
        with patch_family(PASS_QUALITY_FAMILY, "analyze_outer_quote_regions", return_value=reading):
            self.assertIs(mark_entries(rows, source, "paired_quotes")[-1].get("spoken"), False)
        for source in ('“\n\nStay here.”', '“Listen.\n\nStay here.\n\n  ”',
                       'She began: “Listen.\n\nStay here.”', '“Listen.\n\nStay here.」',
                       '“Start.\n\n“Listen.\n\nStay here.”',
                       '“Listen.\n\nStay here. 6\u202f”', '“Listen.\n\nStay here. 6”', '“Listen.\n\nStay here.”…'):
            with self.subTest(source=source):
                rows = [dict(text=t, speaker="ADA") for t in ("Listen.", "Stay here.", "6") if t in source]
                marked = mark_entries(rows, source, "paired_quotes")
                self.assertIs(marked[-1].get("spoken"), False)

    def test_unreopened_speech_requires_all_rows_to_agree(self):
        lines = ("You can wait.", "I can hear the rain.", "We must go.")
        for opener, closer in (("「", "」"), ("“", "”"), ('"', '"')):
            for intact in (False, True):
                source = (opener + lines[0] + (closer if intact else "") + "\n\n"
                          + lines[1] + "\n\n" + (opener if intact else "") + lines[2] + closer)
                for speakers in (("ADA", "ADA", "ADA"), ("ADA", "ADA", "BEA"),
                                 ("ADA", "NARRATOR", "ADA"), ("ADA", "BEA", "ADA"),
                                 ("ADA", "", "ADA"), ("ADA", "ADA", "NARRATOR")):
                    with self.subTest(source=source, speakers=speakers):
                        rows = [dict(text=t, speaker=v) for t, v in zip(lines, speakers, strict=True)]
                        marked = mark_entries(rows, source, "paired_quotes")
                        keep = not intact and speakers == ("ADA", "ADA", "ADA")
                        self.assertEqual(None if keep else False, marked[1].get("spoken"))
                        self.assertEqual("other_convention" if keep else None,
                                         marked[1].get("dialogue_ambiguity"))
                        mapped, _ = apply_source_narration(marked)
                        self.assertEqual("ADA" if keep else "NARRATOR", mapped[1]["speaker"])
                        for row in mapped:
                            self.assertEqual(row["text"], source[slice(*row["source_span"])])
        source = "「First.\n\nSecond.」"
        for speaker, role in (("NARRATOR", "SPOKEN"), ("ADA", "NARRATOR"), ("", "SPOKEN")):
            rows = [dict(text=t, speaker=speaker, type=role) for t in ("First.", "Second.")]
            self.assertIs(mark_entries(rows, source, "paired_quotes")[-1].get("spoken"), False)
        source = "「誰か呼んで。\n\nベルが鳴った。\n\n医者が来た。」"
        for parts in (("ベルが鳴った。",), ("誰か呼んで。", "医者が来た。")):
            rows = [dict(text=t, speaker="MARA") for t in parts]
            self.assertIs(mark_entries(rows, source, "paired_quotes")[-1].get("spoken"), False)

    def test_continuation_needs_an_assigned_character(self):
        parts = ("You can go.", "I can wait.", "We can meet later.")
        source = "「" + "\n\n".join(parts) + "」"
        for speaker in ("UNKNOWN", "unknown", "UN-KNOWN", "NARRATION", "nar ration",
                        "NARRATIVE", "NARRATOR", "\u200b", "...", "TARO"):
            with self.subTest(speaker=speaker):
                rows = [dict(text=t, speaker=speaker) for t in parts]
                marked = mark_entries(rows, source, "paired_quotes")
                self.assertEqual([source.index(parts[-1]), len(source) - 1], marked[-1]["source_span"])
                self.assertIs(marked[-1].get("spoken"), None if speaker == "TARO" else False)
                after, _ = apply_source_narration(marked)
                self.assertEqual("TARO" if speaker == "TARO" else "NARRATOR", after[-1]["speaker"])

    def test_check_every_clause_before_extending_a_speech(self):
        for middle, keep in (
                ("The ramp rattled. ha dicho Julia.", False),
                ("The ramp rattled; the bell rang! she murmured quietly.", False),
                ("The ramp rattled, ha respondido Rosa. We waited.", False),
                ("Rosa ha dicho con firmeza.", False),
                ("Bruna ha dicho con firmeza.", False),
                ("Bruna ha dicho la verdad.", False),
                ("I will hold it steady.", True),
                ("I will hold it steady。 Ada muttered softly.", False),
                ("We could leave. と光が叫んだ。", False),
                ("I ragazzi esclamarono.", False),
                ("Luca borbottò a Pia.", False),
                ("Keep it level.", False),
                ("Bring the key.", False),
                ("Rain beat against the roof.", False),
                ("He called for help twice.", False),
                ("répondit-elle.", False),
                ("murmura-t-elle.", False),
                ("demanda-t-il.", False),
                ("The oar creaked！ répondit-elle.", False),
                ("B. Maren said.", False),
                ("The ramp rattled. she called Sally.", False),
                ("The ramp rattled. I called for help twice.", False),
                ("艾达低声说道。", False),
                ("と梓が応じた。", False),
                ("The oar creaked。 ha dicho Celia.", False),
                ("The oar creaked！she murmured softly.", False),
                ("The oar creaked？ ha respondido Rosa.", False),
                ("Rosa ha dicho con firmeza. The bell rang.", False),
                ("The bell rang. と梓が応じた。 We waited.", False),
                ("The bell rang. 艾达低声说道。 We waited.", False),
                ("The oar creaked。 she called Sally.", False),
                # The default reader overlooks non-word objects, so the
                # map cannot vouch for these continuations.
                ("The oar creaked。 she called 911.", False),
                ("The oar creaked。 she called #.", False),
                ("とても静かな場所を選ぼう。", False),
                ("とても風が強かった。", False)):
            with self.subTest(middle=middle):
                self._assert_continuation_map(("Watch the ramp.", middle, "It is moving."), False)
                parts = ("You can watch.", middle, "We must leave.")
                source = "「" + "\n\n".join(parts) + "」" + '\n\n"One." "Two." "Three." "Four." "Five."'
                rows = [dict(text=t, speaker="ELI") for t in parts]
                after, changes = apply_source_narration(mark_entries(rows, source, "paired_quotes"))
                self.assertEqual(["ELI"] + (["ELI"] if keep else ["NARRATOR"]) * 2,
                                 [row["speaker"] for row in after])
                self.assertEqual(parts, tuple(source[slice(*row["source_span"])] for row in after))
                auto = apply_dialogue_map(rows, source)
                self.assertEqual((after, changes), (auto["entries"], auto["narration_changes"]))

    def test_continuation_requires_lexical_speech_for_the_entire_range(self):
        parts = ("You must wait here.", "We will need the key.", "I can meet you upstairs.")
        source = "「" + "\n\n".join(parts) + "」"
        rows = [dict(text=t, speaker="ELI", type="SPOKEN") for t in parts]
        regions = analyze_outer_quote_regions(source)["regions"]
        self.assertEqual(list(parts), [r["text"] for r in regions])
        for reading, expected in (
                (regions, "ELI"),
                ([regions[0], dict(regions[1], type="NARRATOR"), regions[2]], "NARRATOR"),
                ([regions[0], regions[2]], "NARRATOR"),
                ([regions[0], dict(regions[1], text="Bring the map."), regions[2]], "NARRATOR"),
                (regions[:-1], "NARRATOR")):
            with self.subTest(reading=reading), patch_family(
                    PASS_QUALITY_FAMILY, "analyze_outer_quote_regions", return_value={"regions": reading}):
                after, _ = apply_source_narration(mark_entries(rows, source, "paired_quotes"))
                self.assertEqual(["ELI", expected, expected], [r["speaker"] for r in after])

    def _assert_continuation_map(self, parts, keep, prefix="", marks="「」", tail="", speaker="ELI"):
        source = (prefix + marks[0] + "\n\n".join(parts) + marks[1] + tail
                  + '\n\n"One." "Two." "Three." "Four." "Five."')
        rows = [dict(text=t, type="SPOKEN", speaker=speaker) for t in parts]
        marked, after, changes = [], [], []
        for index, row in enumerate(rows):
            start = source.index(row["text"])
            located = dict(row, source_span=[start, start + len(row["text"])])
            # An unclosed “ or 「 still opens speech. A straight mark or a « may be a closer.
            if keep or (not index and marks not in ('""', "«»")):
                marked.append(dict(located, dialogue_ambiguity="other_convention"))
                after.append(marked[-1])
            else:
                marked.append(dict(located, spoken=False))
                after.append(dict(marked[-1], speaker="NARRATOR"))
                changes.append(dict(type="source_narration", before=speaker, after="NARRATOR"))
        forced = mark_entries(rows, source, "paired_quotes")
        self.assertEqual(marked, forced)
        self.assertEqual((after, changes), apply_source_narration(forced))
        self.assertEqual(dict(entries=after, convention="paired_quotes", located=len(rows), spoken=0,
                              ambiguous=len(rows) - len(changes), speaker_changes=[], narration_changes=changes),
                         apply_dialogue_map(rows, source))

    def test_shared_reader_gaps_inside_a_continuous_speech(self):
        first, last = "Keep the ferry within sight.", "Meet me at the south landing."
        for tag in ("と葵は答えた。", "と葵が答えた。", "と葵も答えた。", "她轻声说。", "艾达问道。", "미나가 답했다.",
                    "と悠斗は答えた。", "许舟低声答道。", "The tiller shook。 Ada muttered softly.",
                    "perguntou a vizinha.", "rispose la vicina.", "The porter said a word."):
            with self.subTest(tag=tag):
                source = f"「{first}\n\n{tag}\n\n{last}」"
                regions = analyze_outer_quote_regions(source)["regions"]
                self.assertEqual(["SPOKEN"] * 3, [r["type"] for r in regions])
                self._assert_continuation_map((first, tag, last), False)
                intact = f"「{first}」\n\n{tag}\n\n「{last}」"
                rows = [dict(r, speaker="ELI") for r in regions]
                after, _ = apply_source_narration(mark_entries(rows, intact, "paired_quotes"))
                self.assertEqual("NARRATOR", after[1]["speaker"])
        self._assert_continuation_map((first, "We can wait.", last), False)
        self._assert_continuation_map(("You can wait.", "We can wait.", "I will stay."), True)
        for report in ("と梢はつぶやいた。", "梁辰小声说道。", "민서가 조용히 답했다.",
                       "Nils added flatly.", "murmurou o porteiro."):
            for parts in ((report, "Carry the rope down."), ("Carry the rope down.", report)):
                with self.subTest(parts=parts):
                    self._assert_continuation_map(parts, False)
        self._assert_continuation_map((first, last), False)

    def test_merging_a_report_into_an_outer_row_cannot_hide_it(self):
        first, tag, last = "Hold tight.", "と悠斗は答えた。", "Meet me there."
        for parts in ((first, tag + "\n\n" + last), (first + "\n\n" + tag, last)):
            with self.subTest(parts=parts):
                rows = [dict(text=t, speaker="ELI") for t in parts]
                source = "「" + "\n\n".join(parts) + "」"
                mapped, _ = apply_source_narration(mark_entries(rows, source, "paired_quotes"))
                self.assertEqual("NARRATOR", mapped[-1]["speaker"])
        self._assert_continuation_map((first, last), False)
        self._assert_continuation_map((first, "I can wait.", last), False)
        self._assert_continuation_map(("We can help.", "I can wait.", "You must stay."), True)

    def test_manner_phrase_still_hides_a_spanish_direct_object(self):
        first = "Escucha lo que pasó."
        self._assert_continuation_map((first, "Bruna ha dicho con firmeza la verdad."), False)
        self._assert_continuation_map((first, "Bruna ha dicho con firmeza."), False)
        self._assert_continuation_map((first, "Bruna ha dicho la verdad."), False)
        self._assert_continuation_map((first, "We can wait.", "Bruna ha dicho con firmeza la verdad."), False)
        self._assert_continuation_map((first, "We can wait.", "Bruna ha dicho la verdad."), False)
        self._assert_continuation_map(("I can help.", "We can wait.", "You must tell the truth."), True)

    def test_earlier_printed_label_still_blocks_a_later_continuation(self):
        parts = ("Keep the ferry within sight.", "Meet me at the south landing.")
        self._assert_continuation_map(parts, False, 'IVO: "A pebble."\n\n')
        self._assert_continuation_map(parts, False, "A pebble fell.\n\n")
        parts = ("I can help.", "We can wait.", "You must stay.")
        self._assert_continuation_map(parts, True, 'IVO: "A pebble."\n\n')
        self._assert_continuation_map(parts, True, "A pebble fell.\n\n")

    def test_same_voice_damage_and_a_row_crossing_the_close(self):
        first, last = "Did you close the hatch?", "I closed it before dawn."
        for action in ("The porter raised a lantern.", "The guard lifted a basket.",
                       "The child lowered the bucket."):
            with self.subTest(action=action):
                parts = (first, action, last)
                self._assert_continuation_map(parts, False)
                source = f"「{first}」\n\n{action}\n\n「{last}」" + '\n\n"One." "Two." "Three." "Four." "Five."'
                rows = [dict(text=t, speaker="ELI") for t in parts]
                marked = [dict(row, spoken=i != 1,
                               source_span=[source.index(t), source.index(t) + len(t)])
                          for i, (row, t) in enumerate(zip(rows, parts, strict=True))]
                after = [marked[0], dict(marked[1], speaker="NARRATOR"), marked[2]]
                changes = [dict(type="source_narration", before="ELI", after="NARRATOR")]
                self.assertEqual(marked, mark_entries(rows, source, "paired_quotes"))
                self.assertEqual((after, changes), apply_source_narration(marked))
                self.assertEqual(dict(entries=after, convention="paired_quotes", located=3, spoken=2,
                                      ambiguous=0, speaker_changes=[], narration_changes=changes),
                                 apply_dialogue_map(rows, source))
        self._assert_continuation_map((first, "We can wait inside.", last), False)
        self._assert_continuation_map(("You can stay.", "We can wait inside.", "I will help."), True)
        self._assert_continuation_map((first, "The guard bawled his reply.", last), False)
        self._assert_continuation_map((first, "The guard roared his reply.", last), False)
        self._assert_continuation_map((first, "The porter said a word.", last), False)
        self._assert_continuation_map(("Stay here.", "The porter raised a lantern.", last), False)
        source = "「Wait beside the door.\n\nBring the cart.」\n\nRain began to fall."
        rows = [dict(text=t, speaker="ELI") for t in
                ("Wait beside the door.", "Bring the cart.\n\nRain began to fall.")]
        after, _ = apply_source_narration(mark_entries(rows, source, "paired_quotes"))
        self.assertEqual([source.index("Bring"), len(source)], after[-1]["source_span"])
        self.assertEqual("NARRATOR", after[-1]["speaker"])

        # Both sides are lexically spoken, but the last row crosses a
        # delimiter. The preceding middle row must still keep its old map.
        source = "「Wait.\n\nStay there.\n\nBring the cart.」\n\n「Keep going.」"
        rows = [dict(text=t, speaker="ELI") for t in
                ("Wait.", "Stay there.", "Bring the cart.\n\nKeep going.")]
        after, _ = apply_source_narration(mark_entries(rows, source, "paired_quotes"))
        self.assertEqual("NARRATOR", after[1]["speaker"])

    def test_an_earlier_measurement_and_ordinary_words_allow_continuation(self):
        for prefix, marks, last in (('The plank was 7" wide.\n\n', '""', "Stay by the pier."),
                                    ('The plank measured 7".\n\n', '""', "Stay by the pier."),
                                    ("", '""', "I called for help twice."),
                                    ("", "「」", "とても静かな場所を選ぼう。"),
                                    ("", "「」", "とにかく裏口へ行こう。")):
            first = "庭の向こうに門がある。" if marks == "「」" else "The pier was quiet."
            parts = (first, "I can wait.", last)
            source = prefix + marks[0] + "\n\n".join(parts) + marks[1]
            rows = [dict(text=t, speaker="ADA") for t in parts]
            mapped, changes = apply_source_narration(mark_entries(rows, source, "paired_quotes"))
            self.assertEqual("NARRATOR", mapped[-1]["speaker"])
            self.assertEqual([source.index(last), len(source) - 1], mapped[-1]["source_span"])
            self.assertTrue(changes)
            parts = ("You can go.", "I can wait.", "We can meet later.")
            speech = prefix + marks[0] + "\n\n".join(parts) + marks[1]
            rows = [dict(text=t, speaker="ADA") for t in parts]
            after, edits = apply_source_narration(mark_entries(rows, speech, "paired_quotes"))
            self.assertEqual([], edits)
            self.assertEqual(["ADA"] * 3, [r["speaker"] for r in after])

    def test_plain_speech_and_damaged_or_tagged_controls(self):
        # Two-row, tagged and punctuated continuations keep main's narrator resets.
        for source, part, expected in (
                ('"Open the hatch.\n\nKeep it level"', "Keep it level", "NARRATOR"),
                ('"Open the hatch.\n\nKeep it level"…', "Keep it level", "NARRATOR"),
                ('“Stop near the ladder.\n\nJun set a 6” wide board over the gap.',
                 "Jun set a 6” wide board over the gap.", "NARRATOR"),
                ('"For this to work,\n\nyou must wait for the light\n\nand then turn the dial," Inés said.',
                 "you must wait for the light", "NARRATOR"),
                ('“Hast du es eingepackt?\n\nEine Tür fiel zu.\n\nNatürlich.” antwortete Rosa.',
                 "Eine Tür fiel zu.", "NARRATOR"),
                ('「持ってきた？\n\n扉が閉まった。\n\nもちろん。」と美奈が答えた。', "扉が閉まった。", "NARRATOR")):
            with self.subTest(source=source):
                rows = [dict(text=part, speaker="INE\u0301S" if "Inés" in source else "ADA")]
                if source.startswith('"Open the hatch.'):
                    rows.insert(0, dict(text="Open the hatch.", speaker="ADA"))
                mapped, _ = apply_source_narration(mark_entries(rows, source, "paired_quotes"))
                self.assertEqual(expected, mapped[-1]["speaker"])
                self.assertEqual(part, source[slice(*mapped[-1]["source_span"])])
        source = '"Stay.\n\nRue lifted the chain. ‘Leave!’ Eli caught her cuff.\n\nWait here."'
        rows = [dict(text=t, speaker="ELI") for t in ("Rue lifted the chain.", "Leave!", "Eli caught her cuff.")]
        mapped, _ = apply_source_narration(mark_entries(rows, source, "paired_quotes"))
        self.assertEqual(["NARRATOR", "ELI", "NARRATOR"], [r["speaker"] for r in mapped])

        # Known limits on main. Use complete rows so a coverage refusal
        # cannot hide a change to the punctuation or tag checks.
        for source, parts, speakers in (
                ('"Go.\n\nStay."', ("Go.", "Stay."), ("NARRATOR", "NARRATOR")),
                ('"Go.\n\nWe can wait.\n\nStay."', ("Go.", "We can wait.", "Stay."), ("NARRATOR",) * 3),
                ('"I can go.\n\nWe can wait.\n\nYou can stay."', ("I can go.", "We can wait.", "You can stay."),
                 ("ELI",) * 3),
                ('"Go.\n\nWe can wait.\n\nStay.".', ("Go.", "We can wait.", "Stay."), ("NARRATOR",) * 3),
                ('"Go.\n\nStay.".', ("Go.", "Stay."), ("NARRATOR", "NARRATOR")),
                ('"Open the hatch.\n\nKeep it level"…', ("Open the hatch.", "Keep it level"),
                 ("NARRATOR", "NARRATOR")),
                ('"Go (now).\n\nStay."', ("Go (now).", "Stay."), ("NARRATOR", "NARRATOR")),
                ('"Go.\n\nDon’t move."', ("Go.", "Don’t move."), ("NARRATOR", "NARRATOR")),
                ('「Read 『Exit』.\n\nStay.」', ("Read 『Exit』.", "Stay."), ("ELI", "NARRATOR")),
                ('Eli called:"Go.\n\nStay."', ("Go.", "Stay."), ("NARRATOR", "NARRATOR")),
                ('"Go.”\n\nRain fell.\n\n"Stay."', ("Go.", "Rain fell.", "Stay."),
                 ("NARRATOR", "NARRATOR", "ELI")),
                ('「Stay.\n\nA sign read “Closed”.\n\nGo back.」', ("Stay.", "A sign read “Closed”.", "Go back."),
                 ("ELI", "ELI", "NARRATOR"))):
            with self.subTest(source=source):
                rows = [dict(text=t, speaker="ELI") for t in parts]
                after, _ = apply_source_narration(mark_entries(rows, source, "paired_quotes"))
                self.assertEqual(speakers, tuple(row["speaker"] for row in after))
                self.assertEqual(parts, tuple(source[slice(*row["source_span"])] for row in after))
        for first, middle, reply, tag in (
                ("Did you pack it?", "A door slammed.", "Of course,", " Rosa answered."),
                ("Hast du es?", "Eine Tür fiel zu.", "Natürlich.", " antwortete Rosa."),
                ("持ってきた？", "扉が閉まった。", "もちろん。", "と美奈が答えた。"),
                ("For this to work,", "you must wait", "and then turn,", " Inés said.")):
            with self.subTest(tag=tag):
                source = f"「{first}\n\n{middle}\n\n{reply}」{tag}"
                rows = [dict(text=t, speaker="INE\u0301S") for t in (first, middle, reply)]
                after, _ = apply_source_narration(mark_entries(rows, source, "paired_quotes"))
                self.assertEqual(["NARRATOR", "NARRATOR"], [r["speaker"] for r in after[1:]])

    def test_a_long_speech_keeps_the_voice_that_every_row_agrees_on(self):
        # #3532: the marks balance and one character says every row.
        for parts in (("The first paragraph begins a long speech.",
                       "The second paragraph continues without repeating the opening quote.",
                       "The third paragraph closes the speech."),
                      ("最初の段落で長い話が始まる。", "二番目の段落は引用符を繰り返さずに続く。",
                       "三番目の段落で話が終わる。"),
                      # Verse and lists are runs of short lines.
                      ("Bring the boats in,", "Tie them up well,", "Leave the lamp lit,", "Then come along home.")):
            for marks in ("「」", "“”", '""'):
                # The tag may name the speaker. The paragraphs may not.
                for tail in ("", " said Eli."):
                    with self.subTest(parts=parts, marks=marks, tail=tail):
                        self._assert_continuation_map(parts, True, marks=marks, tail=tail)

    def test_one_short_line_between_two_paragraphs_needs_the_words_of_speech(self):
        # Two damaged quotes around a report look the same, so the marks and
        # the voice cannot settle this shape.
        for line, keep in (
                ("The guard bawled his reply.", False),
                ("The guard roared his reply.", False),
                # A clause of 40 columns, or a line of 60, is longer than a report.
                ("The lamp beside the harbour gate is low", False),
                ("The lamp beside the harbour     gate is low", False),
                ("The lamp beside the harbour gate is lit.", True),
                ("The lamp beside the harbour gate is burning low", True),
                ("Look. The lamp beside the harbour gate is low", True),
                ("The harbour lamp is lit. The gate stands open to the marsh.", False),
                ("Lanterns burn on the pier. Boats rest by the wall till noon.", True),
                # A wide character fills two columns, however its accent is written.
                ("二番目の段落は引用符を繰り返さず続く。", False),
                (unicodedata.normalize("NFD", "二番目の段落は引用符を繰り返さず続く。"), False),
                ("灯は消えた。門は朝まで開いたままだった。", False),
                ("二番目の段落は引用符を繰り返さずに続く。", True),
                ("ＡＴＭの横の扉は朝まで開いているはず。", False),
                ("ＡＴＭの横の扉は朝まで開いているはずだ。", True)):
            for marks in ("「」", "“”", '""'):
                with self.subTest(line=line, marks=marks):
                    self._assert_continuation_map(("Keep the ferry within sight.", line, "Meet me at the south landing."),
                                                  keep, marks=marks)

    def test_a_report_or_the_speakers_own_name_ends_a_long_speech(self):
        mira = "Mira lowered the lantern over the wet stones and watched the tide."
        long_mira = mira + " The tide ran out past the wall." * 160
        aida = "艾达把灯笼放低，照着湿漉漉的石头，看着潮水慢慢退去，许久没有动。"
        ines = "Inés cerró la puerta del patio y guardó la llave bajo la piedra."
        for speaker, line, keep in (
                ("ELI", "The road to the marsh was closed before noon, he said.", False),
                ("MIRA", mira, False), ("ELI", mira, True),
                ("MIRA", long_mira, False), ("ELI", long_mira, True),
                ("艾达", aida, False), ("美玲", aida, True),
                ("INÉS", ines, False), ("ELI", ines, True)):
            for label in {speaker, unicodedata.normalize("NFD", speaker)}:
                for text in {line, unicodedata.normalize("NFD", line)}:
                    for parts in ((text, "The rain has not stopped since we left the harbour.", "Wait by the wall."),
                                  ("Keep the ferry within sight.", text, "Wait by the wall.")):
                        with self.subTest(label=label, parts=parts):
                            self._assert_continuation_map(parts, keep, speaker=label)
        # A row that reads as plain speech may name anyone.
        parts = ("You must ask Mira now.", "The rain has not stopped since we left the harbour.", "Wait by the wall.")
        self._assert_continuation_map(parts, True, speaker="MIRA")

    def test_only_a_reporting_tag_may_share_a_paragraph_with_the_outer_marks(self):
        parts = ("You can wait here.", "I will stay inside.", "We can go now.")
        for prefix, tail, keep in (
                ("", "", True), ("", " he said.", True), ("", " antwortete Rosa.", True),
                ("", ' he said.\n"Fourth."', True), ("", ' he said. "Fourth."', True),
                ("", " Then the door closed.", False), ("", " She said nothing.", False),
                ("", ".", False), ("", "…", False), ("She began: ", "", False),
                # The same paragraph runs on to the next line (#3712).
                ("", "\nhe said.", True), ("", "\nThen the door closed.", False),
                # The next speech must be whole.
                ("", " “Yes.”", True), ("", " “Yes.", False), ("", " “Yes.\n\nNo.”", False),
                # A German or French verb with no speaker is no proof of a tag.
                ("", " sagte.", False), ("", " rief", False), ("", " dit.", False)):
            for marks in ("「」", "“”", '""'):
                with self.subTest(prefix=prefix, tail=tail, marks=marks):
                    self._assert_continuation_map(parts, keep, prefix, marks, tail)
        # The tag goes to the narrator even when the model gave it the voice (#3667).
        source = '"' + "\n\n".join(parts) + '" he said.\n"Fourth."'
        rows = [dict(text=t, type="SPOKEN", speaker="ELI") for t in (*parts, "he said.", "Fourth.")]
        after, _ = apply_source_narration(mark_entries(rows, source, "paired_quotes"))
        self.assertEqual([("ELI", None)] * 3 + [("NARRATOR", False), ("ELI", True)],
                         [(row["speaker"], row.get("spoken")) for row in after])

    def test_an_apostrophe_or_a_colon_in_the_words_does_not_end_a_long_speech(self):
        # #3710
        first, last = "Listen to me now, because I will say this only once.", "Stay away from there until the winter is over."
        for middle, keep in (
                ("It's the northern channel that took your father and both of his brothers.", True),
                ("The harbour master gave one order before the winter: keep the northern channel shut.", True),
                ("Our boats don’t leave the harbour, and they haven’t left it since the bridge fell.", True),
                ("C'est l'écluse du nord qui a emporté ton père et les deux frères de l'aubergiste.", True),
                ("È l’acqua del canale vecchio che s’è portata via tuo padre e i suoi due fratelli.", True),
                ("El capitán del puerto dio una sola orden antes del invierno: cerrar el canal del norte.", True),
                # One short line may be a report between two damaged quotes.
                ("Rosa didn't look at him.", False), ("One order: shut the gate.", False),
                # These marks belong to a second speech, not to the words.
                ("'Not tonight,' the old sailor told the whole harbour before he left.", False),
                ("ROSA: The northern channel took your father and both of his brothers.", False),
                ("Then the harbour master turned back to the whole crew and shouted:", False),
                ("The northern channel took your father (and both of his brothers) last winter.", False)):
            for marks in ("“”", '""', "«»", "「」"):
                with self.subTest(middle=middle, marks=marks):
                    self._assert_continuation_map((first, middle, last), keep, marks=marks)
        # A full-width colon does the same in Chinese.
        for middle, keep in (("去年春天我一共欠了三家的钱：磨坊、铁匠铺，还有隔壁山谷里的那位大夫。", True),
                             ("去年春天我一共欠了三家的钱，磨坊、铁匠铺，还有隔壁山谷里的那位大夫：", False)):
            with self.subTest(middle=middle):
                self._assert_continuation_map(("你问我那笔钱都到哪里去了。", middle, "这就是全部的实情。"), keep, marks="“”")
        # Curly single marks hold a quotation of their own, which stays in doubt.
        parts = (first, "‘Not tonight,’ the old sailor told the whole harbour before he left.", last)
        after = apply_dialogue_map([dict(text=t, type="SPOKEN", speaker="ADA") for t in parts],
                                   '"' + "\n\n".join(parts) + '"\n\n"One." "Two." "Three." "Four." "Five."')["entries"]
        self.assertEqual("NARRATOR", after[2]["speaker"])
        # An introduced quotation may also be the last paragraph.
        self._assert_continuation_map((first, "The northern channel took your father and both of his brothers.",
                                       "Then the harbour master turned back to the whole crew and shouted:"), False)

    def test_a_chinese_sentence_is_longer_than_its_characters(self):
        # #3711: a Chinese sentence needs about a third of the characters of
        # the same sentence in English.
        first, last = "在大桥建成之前，我哥哥在渡口撑了整整三十年的船。", "可是现在镇上却打算把码头卖给外面来的旅馆老板。"
        for middle, keep in (("就算是那年发大水的晚上，他也从来没有耽误过傍晚的那一趟。", True),
                             ("那盏灯在码头的门边亮了一整个晚上。", True), ("那盏灯在码头的门边亮了整晚。", True),
                             ("那盏灯在码头的门边亮了一晚", False),
                             ("灯灭了。门还开着。船都走了。没有人在。", False), ("灯灭了。门还开着。船都走了。人也不在了。", True),
                             ("罗莎把灯放在窗台上，转过身来看着他。", False), ("他低声答道，连你都不看一眼。", False)):
            for marks in ("“”", "「」"):
                with self.subTest(middle=middle, marks=marks):
                    self._assert_continuation_map((first, middle, last), keep, marks=marks)
        # Kana or hangul anywhere in the speech means the text is not Chinese.
        self._assert_continuation_map((first, "那盏灯在码头的门边亮了一整个晚上。", "船はもう出た。"), False)
        self._assert_continuation_map((first, "那盏灯在码头的门边亮了一整个晚上。", "배가 떠났다."), False)

    def test_a_long_speech_may_hold_a_quotation_and_come_before_another_speech(self):
        # #3692: each speech keeps its voice, and the tag goes to the narrator.
        first, last = "Listen to me now, because I will say this only once.", "Stay away from there until the winter is over."
        plain = "The northern channel took your father and both of his brothers."
        for marks, inner in (('""', '""'), ("“”", '""'), ("«»", "“”"), ("「」", "『』")):
            named = f"The sailors call the channel {inner[0]}the throat{inner[1]} because it swallowed both of his brothers."
            edge = f"{inner[0]}The throat{inner[1]} is the name of the channel that swallowed both of his brothers."
            yes = f"{marks[0]}Yes.{marks[1]}"
            # A short middle line with a quotation stays in doubt, even in plain words.
            parts = ("You can wait here.", f"You can say {inner[0]}yes{inner[1]} now.", "We can go now.")
            after = apply_dialogue_map([dict(text=t, type="SPOKEN", speaker="ADA") for t in parts],
                                       marks[0] + "\n\n".join(parts) + marks[1] + '\n\n"One." "Two." "Three." "Four." "Five."')["entries"]
            self.assertEqual("NARRATOR", after[2]["speaker"])
            # The whole speech may not begin with a quotation either.
            parts = (edge, plain, last)
            after = apply_dialogue_map([dict(text=t, type="SPOKEN", speaker="ADA") for t in parts],
                                       marks[0] + "\n\n".join(parts) + marks[1] + '\n\n"One." "Two." "Three." "Four." "Five."')["entries"]
            self.assertEqual(["NARRATOR"] * 2, [row["speaker"] for row in after[1:]])
            for middle, tail, keep in (
                    (plain, f" {yes}", True), (plain, f" he said. {yes}", True), (plain, f" Then he left. {yes}", False),
                    (named, "", True), (named, " he said.", True), (named, f" he said.\n{yes}", True), (named, f" {yes}", True),
                    # A row that begins or ends with a quotation may be another speech.
                    (edge, " he said.", False), (f"His brothers gave the northern channel the name of {inner[0]}the throat.{inner[1]}", "", False),
                    (f"They call it {inner[0]}the throat{inner[1]} here.", "", False)):
                tag = next((t for t in ("he said.", "Then he left.") if t in tail), None)
                rows = [(first, keep), (middle, keep), (last, keep), *([(tag, False)] if tag else []), *([("Yes.", True)] if yes in tail else [])]
                source = marks[0] + "\n\n".join((first, middle, last)) + marks[1] + tail + '\n\n"One." "Two." "Three." "Four." "Five."'
                with self.subTest(marks=marks, middle=middle, tail=tail):
                    after = apply_dialogue_map([dict(text=t, type="SPOKEN", speaker="ADA") for t, _ in rows], source)["entries"]
                    voices = [row["speaker"] for row in after]
                    if keep:
                        self.assertEqual(["ADA" if spoken else "NARRATOR" for _, spoken in rows], voices)
                    else:
                        self.assertEqual("NARRATOR", voices[2])

    # Speech and narration share the nouns here. Only the small words differ.
    NOUNS = ("lamp", "rope", "ledger", "kettle", "ladder", "map", "anchor", "barrel", "letter", "net")
    PLACES = ("quay", "mill", "tower", "harbour", "lock", "bridge", "cellar", "chapel", "market", "ferry")

    def _get_book(self, count):
        return "".join(f"“You know I need my {noun} at your {place}, so why won't you tell me?”\n\n"
                       f"Rosa hadn't answered. She carried the {noun} past the {place} and set it down there.\n\n"
                       for noun in self.NOUNS for place in self.PLACES[:count])

    def test_the_words_of_the_book_settle_a_long_speech(self):
        first, last = "Open the gate now.", "Bring me the key."
        speech = "You won't tell me why I need my kettle at your chapel, so you know my answer: I won't go."
        narration = "She hadn't carried the kettle past the chapel. She set it down there and carried the anchor past the mill."
        # Main keeps this voice, so the words are not asked.
        clean = "She carried the kettle past the chapel. She set it down there and carried the anchor past the mill."
        for count, middle, keep in ((10, speech, True), (10, narration, False), (10, clean, True), (3, narration, True)):
            for marks in ("“”", '""'):
                with self.subTest(count=count, middle=middle, marks=marks):
                    source = self._get_book(count) + marks[0] + "\n\n".join((first, middle, last)) + marks[1]
                    rows = [dict(text=t, type="SPOKEN", speaker="ADA") for t in (first, middle, last)]
                    after = apply_dialogue_map(rows, source)["entries"]
                    self.assertEqual(["ADA" if keep else "NARRATOR"] * 2, [row["speaker"] for row in after[1:]])
        # Main also refused a pair with another speech after it, so that shape asks too.
        for middle, tail, keep in ((clean, "", True), (clean, " she said.", True), (clean, " “Yes.”", False),
                                   ("I need my kettle at your chapel. You know my answer, so tell me why.", " “Yes.”", True)):
            with self.subTest(middle=middle, tail=tail):
                source = self._get_book(10) + "“" + "\n\n".join((first, middle, last)) + "”" + tail
                rows = [dict(text=t, type="SPOKEN", speaker="ADA") for t in (first, middle, last)]
                after = apply_dialogue_map(rows, source)["entries"]
                self.assertEqual(["ADA" if keep else "NARRATOR"] * 2, [row["speaker"] for row in after[1:]])
        # Words that only this speech, or another kind of quotation, holds are not narration.
        swans = "You know I won't go: seven swans swam south, seven swans swam south, seven swans swam south."
        for lead in ("", "‘Seven swans swam south, and seven swans swam south again.’\n\n" * 3):
            with self.subTest(lead=lead):
                source = lead + self._get_book(10) + "“" + "\n\n".join((first, swans, last)) + "”"
                rows = [dict(text=t, type="SPOKEN", speaker="ADA") for t in (first, swans, last)]
                self.assertEqual({"ADA"}, {row["speaker"] for row in apply_dialogue_map(rows, source)["entries"]})
        # Main also refused a Chinese line of this length.
        chinese = "".join(f"“你知道我要把{noun}放在{place}，为什么不告诉我呢？”\n\n罗莎没有回答。她拿着{noun}走过{place}，把它放在了那里。\n\n"
                          for noun in ("油灯", "绳子", "账本", "水壶", "梯子", "地图", "船锚", "木桶")
                          for place in ("码头", "磨坊", "塔楼", "港口", "船闸", "石桥", "地窖", "教堂", "集市", "渡口"))
        for middle, keep in (("你知道我为什么要把水壶放在教堂里，不告诉我呢。", True), ("她没有回答，拿着水壶走过了教堂和那座石桥。", False)):
            with self.subTest(middle=middle):
                parts = ("你把门打开。", middle, "你把钥匙拿来给我。")
                after = apply_dialogue_map([dict(text=t, type="SPOKEN", speaker="ADA") for t in parts],
                                           chinese + "“" + "\n\n".join(parts) + "”")["entries"]
                self.assertEqual(["ADA" if keep else "NARRATOR"] * 2, [row["speaker"] for row in after[1:]])
        # The first and last paragraphs hold the marks, so they prove nothing about the middle.
        for parts, keep in (((speech, narration, speech), False), ((first, speech, narration, narration, last), False)):
            with self.subTest(parts=parts):
                source = self._get_book(10) + "“" + "\n\n".join(parts) + "”"
                after = apply_dialogue_map([dict(text=t, type="SPOKEN", speaker="ADA") for t in parts], source)["entries"]
                self.assertEqual({"ADA" if keep else "NARRATOR"}, {row["speaker"] for row in after[1:]})
        # The middle paragraphs are judged together.
        source = self._get_book(10) + "“" + "\n\n".join((first, speech, narration, speech, last)) + "”"
        rows = [dict(text=t, type="SPOKEN", speaker="ADA") for t in (first, speech, narration, speech, last)]
        self.assertEqual({"ADA"}, {row["speaker"] for row in apply_dialogue_map(rows, source)["entries"]})

    def test_each_long_speech_is_judged_alone(self):
        first, last = "Open the gate now.", "Bring me the key."
        speech = "You won't tell me why I need my kettle at your chapel, so you know my answer: I won't go."
        narration = "She hadn't carried the kettle past the chapel. She set it down there and carried the anchor past the mill."
        # Short plain lines keep their voice as before. The words are not asked.
        short = ("You can wait.", "We must go past the mill there.", "I will stay.")
        speeches = ((first, narration, last), short, (first, speech, last))
        source = self._get_book(10) + "\n\n".join("“" + "\n\n".join(parts) + "”" for parts in speeches)
        rows = [dict(text=t, type="SPOKEN", speaker="ADA") for parts in speeches for t in parts]
        after = [row["speaker"] for row in apply_dialogue_map(rows, source)["entries"]]
        self.assertEqual(["ADA", "NARRATOR", "NARRATOR"] + ["ADA"] * 6, after)

    def test_the_words_of_a_book_are_counted_by_side(self):
        text = "“Don’t go,” she said. “GO now.” E\u0301t\xe9 12 他说好。去 "
        spoken = [(text.index("Don"), text.index("”")), (text.index("GO"), text.index(".”"))]
        said, told = dialogue_spans._count_voice_words(text, spoken, [])
        self.assertEqual({"don": 1, "t": 1, "go": 2, "now": 1}, dict(said))
        self.assertEqual({"she": 1, "said": 1, "\xe9t\xe9": 1, "他说": 1, "说好": 1, "去": 1}, dict(told))
        # A doubtful range counts on neither side.
        unknown = [(text.index("she"), text.index("“GO"))]
        self.assertEqual({"\xe9t\xe9": 1, "他说": 1, "说好": 1, "去": 1}, dict(dialogue_spans._count_voice_words(text, spoken, unknown)[1]))

    def test_too_few_words_settle_nothing(self):
        from collections import Counter
        reads = dialogue_spans._reads_as_narration
        for said, told, expected in ((1000, 1000, True), (999, 1000, False), (1000, 999, False)):
            with self.subTest(said=said, told=told):
                self.assertIs(expected, reads(["He went."], Counter(you=said), Counter(he=told)))
        many = Counter(you=5000), Counter(he=5000)
        self.assertFalse(reads(["You went."], *many))
        # Words the book never uses, or uses the same on both sides, settle nothing.
        self.assertFalse(reads(["Lanterns burn."], *many))
        self.assertFalse(reads(["Lanterns burn."], Counter(you=9000), Counter(he=2000)))
        self.assertFalse(reads([], *many))
        self.assertFalse(reads(["The end."], Counter(the=5000), Counter(the=5000)))
        # The larger side does not win by its size.
        self.assertFalse(reads(["The end."], Counter(the=100, you=900), Counter(the=500, he=9500)))

    def test_a_long_speech_needs_its_own_opener_and_all_of_its_words(self):
        parts = ("Two of them came to the gate.", "The road to the marsh was closed before noon that day.", "Nobody has come back since then.")
        for source, texts, keep in (
                ("“" + "\n\n".join(parts) + "”", parts, True),
                # The first mark opened a speech that these paragraphs go on with.
                ("“One of them stayed at home.\n\n“" + "\n\n".join(parts) + "”", parts, False),
                # The last row holds only part of its paragraph.
                ("“" + "\n\n".join(parts) + " Then the bell rang.”", parts, False)):
            with self.subTest(source=source):
                marked = mark_entries([dict(text=t, type="SPOKEN", speaker="ELI") for t in texts], source, "paired_quotes")
                self.assertEqual([None if keep else False] * 2, [row.get("spoken") for row in marked[1:]])

    def test_a_row_of_the_narrator_type_ends_a_long_speech(self):
        # Its speaker still names the character (#3712).
        parts = ("You can wait here.", "I will stay inside.", "We can go now.")
        for kinds, keep in ((("SPOKEN", "SPOKEN", "SPOKEN"), True), (("SPOKEN", "NARRATOR", "SPOKEN"), False)):
            with self.subTest(kinds=kinds):
                rows = [dict(text=t, type=k, speaker="ELI") for t, k in zip(parts, kinds, strict=True)]
                marked = mark_entries(rows, "“" + "\n\n".join(parts) + "”", "paired_quotes")
                self.assertEqual([None if keep else False] * 2, [row.get("spoken") for row in marked[1:]])

    def test_the_generated_script_keeps_a_continued_speech(self):
        import contextlib
        import io
        from generate_script import LLMGenParams
        from tests.test_three_pass_generate import _answering_client
        from three_pass_generate import run_three_pass
        speech = ("The first paragraph begins a long speech.",
                  "The second paragraph continues without repeating the opening quote.",
                  "The third paragraph closes the speech.")
        padding = "".join(f'\n\n"Line {n}."' for n in ("one", "two", "three", "four", "five"))
        for parts, tail, expected in (
                (speech, "", [("MR. HALL", None)] * 3),
                (("You can wait here.", "I will stay inside.", "We can go now."), ' he said.\n"Fourth."',
                 [("MR. HALL", None)] * 3 + [("NARRATOR", False), ("MR. HALL", True)]),
                (("Listen to me now.", "It's the northern channel that took your father and both of his brothers.", "Stay away."),
                 ' "Fourth."', [("MR. HALL", None)] * 3 + [("MR. HALL", True)]),
                (("Open the gate.", "The guard bawled his reply.", "Bring the key."), "", [("NARRATOR", False)] * 3)):
            with self.subTest(parts=parts), contextlib.redirect_stdout(io.StringIO()):
                source = 'Mr. Hall turned to the guard.\n\n"' + "\n\n".join(parts) + '"' + tail + padding
                script = run_three_pass(_answering_client(), "fixture", source, LLMGenParams(segmentation="auto"), 4000)
                self.assertEqual(expected, [(row["speaker"], row.get("spoken")) for row in script[1:-5]])

    def test_a_stripped_line_is_still_located_and_marked_spoken(self):
        """The entry text has lost its quotes - that is the whole problem."""
        entries = [{"speaker": "MIRTA", "text": "Did the parcel reach you, Vunaro?"},
                   {"speaker": "NARRATOR",
                    "text": "He said nothing for a moment, thinking it over carefully."}]
        marked = mark_entries(entries, self.SOURCE, "paired_quotes")
        self.assertTrue(marked[0]["spoken"])
        self.assertFalse(marked[1]["spoken"])

    def test_the_source_span_points_at_the_real_words(self):
        entries = [{"speaker": "MIRTA", "text": "Did the parcel reach you, Vunaro?"}]
        start, end = mark_entries(entries, self.SOURCE, "paired_quotes")[0]["source_span"]
        self.assertIn("Did the parcel reach you", self.SOURCE[start:end])

    def test_source_span_maps_collapsed_whitespace_back_to_raw_text(self):
        source = 'He said, “Hello\t  wide\nworld.” Then left.'
        marked = mark_entries(
            [{"speaker": "A", "text": "Hello wide world."}], source,
            "paired_quotes")
        start, end = marked[0]["source_span"]
        self.assertEqual("Hello\t  wide\nworld.", source[start:end])
        self.assertTrue(marked[0]["spoken"])

    def test_an_entry_that_cannot_be_located_is_left_unmarked(self):
        # Absent `spoken` means "not established", which is a different claim
        # from `spoken: false` and must not be collapsed into it.
        marked = mark_entries([{"speaker": "X", "text": "Nothing like this is in the source."}],
                              self.SOURCE, "paired_quotes")
        self.assertNotIn("spoken", marked[0])

    def test_the_input_entries_are_not_mutated(self):
        entries = [{"speaker": "MIRTA", "text": "Did the parcel reach you, Vunaro?"}]
        mark_entries(entries, self.SOURCE, "paired_quotes")
        self.assertEqual({"speaker", "text"}, set(entries[0]))


class MixedQuoteStyleTest(_ScannerTestCase):
    """Straight quotes can only be paired by position, so they need a guard.

    seriesa18 mixes “ ” with " ". One unmatched straight mark shifts every
    pair after it, and the resulting "span" covered the narration between two
    unrelated quotes - marking `The kettle began to hiss.` as spoken and inflating the
    book's misattribution rate.
    """

    SOURCE = ('...glad you found the workshop.”\n\n'
              'The kettle began to hiss.\n\n'
              'Which shelf holds the maps?\n\n'
              '"Fourth Harbour Clerk Caldorus," he said.\n')

    def test_narration_between_two_quotes_is_not_marked_spoken(self):
        spans = spoken_spans(self.SOURCE, "paired_quotes")
        covered = " ".join(self.SOURCE[a:b] for a, b in spans)
        self.assertNotIn("The kettle began", covered)
        self.assertNotIn("Which shelf", covered)

    def test_a_real_quoted_line_on_one_paragraph_still_counts(self):
        text = 'He turned. "Fourth Harbour Clerk Caldorus." Silence followed.'
        spans = spoken_spans(text, "paired_quotes")
        self.assertEqual(["Fourth Harbour Clerk Caldorus."],
                         [text[a:b] for a, b in spans])


class PrintedSpeakerLabelTest(_ScannerTestCase):

    def test_roster_confirmed_unicode_labels_keep_inventory_and_repeat_guards(self):
        from dialogue_spans import apply_dialogue_map
        for name in ('ELODIE', 'ÉLODIE', 'АННА', 'ÉLODIE АННА'):
            with self.subTest(name=name):
                lines = [f'Synthetic line {i}.' for i in range(6)]
                source = '\n'.join(f'{name} “{line}”' for line in lines)
                entries = [{'text': line, 'speaker': 'NARRATOR'} for line in lines]
                mapped = apply_dialogue_map(entries, source, speaker_names=[name])
                self.assertEqual([name] * 6, [row['speaker'] for row in mapped['entries']])
                self.assertEqual(6, len(speaker_labels(source, speaker_names=[name])))
                self.assertEqual([], speaker_labels(source, speaker_names=['OTHER']))
                self.assertEqual([], speaker_labels('\n'.join(source.splitlines()[:2]), speaker_names=[name]))
                self.assertEqual(['NARRATOR'] * 6, [row['speaker'] for row in entries])


    def test_repeated_adverbs_cannot_create_authoritative_speakers(self):
        import copy
        from dialogue_spans import apply_dialogue_map
        for word in ('Perhaps','Meanwhile','Nevertheless','Apparently','Possibly'):
            with self.subTest(word=word):
                lines=[f'Actual spoken line {i}.' for i in range(6)]
                source='\n\n'.join(f'{word} “{line}”' for line in lines)
                entries=[{'speaker':'ALICE','text':line} for line in lines];before=copy.deepcopy(entries)
                result=apply_dialogue_map(entries,source)
                self.assertEqual(['ALICE']*6,[row['speaker'] for row in result['entries']])
                self.assertEqual([],result['speaker_changes']);self.assertEqual(6,result['spoken'])
                self.assertTrue(all('source_speaker' not in row for row in result['entries']))
                self.assertEqual([],speaker_labels(source,speaker_names=['ALICE']))
                self.assertEqual(before,entries)

    def test_corroborated_labels_still_correct_other_entries_and_ignore_unknown_adverbs(self):
        from dialogue_spans import apply_dialogue_map
        lines=[(prefix,f'{prefix} line {i}.') for i in range(4)
               for prefix in ('Alice','Perhaps','Meanwhile')]
        source='\n\n'.join(f'{prefix} “{line}”' for prefix,line in lines)
        entries=[{'speaker':'ALICE' if i==0 else 'NARRATOR','text':line}
                 for i,(_prefix,line) in enumerate(lines)]
        result=apply_dialogue_map(entries,source)
        self.assertEqual(3,len(result['speaker_changes']))
        for (prefix,line),row in zip(lines,result['entries']):
            self.assertEqual('ALICE' if prefix=='Alice' else 'NARRATOR',row['speaker'])
            self.assertEqual(line,source[slice(*row['source_span'])]);self.assertTrue(row['spoken'])
            if prefix!='Alice':self.assertNotIn('source_speaker',row)

    def test_explicit_inventory_can_establish_real_name_that_is_also_a_sentence_word(self):
        source='\n\n'.join(f'The “A line {i}.”' for i in range(6))
        entries=[{'speaker':'NARRATOR','text':'A line 0.'}]
        marked=mark_entries(iter(entries),source,'paired_quotes',speaker_names=iter(['THE']))
        fixed,changes=apply_source_speakers(marked)
        self.assertEqual('THE',fixed[0]['speaker']);self.assertEqual(1,len(changes))

    def test_generator_entries_use_same_inventory_without_consuming_the_rows(self):
        entries=({'speaker':'ALICE','text':f'Line {i}.'} for i in range(6))
        source='\n'.join(f'Alice “Line {i}.”' for i in range(6))
        marked=mark_entries(entries,source,'paired_quotes')
        self.assertEqual(6,len(marked));self.assertTrue(all(row.get('source_speaker')=='Alice' for row in marked))

    def test_remapping_drops_old_uncorroborated_source_speaker_without_mutating_input(self):
        import copy
        source='\n'.join(f'Perhaps “Line {i}.”' for i in range(6))
        entries=[{'speaker':'ALICE','text':'Line 0.','source_speaker':'Perhaps'}];before=copy.deepcopy(entries)
        mapped=mark_entries(entries,source,'paired_quotes')
        fixed,changes=apply_source_speakers(mapped)
        self.assertNotIn('source_speaker',mapped[0]);self.assertEqual('ALICE',fixed[0]['speaker'])
        self.assertEqual([],changes);self.assertEqual(before,entries)
    """When the book prints the speaker, copying it beats inferring it.

    set7_part01 is a web-novel transcript: `Vunaro “line”`, the name
    immediately before every quote. 88.9% of its quotes carry one, and against
    the model's own answers the printed label agrees on 2,909 of 2,967 lines -
    with every disagreement being the model MISSPELLING the printed name
    ("LONG HAILED GIRL" for "Long Haired Girl"). seriesa18 prints none, and
    gets none.
    """

    TRANSCRIPT = ("\n\n".join(
        [f"Vunaro “Line {i} from Vunaro.”\n\nMirta “Line {i} from Mirta.”"
         for i in range(4)]))

    def test_printed_names_are_extracted(self):
        names = {name for _, name in speaker_labels(self.TRANSCRIPT,speaker_names=['VUNARO','MIRTA'])}
        self.assertEqual({"Vunaro", "Mirta"}, names)

    def test_a_name_must_recur_before_it_is_believed(self):
        """One capitalised word before a quote is a coincidence, not a cast."""
        text = 'Suddenly “Get down!”\n\nNobody moved at all.\n'
        self.assertEqual([], speaker_labels(text))

    def test_sentence_openers_are_not_mistaken_for_names(self):
        # "The" cleared the three-repeat bar in seriesa23 and would have
        # invented a character called The.
        text = "\n\n".join(['The “first thing” was ready.'] * 4)
        self.assertEqual([], speaker_labels(text))

    def test_a_book_without_the_convention_is_left_alone(self):
        text = "\n\n".join(['She waited. “Line {}.”'.format(i) for i in range(6)])
        self.assertFalse(uses_speaker_labels(text))

    def test_the_label_becomes_the_speaker(self):
        entries = [{"speaker": "NARRATOR", "text": "Line 0 from Vunaro."}]
        marked = mark_entries(entries, self.TRANSCRIPT, "paired_quotes",speaker_names=['VUNARO','MIRTA'])
        fixed, changes = apply_source_speakers(marked)
        self.assertEqual("VUNARO", fixed[0]["speaker"])
        self.assertEqual("printed_speaker_label", changes[0]["type"])

    def test_entries_without_a_label_are_untouched(self):
        entries = [{"speaker": "NARRATOR", "text": "Nothing here matches."}]
        fixed, changes = apply_source_speakers(
            mark_entries(entries, self.TRANSCRIPT, "paired_quotes"))
        self.assertEqual("NARRATOR", fixed[0]["speaker"])
        self.assertEqual([], changes)


class FullEntrySourceMappingTests(_ScannerTestCase):
    def test_long_shared_prefix_uses_full_text_for_speaker_and_raw_span(self):
        import copy
        prefix = "This is the same long opening of a different passage. " * 4
        narration = prefix + "narration ending."
        spoken = [prefix + f"spoken ending {number}." for number in range(6)]
        source = narration + "\n" + "\n".join('Alice “' + line + '”' for line in spoken)
        self.assertTrue(uses_speaker_labels(source,speaker_names=['ALICE']))
        entries = [{"speaker": "WRONG", "text": line} for line in spoken]
        original = copy.deepcopy(entries)
        marked = mark_entries(entries, source, "paired_quotes",speaker_names=['ALICE'])
        for line, row in zip(spoken, marked):
            self.assertTrue(row["spoken"])
            self.assertEqual("Alice", row["source_speaker"])
            self.assertEqual(line, source[slice(*row["source_span"])])
        self.assertEqual(original, entries)
        applied, changes = apply_source_speakers(marked)
        self.assertEqual(["ALICE"] * 6, [row["speaker"] for row in applied])
        self.assertEqual(6, len(changes))

    def test_shared_prefix_cannot_establish_an_unwritten_suffix(self):
        prefix = "A repeating introductory phrase with no unique identity. " * 4
        source = '“' + prefix + 'authored ending.”'
        entries = [{"text": prefix + "invented ending.", "speaker": "UNKNOWN"}]
        marked = mark_entries(entries, source, "paired_quotes")
        self.assertNotIn("spoken", marked[0])
        self.assertNotIn("source_span", marked[0])
        self.assertNotIn("source_speaker", marked[0])


class ConventionValidationTests(_ScannerTestCase):
    def test_unknown_explicit_convention_is_rejected(self):
        text = 'ANNA: Hello there.\n— Dash speech.\n“Quoted speech.”'
        for convention in ('dash', 'quote', '', 'LABEL_LINES', 7, []):
            with self.subTest(convention=convention):
                with self.assertRaises(ValueError):
                    spoken_spans(text, convention)
                with self.assertRaises(ValueError):
                    mark_entries([{'text': 'Hello there.'}], text, convention)

    def test_each_supported_convention_preserves_offsets(self):
        text = 'ANNA: Hello there.\n— Dash speech.\n“Quoted speech.”'
        for convention, expected in (('label_lines', 'Hello there.'),
                                     ('dash_lines', 'Dash speech.'),
                                     ('paired_quotes', 'Quoted speech.')):
            with self.subTest(convention=convention):
                self.assertEqual([expected], [text[a:b] for a,b in spoken_spans(text, convention)])
        self.assertEqual([], spoken_spans('Plain narration.', None))


class SourceNarrationTest(_ScannerTestCase):
    """#1534: narration the model typed as speech must not keep a character voice."""

    def test_narration_given_a_character_is_returned_to_the_narrator(self):
        source = ("He wondered how charming the boy had been at dinner. "
                  "“You are late,” said Basil. “Sit down.”") + " " + "“Line.” " * 5
        entries = [{"speaker": "LORD HENRY", "text": "He wondered how charming the boy had been at dinner."},
                   {"speaker": "BASIL", "text": "You are late,"},
                   {"speaker": "NARRATOR", "text": "said Basil."},
                   {"speaker": "BASIL", "text": "Sit down."}]
        result = apply_dialogue_map(entries, source)
        self.assertEqual(["NARRATOR", "BASIL", "NARRATOR", "BASIL"],
                         [row["speaker"] for row in result["entries"]])
        self.assertEqual([{"type": "source_narration", "before": "LORD HENRY", "after": "NARRATOR"}],
                         result["narration_changes"])
        self.assertEqual("LORD HENRY", entries[0]["speaker"])
        # Speech marked another way lies outside the main quotes without being
        # narration: it is unestablished, so neither this reset nor the review
        # guard may give it to the narrator.
        from review_script import get_review_source_narration
        pad = " " + "“Line.” " * 5
        for source, rows in (
                ("“Come here,” said Tom. ‘No, I don’t want to,’ Anna said." + pad,
                 [("TOM", "Come here,"), ("NARRATOR", "said Tom."), ("ANNA", "No, I don’t want to,"),
                  ("NARRATOR", "Anna said.")]),
                ("Tom turned.\n—Where are you going? he asked." + pad,
                 [("NARRATOR", "Tom turned."), ("TOM", "Where are you going?")]),
                (pad + "\n\n“Wait for me, Tom said\n\nThe road went on.",
                 [("TOM", "Wait for me, Tom said"), ("NARRATOR", "The road went on.")])):
            with self.subTest(source=source[:30]):
                result = apply_dialogue_map([{"speaker": s, "text": t} for s, t in rows], source)
                self.assertEqual([s for s, _t in rows], [row["speaker"] for row in result["entries"]])
                self.assertEqual([], result["narration_changes"])
                character = next(row for row in result["entries"] if row["speaker"] not in ("NARRATOR",))
                if character["text"] != "Come here,":
                    self.assertEqual("other_convention", character["dialogue_ambiguity"])
                    self.assertIsNone(get_review_source_narration(character))
        # A closed empty pair is not an unclosed opener: the narration after it
        # is still narration.
        result = apply_dialogue_map([{"speaker": "ANNA", "text": "The road was dark."}],
                                    "“Line.”\n\n" * 5 + "An empty pair “” stood on the sign. The road was dark.")
        self.assertEqual(("NARRATOR", False), (result["entries"][0]["speaker"], result["entries"][0]["spoken"]))
        # Each paired span is visited once, not once per opener: well-formed
        # quotes must not make the unclosed check quadratic.
        import dialogue_spans
        visits = []

        class Counted(list):
            def __iter__(self):
                for item in list.__iter__(self):
                    visits.append(item)
                    yield item

        original = dialogue_spans._paired_spans
        with patch_family([aisha_quote_conventions, aisha_dash_dialogue, dialogue_spans],
                          "_paired_spans", lambda text: Counted(original(text))):
            for repeats in (500, 2000):
                visits.clear()
                dialogue_spans.get_other_speech_spans("“A.”\n\n" * repeats, "paired_quotes")
                self.assertLessEqual(len(visits), repeats, repeats)
        # Unclosed marks in one paragraph also share one forward search. The
        # search is the module's single blank-line lookup, so it is counted
        # there rather than at one string method: the property is one search
        # per paragraph, not one particular `find` call.
        paragraph_searches = []
        original_blank_line = dialogue_spans._next_blank_line

        def counted_blank_line(search_text, start):
            paragraph_searches.append(start)
            return original_blank_line(search_text, start)

        for opener in ("“", "「", "『"):
            for repeats in (500, 2000):
                paragraph_searches.clear()
                text = (opener + "Wait ") * repeats
                with patch.object(dialogue_spans, "_next_blank_line", counted_blank_line):
                    spans = dialogue_spans.get_other_speech_spans(text, "paired_quotes")
                self.assertEqual(repeats, len(spans))
                self.assertTrue(all(stop == len(text) for _start, stop in spans))
                self.assertEqual(1, len(paragraph_searches))
            paragraph_searches.clear()
            text = f"{opener}Wait {opener}stay\n\n{opener}Go {opener}now"
            with patch.object(dialogue_spans, "_next_blank_line", counted_blank_line):
                spans = dialogue_spans.get_other_speech_spans(text, "paired_quotes")
            boundary = text.index("\n\n")
            self.assertEqual([boundary, boundary, len(text), len(text)], [end for _start, end in spans])
            self.assertEqual(2, len(paragraph_searches))

    def test_unestablished_and_printed_lines_are_left_alone(self):
        # No `spoken` key means the source did not answer; a printed label is
        # the source's own answer. Neither is overridden.
        rows = [{"speaker": "ALICE", "text": "unlocated"},
                {"speaker": "ALICE", "text": "x", "dialogue_ambiguity": "interior_dash_turn"},
                {"speaker": "ALICE", "text": "y", "spoken": False, "source_speaker": "Alice"},
                {"speaker": "ALICE", "text": "z", "spoken": True}]
        updated, changes = apply_source_narration(rows)
        self.assertEqual([], changes)
        self.assertEqual(rows, updated)

    def test_review_guard_reads_the_same_fact(self):
        from review_script import get_review_source_narration
        for spoken, expected in ((False, True), (True, False), (None, None), ("yes", None)):
            row = {} if spoken is None else {"spoken": spoken}
            self.assertIs(expected, get_review_source_narration(row))


class DashDialogueTagTests(_ScannerTestCase):
    """#2329: split narrator tags out of dash dialogue only on tag evidence."""

    def test_issue_rows_split_narrator_tags_out_of_spoken_spans(self):
        cases = [
            ("—Hola —dijo Ana—. Vamos.", ["Hola", "Vamos."], "dijo Ana"),
            ("— Oui, répondit-il.", ["Oui,"], "répondit-il."),
            ("— Yes, he replied.", ["Yes,"], "he replied."),
        ]
        for line, expected_spoken, tag in cases:
            with self.subTest(line=line):
                spans = spoken_spans(line, "dash_lines")
                self.assertEqual(expected_spoken, [line[a:b] for a, b in spans])
                entries = [{"speaker": "ANA", "text": expected_spoken[0]},
                           {"speaker": "ANA", "text": tag}]
                if len(expected_spoken) > 1:
                    entries.append({"speaker": "ANA", "text": expected_spoken[1]})
                source = line + "\n" + "\n".join(f"— Turn {i}." for i in range(5))
                mapped = apply_dialogue_map(entries, source)
                self.assertEqual("dash_lines", mapped["convention"])
                self.assertTrue(mapped["entries"][0]["spoken"])
                self.assertFalse(mapped["entries"][1]["spoken"])
                self.assertEqual("NARRATOR", mapped["entries"][1]["speaker"])
                if len(expected_spoken) > 1:
                    self.assertTrue(mapped["entries"][2]["spoken"])

    def test_reporting_verbs_cover_english_spanish_french_past_and_present(self):
        cases = [
            ("— Yes, he said.", ["Yes,"], ["he said."]),
            ("— Yes, she says.", ["Yes,"], ["she says."]),
            ("— Wait, Ana replies.", ["Wait,"], ["Ana replies."]),
            ("— Go, whispered Tom.", ["Go,"], ["whispered Tom."]),
            ("— Stop, he asks.", ["Stop,"], ["he asks."]),
            ("—Hola —dijo Ana.", ["Hola"], ["dijo Ana."]),
            ("—Hola —dice Ana—. Vamos.", ["Hola", "Vamos."], ["dice Ana"]),
            ("—Sí —respondió Luis.", ["Sí"], ["respondió Luis."]),
            ("—Sí —responde el guía.", ["Sí"], ["responde el guía."]),
            ("—¿Quién? —preguntó Ana.", ["¿Quién?"], ["preguntó Ana."]),
            ("—¿Quién? —pregunta Ana.", ["¿Quién?"], ["pregunta Ana."]),
            ("— Oui, répondit-il.", ["Oui,"], ["répondit-il."]),
            ("— Oui, répond-il.", ["Oui,"], ["répond-il."]),
            ("— Non, dit-elle.", ["Non,"], ["dit-elle."]),
            ("— Venez, s'écria-t-il.", ["Venez,"], ["s'écria-t-il."]),
            ("— Venez, s’écrie-t-elle.", ["Venez,"], ["s’écrie-t-elle."]),
            ("— Chut, murmura-t-elle.", ["Chut,"], ["murmura-t-elle."]),
            ("— Bon, fit-il.", ["Bon,"], ["fit-il."]),
            ("— Bon, fit-elle.", ["Bon,"], ["fit-elle."]),
            ("— Bon, fit-on.", ["Bon,"], ["fit-on."]),
            ("–Hola –dijo Ana–. Vamos.", ["Hola", "Vamos."], ["dijo Ana"]),
            ("— Sí, —dijo Ana—. Vamos.", ["Sí,", "Vamos."], ["dijo Ana"]),
            ("— Sí, señor —dijo Ana—. Vamos.", ["Sí, señor", "Vamos."], ["dijo Ana"]),
            ("—Hola —dijo Ana—. Es tarde —añadió Juan.",
             ["Hola", "Es tarde"], ["dijo Ana", "añadió Juan."]),
        ]
        for line, expected_spoken, expected_narrator in cases:
            with self.subTest(line=line):
                parts, ambiguous = dialogue_spans.split_dash_line(line, 1, len(line))
                self.assertFalse(ambiguous)
                self.assertEqual(
                    expected_spoken,
                    [line[a:b] for kind, a, b in parts if kind == "SPOKEN"],
                )
                self.assertEqual(
                    expected_narrator,
                    [line[a:b] for kind, a, b in parts if kind == "NARRATOR"],
                )
                self.assertEqual(
                    expected_spoken,
                    [line[a:b] for a, b in spoken_spans(line, "dash_lines")],
                )

    @staticmethod
    def _parts(line):
        parts, ambiguous = dialogue_spans.split_dash_line(line, 1, len(line))
        return ambiguous, [(kind, line[a:b].strip()) for kind, a, b in parts]

    def test_word_limit_and_boundary_guards_before_reporting_verb(self):
        for line, expected_tag in (
            ("— Yes, said John.", "said John."),
            ("— Yes, he replied.", "he replied."),
            ("— Yes, old John replied.", "old John replied."),
        ):
            with self.subTest(accepted=line):
                ambiguous, parts = self._parts(line)
                self.assertFalse(ambiguous)
                self.assertEqual(
                    [("NARRATOR", expected_tag)],
                    [part for part in parts if part[0] == "NARRATOR"],
                )
        for line in (
            "— Yes, the old man replied.",
            "—Hola —el viejo hombre dijo—. Vamos.",
            "— Hola, el muy tonto dijo que no.",
            "— Wait, I said nothing.",
            "— Wait, it won't fit.",
        ):
            with self.subTest(rejected=line):
                ambiguous, parts = self._parts(line)
                self.assertTrue(ambiguous)
                self.assertEqual(["SPOKEN"], [kind for kind, _text in parts])
        for line in (
            # The reporting verb is outside the 0-3 subject window, or is not a
            # reporting form: the line is plain speech, not an unverified tag.
            "— Yes, the tired old man replied.",
            "— Wait, no. He said nothing.",
            "— Please, don't ask.",
            "— Please, continue.",
        ):
            with self.subTest(no_candidate=line):
                ambiguous, parts = self._parts(line)
                self.assertFalse(ambiguous)
                self.assertEqual(["SPOKEN"], [kind for kind, _text in parts])

    def test_comma_introduced_tag_resumes_speech_and_period_tag_stays_narrator(self):
        cases = (
            ("— Oui, répondit-il, je viens demain.",
             [("SPOKEN", "Oui,"), ("NARRATOR", "répondit-il,"),
              ("SPOKEN", "je viens demain.")]),
            ("— Non, dit-elle, jamais.",
             [("SPOKEN", "Non,"), ("NARRATOR", "dit-elle,"),
              ("SPOKEN", "jamais.")]),
            ("— Non, dit-elle en souriant.",
             [("SPOKEN", "Non,"), ("NARRATOR", "dit-elle en souriant.")]),
            ("— Que vous seriez bon, monsieur, dit la dame, "
             "de vouloir bien ramasser mon éventail.",
             [("SPOKEN", "Que vous seriez bon, monsieur,"),
              ("NARRATOR", "dit la dame,"),
              ("SPOKEN", "de vouloir bien ramasser mon éventail.")]),
            ("— Non, dit-elle. — Jamais.",
             [("SPOKEN", "Non,"), ("NARRATOR", "dit-elle."),
              ("SPOKEN", "Jamais.")]),
        )
        for line, expected in cases:
            with self.subTest(line=line):
                ambiguous, parts = self._parts(line)
                self.assertFalse(ambiguous)
                self.assertEqual(expected, parts)

    def test_period_tag_with_continuation_is_not_vouched_for(self):
        line = "— Partez! dit Emma. C'est se moquer, je vous chasse."
        ambiguous, parts = self._parts(line)
        self.assertTrue(ambiguous)
        self.assertEqual(
            [("SPOKEN", "Partez!"),
             ("NARRATOR", "dit Emma. C'est se moquer, je vous chasse.")],
            parts,
        )

    def test_question_exclamation_and_ellipsis_introduced_tags(self):
        cases = (
            ("— Des moyens? répliqua M. Homais.",
             [("SPOKEN", "Des moyens?"), ("NARRATOR", "répliqua M. Homais.")]),
            ("— Artémise! criait la maîtresse d’auberge, de la voix.",
             [("SPOKEN", "Artémise!"),
              ("NARRATOR", "criait la maîtresse d’auberge,"),
              ("SPOKEN", "de la voix.")]),
            ("— Quel pauvre homme! quel pauvre homme! disait-elle tout bas, "
             "en se mordant les lèvres.",
             [("SPOKEN", "Quel pauvre homme! quel pauvre homme!"),
              ("NARRATOR", "disait-elle tout bas,"),
              ("SPOKEN", "en se mordant les lèvres.")]),
            ("— Ma cas... fit timidement le nouveau, promenant autour de lui.",
             [("SPOKEN", "Ma cas..."),
              ("NARRATOR", "fit timidement le nouveau,"),
              ("SPOKEN", "promenant autour de lui.")]),
            ("— Je ne sais pas… dit-il.",
             [("SPOKEN", "Je ne sais pas…"), ("NARRATOR", "dit-il.")]),
            ("— Vraiment! s'écria-t-il.",
             [("SPOKEN", "Vraiment!"), ("NARRATOR", "s'écria-t-il.")]),
        )
        for line, expected in cases:
            with self.subTest(line=line):
                ambiguous, parts = self._parts(line)
                self.assertFalse(ambiguous)
                self.assertEqual(expected, parts)

    def test_false_tag_readings_inside_speech_stay_whole(self):
        for line in (
            "— Dije que no, dijo que sí",
            "— Wait, I said nothing.",
            "— Fine, that said nothing.",
            "— Rien, autrement dit.",
            "— Señor, dice Pepe que sea yo franco con usted.",
            "— Bueno, como dice el refrán, no hay mal que dure.",
            "— En efecto, le vi, y me dijeron su nombre.",
            "— Hola, el muy tonto dijo que no.",
            "— Hola, el viejo hombre dijo—. Vamos.",
            "— Oui, comme on dit, c'est vrai.",
        ):
            with self.subTest(line=line):
                ambiguous, parts = self._parts(line)
                self.assertTrue(ambiguous)
                self.assertEqual(["SPOKEN"], [kind for kind, _text in parts])
                self.assertEqual([line[2:].strip()], [text for _kind, text in parts])

    def test_first_person_reporting_forms_are_speech_not_tags(self):
        for line in (
            "— Pues allí tienes, digo, loca no, cuerda.",
            "— Dije que no.",
        ):
            with self.subTest(line=line):
                ambiguous, parts = self._parts(line)
                self.assertFalse(ambiguous)
                self.assertEqual([("SPOKEN", line[2:].strip())], parts)

    def test_spanish_enclitic_tags(self):
        cases = (
            ("— Vete, preguntóle.", "preguntóle."),
            ("— Lárgate, díjole con rabia.", "díjole con rabia."),
            ("— Lárgate, contestóles.", "contestóles."),
            ("— Lárgate, preguntóle Ana.", "preguntóle Ana."),
        )
        for line, expected_tag in cases:
            with self.subTest(line=line):
                ambiguous, parts = self._parts(line)
                self.assertFalse(ambiguous)
                self.assertEqual(
                    [("NARRATOR", expected_tag)],
                    [part for part in parts if part[0] == "NARRATOR"],
                )

    def test_a_later_unverified_break_keeps_the_line_ambiguous(self):
        for line in (
            "—Hola —dijo Ana— y el tren —tarde otra vez— llegó.",
            "—Hola —dijo Ana—. El tren —tarde otra vez— llegó.",
        ):
            with self.subTest(line=line):
                ambiguous, parts = self._parts(line)
                self.assertTrue(ambiguous)
                self.assertIn(("NARRATOR", "dijo Ana"), parts)
        ambiguous, parts = self._parts("—Hola —dijo Ana—. Vamos.")
        self.assertFalse(ambiguous)
        self.assertEqual(
            [("SPOKEN", "Hola"), ("NARRATOR", "dijo Ana"), ("SPOKEN", "Vamos.")],
            parts,
        )

    def test_negative_controls_and_degenerate_dash_lines(self):
        for line, expected_ambiguous in (
            ("— The train — late again — finally came.", True),
            ("— Wait — I forgot the keys.", True),
            ("— Wait, she turned away.", False),
            ("— I was going to—", False),
            ("— Primera línea.", False),
        ):
            with self.subTest(line=line):
                parts, ambiguous = dialogue_spans.split_dash_line(line, 1, len(line))
                self.assertEqual(expected_ambiguous, ambiguous)
                self.assertEqual([line[2:]], [line[a:b] for a, b in spoken_spans(line, "dash_lines")])
                self.assertEqual(["SPOKEN"], [kind for kind, _a, _b in parts])
        self.assertEqual([], spoken_spans("The train — late again — finally came.", "dash_lines"))
        paired = 'She sighed. "The train — late again — finally came." "Yes, he replied."'
        self.assertEqual(
            ["The train — late again — finally came.", "Yes, he replied."],
            [paired[a:b] for a, b in spoken_spans(paired, "paired_quotes")],
        )
        mixed = "“Line.”\n" * 5 + "— Oui, répondit-il."
        other = [mixed[a:b] for a, b in get_other_speech_spans(mixed, "paired_quotes")]
        self.assertEqual(["Oui,"], other)
        for edge in ("—   ", "— —dijo Ana.", "—Hola —dijo Ana—."):
            with self.subTest(edge=edge):
                spans = spoken_spans(edge, "dash_lines")
                self.assertIs(True, validate_spoken_spans(spans, edge))

    def test_period_tag_continuation_is_ambiguous_in_the_source_map(self):
        """The unverified tail must not be voiced as NARRATOR by the map."""
        line = "— Partez! dit Emma. C'est se moquer, je vous chasse."
        source = "\n".join([line] + [f"— Filler {i} dit-il." for i in range(5)])
        entries = [
            {"speaker": "EMMA", "text": "Partez!"},
            {"speaker": "NARRATOR", "text": "dit Emma."},
            {"speaker": "EMMA", "text": "C'est se moquer, je vous chasse."},
        ]
        mapped = apply_dialogue_map(entries, source)["entries"]
        self.assertTrue(mapped[0]["spoken"])
        self.assertFalse(mapped[1]["spoken"])
        self.assertNotIn("spoken", mapped[2])
        self.assertEqual("unverified_dash_tail", mapped[2]["dialogue_ambiguity"])
        self.assertEqual("EMMA", mapped[2]["speaker"])
        self.assertEqual([], apply_dialogue_map(entries, source)["narration_changes"])
        # The same line through both production callers leaves the speaker.
        self.assertEqual("EMMA", apply_source_narration(mapped)[0][2]["speaker"])

    def test_period_tag_continuation_is_ambiguous_in_a_weak_ascii_book_too(self):
        """The `--` form of the pinned em-dash tail contract (#2447 r7 B1).

        The tail scan must ask the same whole-book question as labelling: with
        the book's `dash_lines` answer and its weak evidence, the period-tag
        tail is routed `unverified_dash_tail` and the model's EMMA label is
        kept, exactly as the `—` form above. Without the answer the tail scan
        yields nothing and the map confidently overwrites EMMA with NARRATOR.
        """
        line = "-- Partez! dit Emma. C'est se moquer, je vous chasse."
        source = "\n".join([line] + [f"-- Filler {i} dit-il." for i in range(5)])
        self.assertEqual("dash_lines", detect_convention(source))
        self.assertTrue(
            dialogue_spans._weak_dash_dialogue_established(source))
        self.assertEqual([(21, 53)],
                         dialogue_spans.dash_line_unverified_tails(
                             source, "dash_lines", True))
        # The prefix and range helpers take the same book answers (Rule 15),
        # so a whole-book caller cannot label the weak line by one answer and
        # route its interior breaks by another.
        self.assertEqual(
            ["Partez"],
            dialogue_spans.dash_line_unverified_prefixes(
                source, "dash_lines", True))
        self.assertEqual(
            [(21, 53)],
            dialogue_spans.dash_line_unverified_ranges(
                source, "dash_lines", True))
        entries = [
            {"speaker": "EMMA", "text": "Partez!"},
            {"speaker": "NARRATOR", "text": "dit Emma."},
            {"speaker": "EMMA", "text": "C'est se moquer, je vous chasse."},
        ]
        mapped = apply_dialogue_map(entries, source)["entries"]
        self.assertTrue(mapped[0]["spoken"])
        self.assertIs(False, mapped[1]["spoken"])
        self.assertNotIn("spoken", mapped[2])
        self.assertEqual("unverified_dash_tail", mapped[2]["dialogue_ambiguity"])
        self.assertEqual("EMMA", mapped[2]["speaker"])
        self.assertEqual([], apply_dialogue_map(entries, source)["narration_changes"])
        self.assertEqual("EMMA", apply_source_narration(mapped)[0][2]["speaker"])

    def test_refused_weak_dash_lines_route_instead_of_becoming_narrator(self):
        """#2447 r8 BLOCKER 1: a refused `--` line keeps the model's speaker.

        In a book that runs `--` dialogue, a line the shared per-line
        predicate refuses (one-word reply, vocative, name-shaped imperative,
        structural row) is dialogue-ambiguous, not narration. Main on this
        quote-free text detects `None` and changes nothing; main on the em
        form voices the line. Head must not overwrite the model with
        NARRATOR, and must not voice the line as certified speech either.
        """
        base = ["--¿Vienes mañana a la feria? --preguntó Juan.",
                "--No lo sé todavía --dijo Ana--. Depende del tiempo.",
                "--¿Y si llueve? --insistió él.",
                "--Entonces me quedo en casa.",
                "--¡Qué pena! --exclamó Juan."]
        for line, text in (("--No.", "No."), ("--Sí.", "Sí."),
                           ("--Mamá.", "Mamá."), ("--Mamá", "Mamá"),
                           ("--Señor García", "Señor García"),
                           ("--Adelante, Sr. Licurgo.",
                            "Adelante, Sr. Licurgo."),
                           ("-- Jamais.", "Jamais."),
                           ("--Chapter One.", "Chapter One."),
                           ("--John Smith", "John Smith")):
            with self.subTest(line=line):
                book = "\n".join(base + [line] + base)
                self.assertEqual("dash_lines", detect_convention(book))
                self.assertTrue(
                    dialogue_spans._weak_dash_dialogue_established(book))
                mapped = apply_dialogue_map(
                    [{"speaker": "ANA", "text": text}], book)
                row = mapped["entries"][0]
                self.assertEqual("ANA", row["speaker"])
                self.assertEqual("weak_dash_ambiguity",
                                 row["dialogue_ambiguity"])
                self.assertNotIn("spoken", row)
                self.assertEqual(1, mapped["ambiguous"])
                self.assertEqual([], mapped["narration_changes"])
                self.assertEqual(
                    "ANA", apply_source_narration([row])[0][0]["speaker"])
        # A model split of a refused line into two entries routes BOTH halves:
        # the refused range is the whole body, not its first character
        # (#2447 gate 5 nit 2). With the shrunk range the second entry would
        # be certified narration and overwritten with NARRATOR.
        book = "\n".join(base + ["--Adelante, Sr. Licurgo."] + base)
        split = apply_dialogue_map(
            [{"speaker": "ANA", "text": "Adelante,"},
             {"speaker": "ANA", "text": "Sr. Licurgo."}], book)
        self.assertEqual(["weak_dash_ambiguity", "weak_dash_ambiguity"],
                         [row.get("dialogue_ambiguity")
                          for row in split["entries"]])
        self.assertEqual(["ANA", "ANA"],
                         [row["speaker"] for row in split["entries"]])
        self.assertEqual([], split["narration_changes"])

    def test_printed_label_lines_route_in_a_weak_dash_book(self):
        """#2447 r8 BLOCKER 2: Circe `NAME: …` lines keep the model's speaker.

        On the real PG ASCII *Ulysses* main reads the book as `label_lines`
        and voices the `BLOOM: …` / `ZOE: …` lines. Head reads `dash_lines`,
        so without a route those rows became NARRATOR with a narration
        change. A printed label in a book that runs `--` dialogue is
        `other_convention`: the model's speaker is kept and the line is
        never voiced as certified dash speech.
        """
        dash = "\n".join(
            "-- %s, she said, and waited.\n-- %s?" % (word, word)
            for word in ("Where are you going", "Come back",
                         "Why did you leave", "I don't know", "Tell me",
                         "Never mind"))
        book = dash + "\n\nBLOOM: _(Runs to Stephen)_ Come along.\n\nZOE: Wait.\n"
        self.assertEqual("dash_lines", detect_convention(book))
        self.assertTrue(dialogue_spans._weak_dash_dialogue_established(book))
        for text in ("_(Runs to Stephen)_ Come along.", "Wait."):
            with self.subTest(text=text):
                mapped = apply_dialogue_map(
                    [{"speaker": "STEPHEN", "text": text}], book)
                row = mapped["entries"][0]
                self.assertEqual("STEPHEN", row["speaker"])
                self.assertEqual("other_convention",
                                 row["dialogue_ambiguity"])
                self.assertNotIn("spoken", row)
                self.assertEqual([], mapped["narration_changes"])

    def test_em_dash_book_with_anchored_ascii_lines_keeps_main_behaviour(self):
        """#2447 r8 nit 1 (r6): an em-dash book keeps main's `--` behaviour.

        `--` is not this book's dialogue form even when three anchored `--`
        lines would otherwise establish the weak form. Main never read `--`
        as dialogue, so the lines stay narration and a model label is
        corrected exactly as on main. Without the strong-line guard
        `mark_entries` certified them. A printed label in the same em book
        also keeps main's narration.
        """
        em = "\n".join(
            "—¿Vienes mañana %d? —preguntó Juan.\n—No puedo —dijo Ana." % i
            for i in range(6))
        ascii_lines = ("--¿Y tú? --preguntó él.\n--¡Nunca! --gritó ella.\n"
                       "--¿Por qué? --dijo él.")
        book = em + "\n\n" + ascii_lines
        self.assertEqual("dash_lines", detect_convention(book))
        self.assertFalse(
            dialogue_spans._weak_dash_dialogue_established(book))
        self.assertEqual(12, len(spoken_spans(book)))
        for text in ("¿Y tú?", "¡Nunca!"):
            with self.subTest(text=text):
                mapped = apply_dialogue_map(
                    [{"speaker": "ANA", "text": text}], book)
                row = mapped["entries"][0]
                self.assertEqual("NARRATOR", row["speaker"])
                self.assertIs(False, row["spoken"])
                self.assertNotIn("dialogue_ambiguity", row)
                self.assertEqual(1, len(mapped["narration_changes"]))
                self.assertEqual(0, mapped["ambiguous"])
        # A label line is routeable only where the book's own dialogue is the
        # weak `--` form.
        with_label = book + "\n\nBLOOM: Wait."
        row = apply_dialogue_map(
            [{"speaker": "STEPHEN", "text": "Wait."}], with_label
        )["entries"][0]
        self.assertEqual("NARRATOR", row["speaker"])
        self.assertIs(False, row["spoken"])
        self.assertNotIn("dialogue_ambiguity", row)

    def test_hard_wrapped_weak_dash_continuation_routes_instead_of_narrating(self):
        """#2447 r9 BLOCKER 1: a wrapped `--` speech keeps the model's speaker.

        Gutenberg plain text is hard-wrapped, and `DASH_LINE` captures only the
        first physical line. On a quote-free `--` book main detects `None` and
        keeps the model's speaker, so the rest of the speech must be routed,
        not rewritten to NARRATOR. The paragraph break ends the speech; a
        separate paragraph is narration again, exactly as main labels it.
        """
        base = ["--¿Vienes mañana a la feria? --preguntó Juan.",
                "--No lo sé todavía --dijo Ana--. Depende del tiempo.",
                "--¿Y si llueve? --insistió él.",
                "--Entonces me quedo en casa.",
                "--¡Qué pena! --exclamó Juan."]
        wrapped = ("--Pues mira, yo no pienso ir porque mañana tengo\n"
                   "que trabajar en el campo. Mi padre me espera.")
        book = "\n".join(base) + "\n\n" + wrapped + "\n\n" + "\n".join(base)
        self.assertEqual("dash_lines", detect_convention(book))
        self.assertTrue(dialogue_spans._weak_dash_dialogue_established(book))
        mapped = apply_dialogue_map(
            [{"speaker": "ANA", "text": "Mi padre me espera."}], book)
        row = mapped["entries"][0]
        self.assertEqual("ANA", row["speaker"])
        self.assertEqual("weak_dash_ambiguity", row["dialogue_ambiguity"])
        self.assertNotIn("spoken", row)
        self.assertEqual(1, mapped["ambiguous"])
        self.assertEqual([], mapped["narration_changes"])
        # Both wrapped lines are routed; the dash line itself is not part of
        # the continuation ranges, and a new paragraph starts clean.
        text = "--Pues mira, tengo\nque trabajar.\n\nOtra cosa.\n--No.\nSigue.\n"
        ranges = dialogue_spans._weak_dash_continuation_ranges(text)
        self.assertEqual(["que trabajar.", "Sigue."],
                         [text[start:stop] for start, stop in ranges])
        # With quote spans in the book, main detects a convention and labels
        # the narration before the dash NARRATOR. Routing starts at the dash
        # line, so that line keeps main's verdict.
        quoted = ("\n".join(base)
                  + '\n\nElla leyó "La Regenta" en voz alta.'
                  + '\n\nÉl citó "unos versos".'
                  + "\n\nAna miró al suelo.\n--No quiero ir.")
        self.assertEqual("dash_lines", detect_convention(quoted))
        self.assertTrue(dialogue_spans._weak_dash_dialogue_established(quoted))
        for text, expected in (("Ana miró al suelo.", "NARRATOR"),
                               ("No quiero ir.", "ANA")):
            with self.subTest(text=text):
                mapped = apply_dialogue_map(
                    [{"speaker": "ANA", "text": text}], quoted)
                row = mapped["entries"][0]
                self.assertEqual(expected, row["speaker"])
                if expected == "NARRATOR":
                    self.assertIs(False, row["spoken"])
                    self.assertEqual(1, len(mapped["narration_changes"]))
                else:
                    self.assertIs(True, row["spoken"])
                    self.assertEqual([], mapped["narration_changes"])

    def test_mid_line_weak_dash_opener_routes_its_wrapped_lines(self):
        """#2447 r10 BLOCKER 1: a speech opened mid-line keeps the speaker.

        A `--` speech can open after a colon or a finished sentence inside a
        hard-wrapped line. `DASH_LINE` captures only a line that STARTS with
        `--`, so on a quote-free `--` book main detects `None` and keeps the
        model's speaker while head certified the wrapped lines narration. The
        opener line and every later line of its paragraph are routed; the
        paragraph break ends the speech.
        """
        base = ["--¿Vienes mañana a la feria? --preguntó Juan.",
                "--No lo sé todavía --dijo Ana--. Depende del tiempo.",
                "--¿Y si llueve? --insistió él.",
                "--Entonces me quedo en casa.",
                "--¡Qué pena! --exclamó Juan."]
        wrapped = ("Pepe se volvió hacia su tía y le dijo: --Señora, yo no\n"
                   "puedo consentir esto de ninguna manera.")
        book = "\n".join(base) + "\n\n" + wrapped + "\n\n" + "\n".join(base)
        self.assertEqual("dash_lines", detect_convention(book))
        self.assertTrue(dialogue_spans._weak_dash_dialogue_established(book))
        ranges = dialogue_spans._weak_dash_continuation_ranges(book)
        self.assertEqual(["Pepe se volvió hacia su tía y le dijo: --Señora, yo no",
                          "puedo consentir esto de ninguna manera."],
                         [book[start:stop] for start, stop in ranges])
        mapped = apply_dialogue_map(
            [{"speaker": "ANA", "text": "Señora, yo no"},
             {"speaker": "ANA",
              "text": "puedo consentir esto de ninguna manera."}], book)
        for row in mapped["entries"]:
            self.assertEqual("ANA", row["speaker"])
            self.assertEqual("weak_dash_ambiguity",
                             row["dialogue_ambiguity"])
            self.assertNotIn("spoken", row)
        self.assertEqual(2, mapped["ambiguous"])
        self.assertEqual([], mapped["narration_changes"])
        # A three-line variant: the opener sits on the second line.
        three = ("Pepe se volvió hacia su tía y le dijo\n"
                 "muy serio: --Señora, yo no puedo consentir\n"
                 "esto que usted me propone.")
        book3 = "\n".join(base) + "\n\n" + three + "\n\n" + "\n".join(base)
        row = apply_dialogue_map(
            [{"speaker": "ANA", "text": "esto que usted me propone."}],
            book3)["entries"][0]
        self.assertEqual("ANA", row["speaker"])
        self.assertEqual("weak_dash_ambiguity", row["dialogue_ambiguity"])
        self.assertNotIn("spoken", row)
        # The ordinary Spanish no-space colon opener (`dijo:--Yo`) and a
        # spaced sentence-end opener (`dudó. --Señora`) are the same question.
        for sentence in ("Pepe dijo:--Señora, yo no",
                         "Pepe dudó un momento. --Señora, yo no"):
            with self.subTest(sentence=sentence):
                opened = (sentence + "\npuedo consentir esto de ninguna manera.")
                book4 = ("\n".join(base) + "\n\n" + opened + "\n\n"
                         + "\n".join(base))
                row = apply_dialogue_map(
                    [{"speaker": "ANA",
                      "text": "puedo consentir esto de ninguna manera."}],
                    book4)["entries"][0]
                self.assertEqual("ANA", row["speaker"])
                self.assertEqual("weak_dash_ambiguity",
                                 row["dialogue_ambiguity"])
                self.assertNotIn("spoken", row)
        # An em-dash book keeps main's wrapped-continuation narration: the
        # weak-form opener route is unreachable there.
        em_base = [line.replace("--", "—") for line in base]
        em_book = ("\n".join(em_base) + "\n\n"
                   + wrapped.replace("--", "—") + "\n\n" + "\n".join(em_base))
        self.assertEqual("dash_lines", detect_convention(em_book))
        self.assertFalse(
            dialogue_spans._weak_dash_dialogue_established(em_book))
        row = apply_dialogue_map(
            [{"speaker": "ANA",
              "text": "puedo consentir esto de ninguna manera."}],
            em_book)["entries"][0]
        self.assertEqual("NARRATOR", row["speaker"])
        self.assertIs(False, row["spoken"])
        self.assertNotIn("dialogue_ambiguity", row)

    def test_printed_prefix_weak_dash_opener_routes_its_lines(self):
        """#2447 r10 BLOCKER 1: `[25] --` and `25. --` open a speech too.

        The school edition of *Doña Perfecta* prints a line number every five
        lines, so the dialogue dash is no longer the first character of the
        line. Main detects `None` on the quote-free text and keeps the model's
        speaker; every line of such a paragraph must be routed, including the
        opener line itself and the later numbered continuation lines.
        """
        base = ["--¿Vienes mañana a la feria? --preguntó Juan.",
                "--No lo sé todavía --dijo Ana--. Depende del tiempo.",
                "--¿Y si llueve? --insistió él.",
                "--Entonces me quedo en casa.",
                "--¡Qué pena! --exclamó Juan."]
        numbered = ("[25] --Sr. Caballuco--dijo el canónigo,--no es mucho que\n"
                    "[30] venga de tan lejos.\n"
                    "[35] --¿Y qué trae? --preguntó el señor.")
        book = "\n".join(base) + "\n\n" + numbered + "\n\n" + "\n".join(base)
        self.assertEqual("dash_lines", detect_convention(book))
        self.assertTrue(dialogue_spans._weak_dash_dialogue_established(book))
        ranges = dialogue_spans._weak_dash_continuation_ranges(book)
        self.assertEqual(
            ["[25] --Sr. Caballuco--dijo el canónigo,--no es mucho que",
             "[30] venga de tan lejos.",
             "[35] --¿Y qué trae? --preguntó el señor."],
            [book[start:stop] for start, stop in ranges])
        for text, expected in (
                ("Sr. Caballuco--dijo el canónigo,--no es mucho que", "ANA"),
                ("venga de tan lejos.", "ANA"),
                ("¿Y qué trae?", "ANA")):
            with self.subTest(text=text):
                row = apply_dialogue_map(
                    [{"speaker": "ANA", "text": text}], book)["entries"][0]
                self.assertEqual(expected, row["speaker"])
                self.assertEqual("weak_dash_ambiguity",
                                 row["dialogue_ambiguity"])
                self.assertNotIn("spoken", row)
        # `25. --` is the other printed prefix shape.
        item = "25. --No quiero irme de aquí."
        book2 = "\n".join(base) + "\n\n" + item + "\n\n" + "\n".join(base)
        row = apply_dialogue_map(
            [{"speaker": "ANA", "text": "No quiero irme de aquí."}],
            book2)["entries"][0]
        self.assertEqual("ANA", row["speaker"])
        self.assertEqual("weak_dash_ambiguity", row["dialogue_ambiguity"])

    def test_hyphen_run_typo_opens_a_weak_dash_route(self):
        """#2447 r10 BLOCKER 1: `--- No quiero` is the printed typo of `--`.

        A school edition prints one three-hyphen line as a dialogue opener.
        It is not in the dash table (a rule or a longer mark), so the shared
        opener question accepts a hyphen run of three or more only at a line
        start, padded and with a speech body. The line and its following
        wrapped line are routed, never narrated.
        """
        base = ["--¿Vienes mañana a la feria? --preguntó Juan.",
                "--No lo sé todavía --dijo Ana--. Depende del tiempo.",
                "--¿Y si llueve? --insistió él.",
                "--Entonces me quedo en casa.",
                "--¡Qué pena! --exclamó Juan."]
        typo = "--- No quiero ir.\nSigue la voz del maestro."
        book = "\n".join(base) + "\n\n" + typo + "\n\n" + "\n".join(base)
        self.assertEqual("dash_lines", detect_convention(book))
        self.assertTrue(dialogue_spans._weak_dash_dialogue_established(book))
        self.assertEqual(
            ["--- No quiero ir.", "Sigue la voz del maestro."],
            [book[start:stop] for start, stop in
             dialogue_spans._weak_dash_continuation_ranges(book)])
        for text in ("No quiero ir.", "Sigue la voz del maestro."):
            with self.subTest(text=text):
                row = apply_dialogue_map(
                    [{"speaker": "ANA", "text": text}], book)["entries"][0]
                self.assertEqual("ANA", row["speaker"])
                self.assertEqual("weak_dash_ambiguity",
                                 row["dialogue_ambiguity"])
                self.assertNotIn("spoken", row)

    def test_word_join_interruption_never_opens_a_weak_dash_route(self):
        """#2447 r10/r11: a plain `word--word` join is not a speech opener.

        A dash inside a word is an interruption in narration, not dialogue, so
        the opener question answers None there and the line stays a narration
        row (#2395 labels it NARRATOR in this book). A reporting verb on the
        right is the one exception (`días--dijo`, covered by
        `test_every_non_word_join_weak_dash_opens_a_route`); every other `--`
        on a line opens a route, including a tight `?--` after a finished
        sentence, which r11 decided must never be NARRATOR-where-main-keeps
        (#2447 r11 BLOCKER 1).
        """
        base = ["--¿Vienes mañana a la feria? --preguntó Juan.",
                "--No lo sé todavía --dijo Ana--. Depende del tiempo.",
                "--¿Y si llueve? --insistió él.",
                "--Entonces me quedo en casa.",
                "--¡Qué pena! --exclamó Juan."]
        line = "El río crecía--y nadie lo miraba--aquella tarde."
        interrupted = "El viaje acababa?--seguía lloviendo."
        book = ("\n".join(base) + "\n\n" + line + "\n" + interrupted + "\n"
                "Seguía lloviendo.\n\n" + "\n".join(base))
        self.assertEqual("dash_lines", detect_convention(book))
        self.assertTrue(dialogue_spans._weak_dash_dialogue_established(book))
        start = book.index(line)
        self.assertFalse(
            dialogue_spans._has_weak_dash_speech_opener(
                book, start, start + len(line)))
        # One side alone opens: `?--` is the tight sentence-end opener.
        start = book.index(interrupted)
        self.assertIs(True,
            dialogue_spans._has_weak_dash_speech_opener(
                book, start, start + len(interrupted)))
        self.assertEqual([interrupted, "Seguía lloviendo."],
                         [book[start:stop] for start, stop in
                          dialogue_spans._weak_dash_continuation_ranges(book)])
        mapped = apply_dialogue_map(
            [{"speaker": "NARRATOR", "text": line}], book)
        row = mapped["entries"][0]
        self.assertEqual("NARRATOR", row["speaker"])
        self.assertIs(False, row["spoken"])
        self.assertNotIn("dialogue_ambiguity", row)
        self.assertEqual([], mapped["narration_changes"])
        for text in (interrupted, "Seguía lloviendo."):
            with self.subTest(text=text):
                mapped = apply_dialogue_map(
                    [{"speaker": "ANA", "text": text}], book)
                row = mapped["entries"][0]
                self.assertEqual("ANA", row["speaker"])
                self.assertNotIn("spoken", row)
                self.assertEqual("weak_dash_ambiguity",
                                 row["dialogue_ambiguity"])
                self.assertEqual([], mapped["narration_changes"])

    def test_every_non_word_join_weak_dash_opens_a_route(self):
        """#2447 r11 BLOCKER 1: any `--` that is not a word join opens speech.

        The r10 spacing guard refused a tight `.--` / `?--` / `!--`, a `(--`
        prefix and a tag line whose opening dash the edition dropped, so on a
        quote-free `--` book those speech rows became NARRATOR where main
        keeps the model's speaker. The one rule is now: a hyphen run of two or
        more routes its whole line and the rest of the paragraph unless a word
        character sits on BOTH sides. A reporting verb on the right is a tag
        (`días--dijo`), not a join, so it routes. Every case below keeps the
        model's speaker and is never voiced.
        """
        base = ["--¿Vienes mañana a la feria? --preguntó Juan.",
                "--No lo sé todavía --dijo Ana--. Depende del tiempo.",
                "--¿Y si llueve? --insistió él.",
                "--Entonces me quedo en casa.",
                "--¡Qué pena! --exclamó Juan."]
        cases = (
            # The Galdós/Clarín shape: speech opens tight after narration.
            ("La doncella sirvió el té.--¿Ha llegado el médico?"
             "--preguntó el amo, sin levantar la vista.",
             [{"speaker": "AMO", "text": "¿Ha llegado el médico?"}],
             ["AMO"]),
            ("Doña Rosa suspiró.--Pero con esa conciencia, tener un sentido"
             " moral tan alto--añadió su primo--, me pone en un apuro.",
             [{"speaker": "DELFIN", "text": "sentido moral tan alto"}],
             ["DELFIN"]),
            # `(--` opener on its own, with no second dash to route it.
            ("(--¡Vete de aquí!)",
             [{"speaker": "ALVARO", "text": "¡Vete de aquí!"}], ["ALVARO"]),
            # `(--` opener and the `!--` tag inside the same line.
            ("(--¡Animal!--pensó el muchacho.)",
             [{"speaker": "ALVARO", "text": "¡Animal!"}], ["ALVARO"]),
            # A word on the LEFT alone is not a join: the right side opens.
            ("El centinela gritó--¿Quién vive?",
             [{"speaker": "ANDREA", "text": "¿Quién vive?"}], ["ANDREA"]),
            # A dropped opening dash, with the tag inside the line.
            ("¿Dónde está nuestra mesa?--preguntó el niño--.\n"
             "Vamos hacia ella.",
             [{"speaker": "PABLO", "text": "¿Dónde está nuestra mesa?"},
              {"speaker": "PABLO", "text": "Vamos hacia ella."}],
             ["PABLO", "PABLO"]),
            # A reporting-verb tag that abuts the preceding word is speech, not
            # a `word--word` join (#2447 r11 gate no-opener class).
            ("Hace días--dijo el maestro--que no vendría.",
             [{"speaker": "PABLO", "text": "que no vendría."}], ["PABLO"]),
            # `25.` item number, with and without the space.
            ("25.--No quiero irme de aquí.",
             [{"speaker": "ANA", "text": "No quiero irme de aquí."}],
             ["ANA"]),
            ("25.-- No quiero irme de aquí.",
             [{"speaker": "ANA", "text": "No quiero irme de aquí."}],
             ["ANA"]),
            # Openers after `?` and `!`, the untested r10 branch.
            ("¿Vienes conmigo?--preguntó Juan.",
             [{"speaker": "ANA", "text": "¿Vienes conmigo?"}], ["ANA"]),
            ("¡Qué horror!--exclamó Juan.",
             [{"speaker": "ANA", "text": "¡Qué horror!"}], ["ANA"]),
        )
        for line, entries, expected in cases:
            with self.subTest(line=line):
                book = ("\n".join(base) + "\n\n" + line + "\n\n"
                        + "\n".join(base))
                self.assertEqual("dash_lines", detect_convention(book))
                self.assertTrue(
                    dialogue_spans._weak_dash_dialogue_established(book))
                ranges = dialogue_spans._weak_dash_continuation_ranges(book)
                routed = [book[start:stop] for start, stop in ranges]
                for physical in line.split("\n"):
                    self.assertIn(physical, routed)
                mapped = apply_dialogue_map(entries, book)
                self.assertEqual(expected,
                                 [row["speaker"] for row in mapped["entries"]])
                for row in mapped["entries"]:
                    self.assertNotIn("spoken", row)
                    self.assertEqual("weak_dash_ambiguity",
                                     row["dialogue_ambiguity"])
                self.assertEqual([], mapped["narration_changes"])

    def test_trailing_weak_dash_opener_routes_the_next_line(self):
        """#2456: a hard wrap can leave the `--` opener last on its line.

        `Pepe le dijo: --` opens the speech on the next line, so that line is
        routed (model speaker kept) like any other opener's continuation,
        never certified NARRATOR. Trailing blanks and a CRLF wrap read the
        same. A line that holds only hyphens is a rule, not an opener.
        """
        base = ["--¿Vienes mañana a la feria? --preguntó Juan.",
                "--No lo sé todavía --dijo Ana--. Depende del tiempo.",
                "--¿Y si llueve? --insistió él.",
                "--Entonces me quedo en casa.",
                "--¡Qué pena! --exclamó Juan."]
        for opener, wrap in (("Pepe le dijo: --", "\n"),
                             ("Pepe le dijo: --  ", "\r\n"),
                             ("Pepe le dijo:--", "\n"),
                             ("Pepe le dijo: ---", "\n")):
            paragraph = opener + wrap + "Señora, yo no puedo."
            book = "\n".join(base) + "\n\n" + paragraph + "\n\n" + "\n".join(base)
            with self.subTest(paragraph=paragraph):
                self.assertEqual("dash_lines", detect_convention(book))
                self.assertTrue(
                    dialogue_spans._weak_dash_dialogue_established(book))
                self.assertEqual(
                    [opener, "Señora, yo no puedo."],
                    [book[start:stop] for start, stop in
                     dialogue_spans._weak_dash_continuation_ranges(book)])
                mapped = apply_dialogue_map(
                    [{"speaker": "ANA", "text": "Señora, yo no puedo."}], book)
                row = mapped["entries"][0]
                self.assertEqual("ANA", row["speaker"])
                self.assertNotIn("spoken", row)
                self.assertEqual("weak_dash_ambiguity", row["dialogue_ambiguity"])
                self.assertEqual([], mapped["narration_changes"])
        # The opener may be the last character of the text: nothing follows it
        # to join, so it opens.
        self.assertIs(True, dialogue_spans._has_weak_dash_speech_opener(
            "Pepe le dijo: --", 0, len("Pepe le dijo: --")))
        # A rule of hyphens alone on its line opens nothing, so the narration
        # after it stays narration.
        rule = "Capítulo uno\n----------\nEra de noche."
        book = "\n".join(base) + "\n\n" + rule + "\n\n" + "\n".join(base)
        self.assertTrue(dialogue_spans._weak_dash_dialogue_established(book))
        self.assertEqual([], dialogue_spans._weak_dash_continuation_ranges(book))
        start = book.index("----------")
        self.assertIs(False, dialogue_spans._has_weak_dash_speech_opener(
            book, start, start + len("----------")))
        mapped = apply_dialogue_map(
            [{"speaker": "NARRATOR", "text": "Era de noche."}], book)
        self.assertIs(False, mapped["entries"][0]["spoken"])
        self.assertNotIn("dialogue_ambiguity", mapped["entries"][0])

    def test_weak_dash_join_edge_guards(self):
        """#2457: the two edge guards of the word-join check.

        A `--` at the very start of the text has no character before it, so
        it is an opener: it must not read the text's last character as its
        left side. `_` is a word character, so `a_--_b` is a join and opens
        nothing.
        """
        text = "--hola mundo"
        self.assertIs(False, dialogue_spans._weak_dash_run_joins_words(text, 0, 2))
        self.assertIs(True, dialogue_spans._has_weak_dash_speech_opener(
            text, 0, len(text)))
        text = "a_--_b"
        self.assertIs(True, dialogue_spans._weak_dash_run_joins_words(text, 2, 4))
        self.assertIs(False, dialogue_spans._has_weak_dash_speech_opener(
            text, 0, len(text)))
        # One underscore side alone is not a join: the other side opens.
        text = "a_-- b"
        self.assertIs(False, dialogue_spans._weak_dash_run_joins_words(text, 2, 4))
        self.assertIs(True, dialogue_spans._has_weak_dash_speech_opener(
            text, 0, len(text)))

    def test_hard_wrapped_em_dash_continuation_keeps_main_behaviour(self):
        """An em/en-dash book keeps main's wrapped-continuation narration.

        Main has no weak `--` question: in a book whose dialogue is `—`, the
        line after a wrapped `—` speech is narration and a model label is
        corrected to NARRATOR. The weak-form continuation route must not be
        reached there (#2447 r9 BLOCKER 1, decided scope).
        """
        em = "\n".join("—¿Vienes mañana %d? —preguntó Juan." % i
                       for i in range(6))
        book = em + "\n\n—Pues mira, tengo\nque trabajar en el campo."
        self.assertEqual("dash_lines", detect_convention(book))
        self.assertFalse(dialogue_spans._weak_dash_dialogue_established(book))
        mapped = apply_dialogue_map(
            [{"speaker": "ANA", "text": "que trabajar en el campo."}], book)
        row = mapped["entries"][0]
        self.assertEqual("NARRATOR", row["speaker"])
        self.assertIs(False, row["spoken"])
        self.assertNotIn("dialogue_ambiguity", row)
        self.assertEqual(1, len(mapped["narration_changes"]))

    def test_comma_tag_tail_is_unverified_in_weak_and_strong_dash_books(self):
        """A comma after a dash-opened tag leaves the tail to the model."""
        base = ["--¿Vienes mañana a la feria? --preguntó Juan.",
                "--No lo sé todavía --dijo Ana--. Depende del tiempo.",
                "--¿Y si llueve? --insistió él.",
                "--Entonces me quedo en casa.",
                "--¡Qué pena! --exclamó Juan."]
        ascii_line = "--Sí --dijo Juan, y salió de la casa sin mirar atrás."
        em_line = "—Sí —dijo Juan, y salió de la casa sin mirar atrás."
        for separator, line in (("--", ascii_line), ("—", em_line)):
            with self.subTest(separator=separator):
                book = ("\n".join(base) if separator == "--" else
                        "\n".join(value.replace("--", "—") for value in base))
                book = book + "\n\n" + line + "\n"
                mapped = apply_dialogue_map(
                    [{"speaker": "JOHN",
                      "text": "y salió de la casa sin mirar atrás."}], book)
                row = mapped["entries"][0]
                self.assertEqual("JOHN", row["speaker"])
                self.assertNotIn("spoken", row)
                self.assertEqual("unverified_dash_tail", row["dialogue_ambiguity"])
                self.assertEqual([], mapped["narration_changes"])

    def test_confident_comma_tag_keeps_the_source_map(self):
        line = "— Oui, répondit-il, je viens demain."
        source = "\n".join([line] + [f"— Filler {i} dit-il." for i in range(5)])
        entries = [
            {"speaker": "CHARLES", "text": "Oui,"},
            {"speaker": "NARRATOR", "text": "répondit-il,"},
            {"speaker": "CHARLES", "text": "je viens demain."},
        ]
        mapped = apply_dialogue_map(entries, source)
        self.assertEqual([True, False, True], [row["spoken"] for row in mapped["entries"]])
        self.assertEqual([], mapped["narration_changes"])

    def test_relative_clause_after_the_subject_does_not_reject_the_tag(self):
        cases = (
            ("—Olor no, sino peste de ellos —replicó un viejo ladino que montaba "
             "el burro delantero—.",
             "replicó un viejo ladino que montaba el burro delantero"),
            ("—Es de mi madre —dijo Calpena mirando el papel que la condesa de "
             "Luchana puso ante sus ojos.",
             "dijo Calpena mirando el papel que la condesa de Luchana puso ante sus ojos."),
            ("—Los que hemos visto la subida de Banderas —indicó don Fernando— "
             "estamos curados de asombro.",
             "indicó don Fernando"),
        )
        for line, expected_tag in cases:
            with self.subTest(line=line):
                ambiguous, parts = self._parts(line)
                self.assertFalse(ambiguous)
                self.assertIn(("NARRATOR", expected_tag), parts)

    def test_penser_songer_objecter_and_pronominal_clitic_tags(self):
        cases = (
            ("— Pauvre garçon! pensait-elle.",
             [("SPOKEN", "Pauvre garçon!"), ("NARRATOR", "pensait-elle.")]),
            ("— Quelle folie! se disait-il, comme les autres.",
             [("SPOKEN", "Quelle folie!"), ("NARRATOR", "se disait-il,"),
              ("SPOKEN", "comme les autres.")]),
            ("— Comment vais-je signer, maintenant? se dit-il.",
             [("SPOKEN", "Comment vais-je signer, maintenant?"),
              ("NARRATOR", "se dit-il.")]),
            ("— Cependant…, objectait madame Bovary.",
             [("SPOKEN", "Cependant…,"), ("NARRATOR", "objectait madame Bovary.")]),
            ("— On dit pourtant qu'il a des moyens, objecta l'hôtesse.",
             [("SPOKEN", "On dit pourtant qu'il a des moyens,"),
              ("NARRATOR", "objecta l'hôtesse.")]),
            ("— Ah! non, ici, pensa-t-elle, je serai bien.",
             [("SPOKEN", "Ah! non, ici,"), ("NARRATOR", "pensa-t-elle,"),
              ("SPOKEN", "je serai bien.")]),
        )
        for line, expected in cases:
            with self.subTest(line=line):
                ambiguous, parts = self._parts(line)
                self.assertFalse(ambiguous)
                self.assertEqual(expected, parts)

    def test_dit_on_and_dizque_are_idioms_not_tags(self):
        for line in ("— Rien, dit-on.", "— Nada, dizque.",
                     "— Ça lui a passé, dit-on."):
            with self.subTest(line=line):
                ambiguous, parts = self._parts(line)
                self.assertFalse(ambiguous)
                self.assertEqual([("SPOKEN", line[2:].strip())], parts)

    def test_dit_on_exclusion_is_shared_with_the_evidence_scan(self):
        """One predicate decides "tabled tag token" for both scans.

        `dit-on` is never the split point, even when a real tag shares the
        clause; the line is then routed whole instead of splitting at the
        idiom (#2390 review 3 finding 6).
        """
        ambiguous, parts = self._parts("— Rien, dit-on et dit-elle.")
        self.assertTrue(ambiguous)
        self.assertEqual([("SPOKEN", "Rien, dit-on et dit-elle.")], parts)
        self.assertNotIn("NARRATOR", [kind for kind, _text in parts])
        # A comma after the idiom still lets the real tag be found.
        ambiguous, parts = self._parts("— Rien, dit-on, dit-elle.")
        self.assertFalse(ambiguous)
        self.assertEqual(
            [("SPOKEN", "Rien, dit-on,"), ("NARRATOR", "dit-elle.")], parts)

    def test_spanish_pense_participle_is_speech_not_a_tag(self):
        """The tabled Spanish 1sg `pensé` must not become a confident tag.

        Bare French participles (`pensé`, `songé`) are not tags either
        (#2390 review 3 finding 1).
        """
        for line in (
            "— No, pensé, es tarde.",
            "— Buena persona, pensé, y me fui.",
            "— Buena persona, pensé para mí.",
        ):
            with self.subTest(line=line):
                ambiguous, parts = self._parts(line)
                self.assertFalse(ambiguous)
                self.assertEqual([("SPOKEN", line[2:].strip())], parts)
        # The French past simple is still a tag, including the inverted form.
        ambiguous, parts = self._parts("— Oui, pensa-t-elle.")
        self.assertFalse(ambiguous)
        self.assertEqual(
            [("SPOKEN", "Oui,"), ("NARRATOR", "pensa-t-elle.")], parts)

    def test_whole_line_reporting_verbs_from_the_measured_books(self):
        """`faisait`, `fit`, `concéda`, `repartit` are tags (#2390 finding 2)."""
        cases = (
            ("— Oh! c'est vrai! faisait l'autre en caressant sa mâchoire, "
             "avec un air de dédain mêlé de satisfaction.",
             "faisait l'autre en caressant sa mâchoire,"),
            ("— C'est vrai! c'est vrai! concéda le bonhomme en se rasseyant "
             "sur sa chaise.",
             "concéda le bonhomme en se rasseyant sur sa chaise."),
            ("— Non, repartit-il.", "repartit-il."),
            ("— Bon, fit-elle.", "fit-elle."),
            ("— Non, concédait-il.", "concédait-il."),
        )
        for line, expected_tag in cases:
            with self.subTest(line=line):
                ambiguous, parts = self._parts(line)
                self.assertFalse(ambiguous)
                self.assertIn(("NARRATOR", expected_tag), parts)

    def test_spanish_compound_tags_need_a_subject_shape(self):
        """`ha dicho Ana` is a tag; `ha dicho:` inside speech is not.

        (#2390 review 3 finding 5.)
        """
        for line, expected_tag in (
            ("— Sí, ha dicho Ana.", "ha dicho Ana."),
            ("— Sí, había dicho Ana.", "había dicho Ana."),
            ("— Sí, habían contestado ellas.", "habían contestado ellas."),
        ):
            with self.subTest(line=line):
                ambiguous, parts = self._parts(line)
                self.assertFalse(ambiguous)
                self.assertEqual(
                    [("SPOKEN", line[2:].split(",")[0] + ","),
                     ("NARRATOR", expected_tag)], parts)
        for line in (
            "— Me ha dicho que vengas.",
            "— Sí, ha dicho que viene.",
            "— Sí, lo ha dicho.",
        ):
            with self.subTest(line=line):
                ambiguous, parts = self._parts(line)
                self.assertEqual([("SPOKEN", line[2:].strip())], parts)
        # The measured Vergara shape: a colon announces reported speech.
        ambiguous, parts = self._parts(
            "— El señor Arias, ha dicho: «Señor, los brutos llevarán a "
            "Vuestra Majestad a Madrid».")
        self.assertNotIn("NARRATOR", [kind for kind, _text in parts])

    def test_object_complements_are_speech_not_subjects(self):
        """A tag names a subject; `ha dicho la verdad` names an object.

        The compound shape has to pass the same subject gate as a simple verb
        (#2390 review 4 finding 2). A determiner + object noun (`la verdad`,
        `una mentira`), a bare object (`eso`, `esto`, `cosas`) and the French
        equivalents (`cela`, `ça`, `ceci`) are speech, so the line is routed
        whole instead of confidently splitting at a non-tag. The real tag
        `ha dicho Ana` still splits.
        """
        for line in (
            "— Sí, ha dicho la verdad.",
            "— Sí, ha dicho eso.",
            "— Sí, ha dicho esto.",
            "— Sí, ha dicho cosas.",
            "— Sí, ha dicho una mentira.",
            "— Sí, dijo la verdad.",
            "— Sí, había contestado la verdad.",
            "— Sí, han respondido eso.",
        ):
            with self.subTest(line=line):
                ambiguous, parts = self._parts(line)
                self.assertTrue(ambiguous)
                self.assertEqual([("SPOKEN", line[2:].strip())], parts)
        ambiguous, parts = self._parts("— Sí, ha dicho Ana.")
        self.assertFalse(ambiguous)
        self.assertEqual(
            [("SPOKEN", "Sí,"), ("NARRATOR", "ha dicho Ana.")], parts)

    def test_plain_verb_clauses_with_an_object_stay_speech(self):
        """`faisait`/`firent` reading a plain clause as a tag is refused.

        The widened table must not table ordinary speech: a third-person
        pronoun + `faisait`/`firent`/`fit` + `cela` is a clause, not a tag
        (#2390 review 4 finding 3). The two measured Flaubert lines still
        split, because their subject is a name.
        """
        for line in (
            "— Oui, il faisait cela pour moi.",
            "— Oui, elle faisait cela souvent.",
            "— Oui, ils firent cela.",
            "— Oui, il fit cela pour moi.",
        ):
            with self.subTest(line=line):
                ambiguous, parts = self._parts(line)
                self.assertTrue(ambiguous)
                self.assertEqual([("SPOKEN", line[2:].strip())], parts)
        ambiguous, parts = self._parts(
            "— Oh! c'est vrai! faisait l'autre en caressant sa mâchoire, "
            "avec un air de dédain mêlé de satisfaction.")
        self.assertFalse(ambiguous)
        self.assertIn(("NARRATOR", "faisait l'autre en caressant sa mâchoire,"),
                      parts)
        # Inverted, so G2 cannot help: the object list is what refuses `cela`.
        ambiguous, parts = self._parts("— Oui, fit cela.")
        self.assertTrue(ambiguous)
        self.assertEqual([("SPOKEN", "Oui, fit cela.")], parts)

    def test_segun_and_a_relative_clause_are_not_subjects(self):
        """`según me dijo` is speech inside the line, not a narrator tag.

        The measured Galdós line kept `según me dijo` in `NARRATOR`, because
        `según` was missing from the pre-verb stopwords and `me` is a clitic
        (#2390 review 4 finding 4).
        """
        ambiguous, parts = self._parts("— Era, según me dijo, amigo.")
        self.assertTrue(ambiguous)
        self.assertEqual([("SPOKEN", "Era, según me dijo, amigo.")], parts)

    def test_subjectless_present_imperatives_are_routed(self):
        """A tabled imperative is not a narrator tag after a comma.

        The Spanish `tú` imperative and the French `tu` imperative of an -er
        verb share the 3sg present spelling, so `— Vamos, continúa.` must be
        routed rather than split at `continúa` (#2390 gate 1 G1). A real
        subjectless past-tense tag is still a tag.
        """
        for line in (
            "— Vamos, continúa.",
            "— Anda, contesta la carta.",
            "— Allons, avoue!",
            "— Eh bien, demande!",
            "— Allons, demande-lui pardon.",
        ):
            with self.subTest(routed=line):
                ambiguous, parts = self._parts(line)
                self.assertTrue(ambiguous)
                self.assertEqual([("SPOKEN", line[2:].strip())], parts)
        ambiguous, parts = self._parts("— Vamos, dijo.")
        self.assertFalse(ambiguous)
        self.assertEqual([("SPOKEN", "Vamos,"), ("NARRATOR", "dijo.")], parts)
        # A present -re/-ir form is not an imperative, so a real inverted tag
        # with a determiner subject still splits.
        ambiguous, parts = self._parts("— Oui, dit le pharmacien.")
        self.assertFalse(ambiguous)
        self.assertEqual(
            [("SPOKEN", "Oui,"), ("NARRATOR", "dit le pharmacien.")], parts)
        # A name after the verb is a subject, so the imperative reading does
        # not apply (#2390 gate 2 T-1).
        for line, expected in (
            ("— Bien, continúa Ana.", [("SPOKEN", "Bien,"),
                                       ("NARRATOR", "continúa Ana.")]),
            ("— Oui, ajoute Emma.", [("SPOKEN", "Oui,"),
                                     ("NARRATOR", "ajoute Emma.")]),
        ):
            with self.subTest(split=line):
                ambiguous, parts = self._parts(line)
                self.assertFalse(ambiguous)
                self.assertEqual(expected, parts)

    def test_every_imperative_present_form_is_routed_subjectless(self):
        """The set itself is pinned, not just three sample forms.

        A table-driven line for every member kills the mutants that drop a
        single entry (`explique`, `pregunta`) from the set
        (#2390 gate 2 T-1).
        """
        for form in sorted(dialogue_spans._DASH_PRESENT_IMPERATIVE):
            line = f"— Allons, {form}."
            with self.subTest(form=form):
                ambiguous, parts = self._parts(line)
                self.assertTrue(ambiguous)
                self.assertEqual([("SPOKEN", line[2:].strip())], parts)

    def test_the_imperative_present_set_covers_every_french_er_form(self):
        """A French -er 3sg present is its own `tu` imperative.

        Every such form in the one table belongs in the set, so leaving one
        out is a slip rather than a trade; `demande` was the one omission
        (#2390 gate 2 G1-a).
        """
        forms = dialogue_spans._DASH_REPORTING_VERBS.split("|")
        french = forms[forms.index("dit"):]
        expected = {
            form for form in french
            if form.endswith("e") and not form.endswith(("ait", "aient"))
        }
        self.assertLessEqual(expected, dialogue_spans._DASH_PRESENT_IMPERATIVE)

    def test_a_subjectless_french_tag_at_the_end_is_speech(self):
        """A French incise always carries an inverted subject.

        `— …, disait:` has no subject after the verb, so it is the character
        speaking, not a tag (#2390 gate 2 B1). `disait-il`, `dit Emma` and
        `s'écria-t-elle` still carry their subjects and still split.
        """
        for line in (
            "— Pourtant l'autre, celui d'hier, disait:",
            "— Mais celui qui est venu, disait:",
            "— Et l'autre, ce matin, répondait.",
        ):
            with self.subTest(routed=line):
                ambiguous, parts = self._parts(line)
                self.assertTrue(ambiguous)
                self.assertEqual([("SPOKEN", line[2:].strip())], parts)
        for line, expected in (
            ("— Oui, dit-il.", [("SPOKEN", "Oui,"),
                                ("NARRATOR", "dit-il.")]),
            ("— Allons, disait-elle.", [("SPOKEN", "Allons,"),
                                        ("NARRATOR", "disait-elle.")]),
            ("— Ah! s'écria-t-elle.", [("SPOKEN", "Ah!"),
                                       ("NARRATOR", "s'écria-t-elle.")]),
        ):
            with self.subTest(split=line):
                ambiguous, parts = self._parts(line)
                self.assertFalse(ambiguous)
                self.assertEqual(expected, parts)
        # These four forms are also Spanish 3sg present tags, so a subjectless
        # one is a tag, not French-only speech; a later tag on the same line
        # must not turn the real tag into a confident `SPOKEN` label
        # (#2390 gate 3 N-1).
        for line, verb, expected in (
            ("— No es verdad —protesta—, pero ya lo sabes —dice Ana.",
             "protesta",
             [("SPOKEN", "No es verdad"), ("NARRATOR", "protesta"),
              ("SPOKEN", "pero ya lo sabes"), ("NARRATOR", "dice Ana.")]),
            ("— ¡Qué horror! —exclama—. ¡Fuera de aquí! —grita Ana.",
             "exclama",
             [("SPOKEN", "¡Qué horror!"), ("NARRATOR", "exclama"),
              ("SPOKEN", "¡Fuera de aquí!"), ("NARRATOR", "grita Ana.")]),
            ("— Basta —murmura—. Vete, responde Ana.",
             "murmura",
             [("SPOKEN", "Basta"), ("NARRATOR", "murmura"),
              ("SPOKEN", "Vete,"), ("NARRATOR", "responde Ana.")]),
            ("— Ya basta —insiste—. No me hagas repetirlo —añade.",
             "insiste",
             [("SPOKEN", "Ya basta"), ("NARRATOR", "insiste"),
              ("SPOKEN", "No me hagas repetirlo"), ("NARRATOR", "añade.")]),
        ):
            with self.subTest(spanish_present_tag=line):
                ambiguous, parts = self._parts(line)
                self.assertFalse(ambiguous)
                self.assertIn(("NARRATOR", verb), parts)
                self.assertEqual(expected, parts)

    def test_a_french_incise_stays_routed_when_a_later_tag_splits(self):
        """#2442: a later tag vouches for its own clause, not for the incise.

        `— Je viens —disait—, mais attends.` is routed because the subjectless
        French-only `disait` may be a dropped-subject incise. A later
        `dit Emma` on the same line used to make the whole line confident, so
        the route was lost. The line stays routed; the parts are unchanged,
        so the source map keeps `disait` inside the speech as before.
        """
        for line, expected in (
            ("— Je viens —disait—, mais attends.",
             [("SPOKEN", "Je viens —disait—, mais attends.")]),
            ("— Je viens —disait—, mais attends, dit Emma.",
             [("SPOKEN", "Je viens —disait—, mais attends,"),
              ("NARRATOR", "dit Emma.")]),
            ("— Je viens, disait, mais attends, dit Emma.",
             [("SPOKEN", "Je viens, disait, mais attends,"),
              ("NARRATOR", "dit Emma.")]),
            ("— Je viens —disait—, mais attends —dit Emma—. Va.",
             [("SPOKEN", "Je viens —disait—, mais attends"),
              ("NARRATOR", "dit Emma"), ("SPOKEN", "Va.")]),
        ):
            with self.subTest(routed=line):
                ambiguous, parts = self._parts(line)
                self.assertIs(True, ambiguous)
                self.assertEqual(expected, parts)
        # The quote gate stops vouching at the incise's dash, so a model that
        # splits `disait` out is not refused there.
        line = "— Je viens —disait—, mais attends, dit Emma."
        book = "\n".join(["— Oui, dit-il."] * 5 + [line])
        self.assertEqual(
            ["—disait—, mais attends, dit Emma."],
            [book[a:b].strip() for a, b in
             dialogue_spans.dash_line_unverified_ranges(book, "dash_lines")])
        # Controls: a speech-only break that is not a French-only incise (a
        # Spanish or French imperative, a plain interior dash) still lets the
        # later tag make the line confident, as on main.
        for line, expected in (
            ("— Sí, contesta, dijo Ana.",
             [("SPOKEN", "Sí, contesta,"), ("NARRATOR", "dijo Ana.")]),
            ("— Allons! avoue, dit Emma.",
             [("SPOKEN", "Allons! avoue,"), ("NARRATOR", "dit Emma.")]),
            ("— Wait — I forgot, said John.",
             [("SPOKEN", "Wait — I forgot,"), ("NARRATOR", "said John.")]),
        ):
            with self.subTest(confident=line):
                ambiguous, parts = self._parts(line)
                self.assertIs(False, ambiguous)
                self.assertEqual(expected, parts)

    def test_a_shared_verb_subjectless_incise_still_splits_as_a_tag(self):
        """#2442 item 1: owner decision of 2026-12-11, keep today's verdict.

        `murmura` is a French past form and a Spanish present form. A
        subjectless incise with a shared verb therefore splits as a confident
        tag, exactly as a Spanish `—murmuró.` does. Routing it would need a
        language signal for the line, or would cost confident Spanish tags.
        The owner chose to keep this behaviour. A French-only verb in the same
        place is still routed, as before.
        """
        for line, expected in (
            ("— Mais celui d'hier —murmura.",
             [("SPOKEN", "Mais celui d'hier"), ("NARRATOR", "murmura.")]),
            ("— Pero el de ayer —murmuró.",
             [("SPOKEN", "Pero el de ayer"), ("NARRATOR", "murmuró.")]),
        ):
            with self.subTest(split=line):
                ambiguous, parts = self._parts(line)
                self.assertIs(False, ambiguous)
                self.assertEqual(expected, parts)
        ambiguous, parts = self._parts("— Mais celui d'hier —disait.")
        self.assertIs(True, ambiguous)
        self.assertEqual([("SPOKEN", "Mais celui d'hier —disait.")], parts)

    def test_imperatives_after_speech_punctuation_are_still_imperatives(self):
        """`!`/`?`/`…` introduce the same subjectless imperative as a comma.

        G1 is not comma-only: 19th-century French writes a lower-case verb
        after `!` routinely, and that verb is still the character's command
        (#2390 gate 2 G1-c).
        """
        for line in (
            "— Allons! avoue.",
            "— Voyons! explique-toi.",
            "— Ah! répète-le.",
            "— ¡Vamos! contesta.",
            "— Eh bien… explique.",
            # A Spanish form is not French-only, so B1 cannot route it: the
            # ellipsis introducer itself must do the work (#2390 gate 3 T-2).
            "— Bueno… contesta.",
            "— Bueno... contesta.",
        ):
            with self.subTest(routed=line):
                ambiguous, parts = self._parts(line)
                self.assertTrue(ambiguous)
                self.assertEqual([("SPOKEN", line[2:].strip())], parts)

    def test_a_preposition_after_an_imperative_opens_an_object(self):
        """`pregunta a Ana` names the person addressed, not a tag subject.

        A window that starts with a preposition has no subject, so the
        imperative reading applies (#2390 gate 2 G1-b). A name directly
        after the verb is still a subject and still splits.
        """
        for line in (
            "— Anda, pregunta a Ana.",
            "— Allons, explique à Emma.",
            "— Allons, avoue à Charles!",
            "— Venga, pregunta por Juan.",
            "— Anda, explica a Pedro lo que pasó.",
            "— Anda, pregunta por él.",
        ):
            with self.subTest(routed=line):
                ambiguous, parts = self._parts(line)
                self.assertTrue(ambiguous)
                self.assertEqual([("SPOKEN", line[2:].strip())], parts)
        for line, expected in (
            ("— Bien, continúa Ana.", [("SPOKEN", "Bien,"),
                                       ("NARRATOR", "continúa Ana.")]),
            ("— Oui, répète-t-il.", [("SPOKEN", "Oui,"),
                                     ("NARRATOR", "répète-t-il.")]),
        ):
            with self.subTest(split=line):
                ambiguous, parts = self._parts(line)
                self.assertFalse(ambiguous)
                self.assertEqual(expected, parts)

    def test_a_clitic_before_the_imperative_does_not_hide_it(self):
        """A pro-drop imperative keeps its reading behind an object clitic.

        G1 requires an empty pre-verb window; a clitic alone is still no
        subject (#2390 gate 2 G1-d). A clitic before an inverted tag still
        splits.
        """
        for line in (
            "— Sí, le pregunta la hora.",
            "— Sí, les explica la lección.",
            "— Sí, le repite la pregunta.",
            "— Oui, lui explique la leçon.",
        ):
            with self.subTest(routed=line):
                ambiguous, parts = self._parts(line)
                self.assertTrue(ambiguous)
                self.assertEqual([("SPOKEN", line[2:].strip())], parts)
        for line in ("— Oui, lui dit-il.", "— Sí, me dijo Ana."):
            with self.subTest(split=line):
                ambiguous, parts = self._parts(line)
                self.assertFalse(ambiguous)
                self.assertTrue(any(kind == "NARRATOR" for kind, _ in parts))

    def test_past_tense_collisions_route_only_when_nothing_follows(self):
        """The five French -er forms that are also passés simples.

        With nothing after the verb they are the character's command
        (`— Venga, observa.`); a word after them keeps the real tag
        (`observa le clerc`) (#2390 gate 2 G1-a).
        """
        for line in (
            "— Venga, observa.",
            "— Anda, protesta.",
            "— Vamos, declara.",
            "— Vamos, exclama.",
        ):
            with self.subTest(routed=line):
                ambiguous, parts = self._parts(line)
                self.assertTrue(ambiguous)
                self.assertEqual([("SPOKEN", line[2:].strip())], parts)
        for line, expected in (
            ("— En effet, observa le clerc.",
             [("SPOKEN", "En effet,"), ("NARRATOR", "observa le clerc.")]),
            ("— Sí, observa Ana.",
             [("SPOKEN", "Sí,"), ("NARRATOR", "observa Ana.")]),
            ("— Venga, observa el cielo.",
             [("SPOKEN", "Venga,"), ("NARRATOR", "observa el cielo.")]),
        ):
            with self.subTest(split=line):
                ambiguous, parts = self._parts(line)
                self.assertFalse(ambiguous)
                self.assertEqual(expected, parts)

    def test_a_subject_and_object_pronoun_before_the_verb_is_a_clause(self):
        """The object is before the verb, where G2's tail test cannot see it.

        `— Non, il le dit.` is speech, not a tag (#2390 gate 2 G2-a). A
        subject with nothing after it (`— Yes, he said.`) and a clitic before
        an inverted tag (`— Oui, lui dit-il.`) still split.
        """
        for line in (
            "— Non, il le dit.",
            "— Oui, elle le demande.",
            "— Oui, Dieu le dit.",
        ):
            with self.subTest(routed=line):
                ambiguous, parts = self._parts(line)
                self.assertTrue(ambiguous)
                self.assertEqual([("SPOKEN", line[2:].strip())], parts)
        for line, expected in (
            ("— Yes, he said.", [("SPOKEN", "Yes,"),
                                 ("NARRATOR", "he said.")]),
            ("— Oui, lui dit-il.", [("SPOKEN", "Oui,"),
                                    ("NARRATOR", "lui dit-il.")]),
        ):
            with self.subTest(split=line):
                ambiguous, parts = self._parts(line)
                self.assertFalse(ambiguous)
                self.assertEqual(expected, parts)

    def test_the_imperative_present_set_is_a_subset_of_the_tag_table(self):
        """The G1 classification must not drift from the one verb table.

        `_DASH_PRESENT_IMPERATIVE` is a property of a subset of the tabled
        forms, not a second verb list; a form removed from the table must not
        linger here.
        """
        table = set(dialogue_spans._DASH_REPORTING_VERBS.split("|"))
        self.assertLessEqual(dialogue_spans._DASH_PRESENT_IMPERATIVE, table)
        # The French-only set is derived from the one table and must exclude
        # every form that is also a Spanish present tag: `exclama`,
        # `insiste`, `murmura` and `protesta` occur in both halves, and
        # treating them as French-only made a later tag leave them in
        # `SPOKEN` (#2390 gate 3 N-1).
        forms = dialogue_spans._DASH_REPORTING_VERBS.split("|")
        spanish = set(forms[:forms.index("dit")])
        self.assertFalse(spanish & dialogue_spans._DASH_FRENCH_ONLY_VERBS)
        self.assertLessEqual(dialogue_spans._DASH_FRENCH_ONLY_VERBS, table)

    def test_a_real_subject_with_words_after_the_verb_is_routed(self):
        """Subject + tabled verb + object is a clause, not a tag.

        A tag with a real subject before the verb has nothing after it but
        adverbs; any word here is an object, so the line is routed
        (#2390 gate 1 G2). The inverted halves still split.
        """
        for line in (
            "— Oui, il disait des bêtises.",
            "— Sí, Ana contestó la carta.",
            "— Yes, he called the police.",
        ):
            with self.subTest(routed=line):
                ambiguous, parts = self._parts(line)
                self.assertTrue(ambiguous)
                self.assertEqual([("SPOKEN", line[2:].strip())], parts)
        for line, expected in (
            ("— Oui, dit-il.", [("SPOKEN", "Oui,"),
                                ("NARRATOR", "dit-il.")]),
            ("— Sí —dijo Ana—.", [("SPOKEN", "Sí"),
                                  ("NARRATOR", "dijo Ana")]),
        ):
            with self.subTest(split=line):
                ambiguous, parts = self._parts(line)
                self.assertFalse(ambiguous)
                self.assertEqual(expected, parts)

    def test_a_bare_infinitive_is_not_a_reporting_verb(self):
        """`seguir` was a table slip: `seguir adelante` is a subject.

        (#2390 gate 1 G3.)
        """
        for line in (
            "— Bueno, seguir adelante es lo mejor.",
            "— Ahora, seguir es inútil.",
        ):
            with self.subTest(line=line):
                ambiguous, parts = self._parts(line)
                self.assertFalse(ambiguous)
                self.assertEqual([("SPOKEN", line[2:].strip())], parts)

    def test_speech_punctuation_introducer_requires_a_lower_case_verb(self):
        """`!`/`?`/`…` before an upper-case word starts a new sentence.

        Without the lower-case rule these confident splits appear
        (#2390 gate 1 N-a).
        """
        for line in (
            "— Arrête! Demande-lui pardon.",
            "— Ah! Répète-le.",
            "— Assez! Explique-toi.",
        ):
            with self.subTest(line=line):
                ambiguous, parts = self._parts(line)
                self.assertFalse(ambiguous)
                self.assertEqual([("SPOKEN", line[2:].strip())], parts)

    def test_a_later_evidenced_tag_is_not_swallowed_by_an_unverified_range(self):
        """The unverified range stops at the next evidenced split.

        (#2390 review 3 finding 4.)
        """
        line = (
            "— Donc, reprit celle-ci faisant une révérence, si ce n'était pas "
            "trop vous demander..., — elle salua encore une fois, — quand "
            "vous voudrez, — et son regard suppliait, — un cruchon "
            "d'eau-de-vie, dit-elle enfin, et j'en frotterai les pieds de "
            "votre petite, qui les a tendres comme la langue.")
        ambiguous, parts = self._parts(line)
        self.assertTrue(ambiguous)
        self.assertIn(("NARRATOR", "dit-elle enfin,"), parts)
        tails = [line[a:b].strip() for a, b in
                 dialogue_spans.dash_line_unverified_tails(line)]
        self.assertTrue(tails)
        self.assertFalse(any("dit-elle" in tail for tail in tails))
        source = line + "\n" + "\n".join(f"— Turn {i}." for i in range(5))
        entries = []
        speaker = 0
        for kind, a, b in dialogue_spans.split_dash_line(line, 1, len(line))[0]:
            text = line[a:b].strip()
            if not text:
                continue
            if kind == "SPOKEN":
                speaker += 1
                entries.append({"speaker": f"CHAR{speaker}", "text": text})
            else:
                entries.append({"speaker": "NARRATOR", "text": text})
        mapped = apply_dialogue_map(entries, source)["entries"]
        tag = next(row for row in mapped if row["text"].startswith("dit-elle"))
        self.assertEqual("NARRATOR", tag["speaker"])
        self.assertIs(False, tag["spoken"])
        self.assertNotIn("dialogue_ambiguity", tag)


    def test_first_person_reporting_forms_stay_speech_in_the_comma_path(self):
        # `dije` is absent from the table; `decíamos` is tabled and is still
        # refused by the first-person guard, so the rule has one test that
        # actually reaches the guard (#2390 review 6).
        for line in ("— No, dije, es tarde.", "— Pues, decíamos, no es tarde."):
            with self.subTest(line=line):
                _ambiguous, parts = self._parts(line)
                self.assertEqual(["SPOKEN"], [kind for kind, _text in parts])

    def test_introducer_tags_need_a_lower_case_verb_behind_at_most_one_clitic(self):
        self.assertEqual(
            [("SPOKEN", "Vraiment! Marie s'écria.")],
            self._parts("— Vraiment! Marie s'écria.")[1],
        )
        # A capitalised name after speech punctuation is a new sentence, not a
        # tag: without the introducer gate `Anna demanda` would split away.
        ambiguous, parts = self._parts("— Vraiment! Anna demanda une explication.")
        self.assertFalse(ambiguous)
        self.assertEqual([("SPOKEN", "Vraiment! Anna demanda une explication.")], parts)
        for line, expected in (
            ("— Vraiment! s'écria-t-il.",
             [("SPOKEN", "Vraiment!"), ("NARRATOR", "s'écria-t-il.")]),
            ("— Quelle folie! se disait-il.",
             [("SPOKEN", "Quelle folie!"), ("NARRATOR", "se disait-il.")]),
        ):
            with self.subTest(line=line):
                ambiguous, parts = self._parts(line)
                self.assertFalse(ambiguous)
                self.assertEqual(expected, parts)

    def test_leading_indented_dash_line_is_dialogue(self):
        line = "  —Hola —dijo Ana—. Vamos."
        self.assertEqual(
            ["Hola", "Vamos."],
            [line[a:b] for a, b in spoken_spans(line, "dash_lines")],
        )

    def test_ascii_double_hyphen_dash_lines_detect_split_and_map(self):
        """#2395: ASCII `--` lines use the same dash-dialogue rule as `—`/`–`."""
        repro = "-- Hola --dijo Ana--. Vamos.\n" * 20
        self.assertEqual("dash_lines", detect_convention(repro))
        self.assertEqual(
            ["Hola", "Vamos."] * 20,
            [repro[a:b] for a, b in spoken_spans(repro, "dash_lines")],
        )
        cases = [
            ("-- Hola --dijo Ana--. Vamos.",
             [("SPOKEN", "Hola"), ("NARRATOR", "dijo Ana"), ("SPOKEN", "Vamos.")], False),
            ("--Hola --dijo Ana--. Vamos.",
             [("SPOKEN", "Hola"), ("NARRATOR", "dijo Ana"), ("SPOKEN", "Vamos.")], False),
            ("  -- Hola --dijo Ana--. Vamos.",
             [("SPOKEN", "Hola"), ("NARRATOR", "dijo Ana"), ("SPOKEN", "Vamos.")], False),
            ("-- Oui, répondit-il.",
             [("SPOKEN", "Oui,"), ("NARRATOR", "répondit-il.")], False),
            ("-- ¿Quién? --preguntó Ana.",
             [("SPOKEN", "¿Quién?"), ("NARRATOR", "preguntó Ana.")], False),
            ("-- Sí, --dijo Ana--. Vamos.",
             [("SPOKEN", "Sí,"), ("NARRATOR", "dijo Ana"), ("SPOKEN", "Vamos.")], False),
            ("-- Non, dit-elle. -- Jamais.",
             [("SPOKEN", "Non,"), ("NARRATOR", "dit-elle."), ("SPOKEN", "Jamais.")], False),
            ("-- I was going to--",
             [("SPOKEN", "I was going to--")], False),
            ("-- Wait -- I forgot the keys.",
             [("SPOKEN", "Wait -- I forgot the keys.")], True),
            ("-- The train--late again--finally came.",
             [("SPOKEN", "The train--late again--finally came.")], True),
            ("--Hola --dijo Ana-- y el tren --tarde otra vez-- llegó.",
             [("SPOKEN", "Hola"), ("NARRATOR", "dijo Ana"),
              ("SPOKEN", "y el tren --tarde otra vez-- llegó.")], True),
            ("-- Partez! dit Emma. C'est se moquer.",
             [("SPOKEN", "Partez!"), ("NARRATOR", "dit Emma. C'est se moquer.")], True),
        ]
        for line, expected_parts, expected_ambiguous in cases:
            with self.subTest(line=line):
                match = dialogue_spans.DASH_LINE.match(line)
                self.assertIsNotNone(match)
                parts, ambiguous = dialogue_spans.split_dash_line(
                    line, match.start(1), match.end(1))
                self.assertEqual(expected_ambiguous, ambiguous)
                self.assertEqual(
                    expected_parts,
                    [(kind, line[a:b].strip()) for kind, a, b in parts],
                )
                self.assertEqual(
                    [text for kind, text in expected_parts if kind == "SPOKEN"],
                    [line[a:b] for a, b in spoken_spans(
                        line, "dash_lines", weak_dash=True)],
                )
        # Source map voices the tag as NARRATOR and keeps speech spoken.
        line = "-- Hola --dijo Ana--. Vamos."
        source = line + "\n" + "\n".join(f"-- Turn number {i} here?" for i in range(5))
        entries = [
            {"speaker": "ANA", "text": "Hola"},
            {"speaker": "ANA", "text": "dijo Ana"},
            {"speaker": "ANA", "text": "Vamos."},
        ]
        mapped = apply_dialogue_map(entries, source)
        self.assertEqual("dash_lines", mapped["convention"])
        self.assertEqual([True, False, True], [row["spoken"] for row in mapped["entries"]])
        self.assertEqual("NARRATOR", mapped["entries"][1]["speaker"])
        # Secondary speech in a paired-quote book is narration, as on main:
        # the weak `--` form never certifies without the book's convention.
        mixed = "“Line.”\n" * 5 + "-- Oui, répondit-il."
        self.assertEqual([], get_other_speech_spans(mixed, "paired_quotes"))
        interior = "They arrived. -- No, -- Anna said."
        self.assertEqual(
            ["No,"],
            [interior[a:b] for a, b in dialogue_spans.get_interior_dash_ambiguities(
                interior, "dash_lines")],
        )
        # Degenerate lines stay valid.
        for edge in ("--   ", "-- --dijo Ana.", "--Hola --dijo Ana--."):
            with self.subTest(edge=edge):
                spans = spoken_spans(edge, "dash_lines")
                self.assertIs(True, validate_spoken_spans(spans, edge))

    def test_ascii_double_hyphen_negative_controls_stay_narration(self):
        """#2395: prose `--`, `word--word`, `---` rules, and `- ` bullets are not dash lines."""
        for narration in (
            "The train -- late again -- finally came.",
            "He paused--then walked away.",
            "He paused -- then left.",
            "---\n----\n--- Chapter 2 ---",
            "- First item\n- Second item\n- Third item\n- Fourth item\n- Fifth item",
        ):
            with self.subTest(narration=narration):
                self.assertEqual([], spoken_spans(narration, "dash_lines"))
                self.assertIsNone(detect_convention(narration))
        paired = 'She sighed. "The train -- late again -- finally came." "Yes, he replied."'
        self.assertEqual(
            ["The train -- late again -- finally came.", "Yes, he replied."],
            [paired[a:b] for a, b in spoken_spans(paired, "paired_quotes")],
        )

    def test_weak_attribution_lines_are_narration_and_strong_lines_match_main(self):
        """#2447 gate 2 blocker 1: the attribution exclusion is `--`-only.

        A weak `--Author Name` line in a paired-quote book is narration, as on
        main. `—`/`–` lines behave exactly as main in every context, so the
        same epigraph in those forms keeps main's `other_convention` route.
        """
        book = ('"Line one."\n\n"Line two."\n\n"Line three."\n\n'
                '"Line four."\n\n"Line five."\n\n'
                '"Some other quoted line."\n\n'
                '--Author Name\n')
        self.assertEqual("paired_quotes", detect_convention(book))
        self.assertEqual([], get_other_speech_spans(book, "paired_quotes"))
        mapped = apply_dialogue_map(
            [{"speaker": "ALICE", "text": "Author Name"}], book)
        row = mapped["entries"][0]
        self.assertEqual("NARRATOR", row["speaker"])
        self.assertIs(False, row["spoken"])
        self.assertNotIn("dialogue_ambiguity", row)
        self.assertEqual(1, len(mapped["narration_changes"]))
        self.assertEqual(0, mapped["ambiguous"])
        for mark in ("—", "–"):
            strong = book[:-len("--Author Name\n")] + f"{mark}Author Name\n"
            with self.subTest(mark=mark):
                self.assertEqual("paired_quotes", detect_convention(strong))
                self.assertEqual(
                    ["Author Name"],
                    [strong[a:b] for a, b in
                     get_other_speech_spans(strong, "paired_quotes")])
                row = apply_dialogue_map(
                    [{"speaker": "ALICE", "text": "Author Name"}], strong
                )["entries"][0]
                # main routes the strong form instead of labelling it.
                self.assertEqual("ALICE", row["speaker"])
                self.assertEqual("other_convention", row["dialogue_ambiguity"])
                self.assertEqual(1,
                                 sum(1 for entry in apply_dialogue_map(
                                     [{"speaker": "ALICE", "text": "Author Name"}],
                                     strong)["entries"]
                                     if entry.get("dialogue_ambiguity")))
        for line, expected in (
            ("--Author Name", True),
            ("--GERTRUDE STEIN _in conversation_", True),
            ("--_Ecclesiastes_", True),
            ("--F. Scott Fitzgerald", True),
            ("--de la Cruz", True),
            ("--A", True),
            # The 1-5 word ceiling, both sides: a sixth capitalised word is
            # speech, five name words (particles allowed) are attribution.
            # Deleting the ceiling mutation must fail here (#2395 review 2
            # low 2).
            ("--A B C D E F", False),
            ("--Juan de la Cruz Garcia", True),
            ("--Author Name.", False),
            ("--I was going to--", False),
            ("-- Wait -- I forgot the keys.", False),
            ("— Hola --dijo Ana--. Vamos.", False),
            ("-- Hello there", False),
            ("-- the author", False),
        ):
            with self.subTest(line=line):
                match = dialogue_spans.DASH_LINE.match(line)
                self.assertIsNotNone(match)
                self.assertEqual(expected,
                                 dialogue_spans.is_dash_attribution(match.group(1)))

    def test_quote_dense_dash_book_vocative_routes_like_main(self):
        """#2447 gate 2 blocker 1: quote-dense dash text routes the vocative.

        With paired quotes outnumbering the dash lines, main reads `— Mamo`
        (`— Мама`, `— Maman`, `— Mamá`) as speech marked another way:
        `other_convention`, ambiguous 1, no narration change. The head that
        excluded attribution-shaped strong lines instead gave a confident
        NARRATOR; this pins main's safe route in all four languages.
        """
        for dialogue, narration, vocative, text in (
            ("— Dzień dobry %d — powiedziała.\n",
             "Pomyślał: „Wrócę %d”. Słowo „jutro” i „Lalka” leżały na stole.\n",
             "— Mamo", "Mamo"),
            ("— Добрый день %d — сказала она.\n",
             "Он подумал: «Вернусь %d». Слово «завтра» и «Лалка» лежали.\n",
             "— Мама", "Мама"),
            ("— Bonjour %d — dit-elle.\n",
             "Il pensa: «Je reviendrai %d». Le mot «demain» et «Figaro» étaient là.\n",
             "— Maman", "Maman"),
            ("— Buenos días %d — dijo ella.\n",
             "Pensó: «Volveré %d». La palabra «mañana» y «Abierto» estaban allí.\n",
             "— Mamá", "Mamá"),
        ):
            with self.subTest(vocative=vocative):
                middle = "".join(dialogue % i + narration % i for i in range(10))
                book = middle + vocative + "\n" + middle
                mapped = apply_dialogue_map(
                    [{"speaker": "ANA", "text": text}], book)
                self.assertEqual("paired_quotes", mapped["convention"])
                row = mapped["entries"][0]
                self.assertEqual("ANA", row["speaker"])
                self.assertEqual("other_convention", row["dialogue_ambiguity"])
                self.assertNotIn("spoken", row)
                self.assertEqual(1, mapped["ambiguous"])
                self.assertEqual([], mapped["narration_changes"])

    def test_unpunctuated_vocatives_inside_a_dash_chunk_stay_spoken(self):
        """#2447 gate 2 blocker 1: an attribution-shaped `—` line is speech.

        Main labels every line below SPOKEN in every context; only the weak
        `--` form has an attribution exclusion (#2447 gate 2). These pin
        parity with main.
        """
        vocatives = ("—Mamá", "— Señor García", "—Maman", "—Мама", "—Ana",
                     "—YES", "—Yes, Sir", "—_Yes_")
        for vocative in vocatives:
            with self.subTest(vocative=vocative):
                chunk = f"— Buenos días, señor.\n{vocative}\n— Buenos días.\n"
                body = vocative.lstrip("— ")
                self.assertEqual(
                    ["Buenos días, señor.", body, "Buenos días."],
                    [chunk[a:b] for a, b in spoken_spans(chunk, "dash_lines")])
                self.assertEqual(
                    [("SPOKEN", "Buenos días, señor."),
                     ("SPOKEN", body),
                     ("SPOKEN", "Buenos días.")],
                    [(row["type"], row["text"]) for row in
                     analyze_outer_quote_regions(chunk)["regions"]])
        # The weak form abstains without a book-level `dash_lines` convention,
        # exactly as main: one `--Mamá` line is not evidence of a convention.
        paired = ('"Line one."\n\n"Line two."\n\n"Line three."\n\n'
                  '"Line four."\n\n"Line five."\n\n"Some other quoted line."\n\n'
                  '--Mamá\n')
        self.assertFalse(
            dialogue_spans._weak_dash_dialogue_established(paired))
        self.assertEqual([], get_other_speech_spans(paired, "paired_quotes"))
        row = apply_dialogue_map(
            [{"speaker": "ALICE", "text": "Mamá"}], paired)["entries"][0]
        self.assertEqual("NARRATOR", row["speaker"])
        self.assertIs(False, row["spoken"])

    def test_dash_convention_survives_a_stray_quoted_title(self):
        """#2447 gate 1 blocker 1: a dash book with one quoted title runs dash
        dialogue, so its unpunctuated vocatives keep main's SPOKEN label.

        Whole-book `apply_dialogue_map` returns main's result in each language:
        the detected convention is `dash_lines`, the vocative keeps its speaker
        and is spoken. Before the fix any quote mark switched the convention
        off and the vocative became a confident NARRATOR.
        """
        for quote, vocative in (
            ("„Pana Tadeusza”", "— Mamo"),
            ("„Известия“", "— Мама"),
            ('"Figaro"', "— Maman"),
            ("“Abierto”", "— Mamá"),
        ):
            with self.subTest(quote=quote, vocative=vocative):
                book = "".join("— Dzień dobry %d — powiedziała.\n" % i
                               for i in range(20))
                book += vocative + "\n"
                book += "".join("— Tak %d.\n" % i for i in range(20))
                book += f"Czytał {quote} przy oknie.\n"
                self.assertEqual("dash_lines", detect_convention(book))
                self.assertFalse(
                    dialogue_spans._weak_dash_dialogue_established(book))
                mapped = apply_dialogue_map(
                    [{"speaker": "ANA", "text": vocative.lstrip("— ")}], book)
                self.assertEqual("dash_lines", mapped["convention"])
                row = mapped["entries"][0]
                self.assertEqual("ANA", row["speaker"])
                self.assertIs(True, row["spoken"])
                self.assertNotIn("dialogue_ambiguity", row)
                self.assertEqual(0, mapped["ambiguous"])
                self.assertEqual([], mapped["narration_changes"])

    def test_ascii_dash_structural_lines_do_not_establish_a_dash_convention(self):
        """#2447 gate 2 blocker 2: no ToC/list/diary/signature/hard-wrap row
        can establish `--` as a book's dialogue.

        Every shape below is `(None, None)` for a chunk and `None` for a whole
        book, exactly main: main never read `--` as dashes. A weak `--` line
        certifies only when the whole book was already detected `dash_lines`;
        a chunk's own shape cannot tell `--Chapter I.` from `--Where are you?`.
        """
        toc = "CONTENTS\n" + "".join(
            "--Chapter %s. The %s.\n" % (roman, name) for roman, name in
            zip("IVXLCDM", ("Beginning", "Storm", "Fire", "Night", "Return",
                            "End")))
        for chunk in (
            toc,
            ("Vanity of vanities, all is vanity.\n--Ecclesiastes\n"
             "The paths of glory lead but to the grave.\n--Thomas Gray\n"
             "The story begins.\n"),
            "Yours very truly,\n--John Smith\n--Mary Smith\n",
            "Respectfully,\n--J. B. Smith, Esq.\n--The Editors.\n",
            "CONTENTS\n--Chapter One\n--Chapter Two\n--Chapter Three\n",
            "Things to bring:\n--Bread.\n--Water.\n--A lamp.\n",
            ("The diary entries follow.\n--1 May. Arrived at the inn.\n"
             "--2 May. Left early.\n"),
            ("--Vanity of vanities, saith the Preacher.\n--_Ecclesiastes_\n"
             "The story begins.\n"),
            ("and I thought of her\n--and wept.\nThe rain fell\n"
             "--the road was gone.\n"),
            ("He said nothing for a long while, and then\n"
             "--I knew it was over.\n"
             "She looked at the sea and remembered\n"
             "--London, the fog, the river.\n"),
            ("They walked on in silence toward the house of\n"
             "--Mr. Brown, who lived there.\n"
             "And the old man watched them from\n"
             "--The Grange, at the top of the hill.\n"),
            # #2447 r5 low 5: real `--` dialogue that is short, or whose first
            # word is a heading word, never counts as evidence. Safe direction
            # (main is `None` too); the PR body states the limit. The six-row
            # diary book also pins the heading/diary branch itself (#2447 r5
            # nit 1): without it the six rows reach the five-line floor and
            # flip the book to `dash_lines`.
            ("The room was quiet for a long while.\n-- Yes.\n-- No.\n"
             "-- Never.\n-- Wait.\n-- Go.\n"),
            ("The room was quiet for a long while.\n"
             "-- Part of me wanted to stay.\n-- Book the room for tonight.\n"
             "-- Act as if nothing happened.\n"
             "-- Chapter and verse, nothing less.\n"
             "-- Index of everything I lost.\n"),
            ("The diary entries follow.\n"
             + "".join("--%d May. Arrived at the inn.\n" % day
                       for day in range(1, 7))),
            # The same shapes with a dialogue anchor: `?`/`!` or a reporting
            # verb must not let a heading/diary/list row through. These pin
            # each structural sub-branch (the plain rows above carry no anchor,
            # so the anchor rule alone would exclude them).
            ("The contents follow.\n"
             "--Chapter One, why not?\n--Chapter Two, who knows?\n"
             "--Chapter Three, what next?\n--Chapter Four, really?\n"
             "--Chapter Five, already?\n"),
            ("The diary follows.\n"
             "--1 May. Arrived at the inn, she said!\n"
             "--2 May. Left early, he said!\n"
             "--3 May. Rain again, she said!\n"
             "--4 May. Sun at last, he said!\n"
             "--5 May. Home again, she said!\n"),
            ("The list follows.\n-- 42 ASKED.\n-- 7 REPLIED.\n"
             "-- 3 ANSWERED.\n-- 9 SAID.\n-- 5 TOLD.\n"),
        ):
            with self.subTest(chunk=chunk):
                self.assertIsNone(detect_convention(chunk))
                self.assertFalse(
                    dialogue_spans._weak_dash_dialogue_established(chunk))
                self.assertEqual([], spoken_spans(chunk))
                self.assertEqual(
                    [], analyze_outer_quote_regions(chunk)["regions"])
        # A real `--` dash-dialogue book still detects and certifies.
        real = "The hall was quiet.\n" + "".join(
            "-- %s, she said, and waited.\n-- %s?\n" % (word, word)
            for word in ("Where are you going", "Come back",
                         "Why did you leave", "I don't know", "Tell me",
                         "Never mind")) + "The hall was quiet.\n"
        self.assertEqual("dash_lines", detect_convention(real))
        self.assertTrue(
            dialogue_spans._weak_dash_dialogue_established(real))
        chunk = "He walked in.\n-- Hello there.\n-- Come with me.\nHe sat down.\n"
        self.assertFalse(
            dialogue_spans._weak_dash_dialogue_established(chunk))
        self.assertEqual(["Hello there.", "Come with me."],
                         [chunk[a:b] for a, b in
                          spoken_spans(chunk, "dash_lines", weak_dash=True)])
        # The shared per-line predicate now also gates labelling, so the
        # short-item arm of the structural filter applies here too: a
        # one-word `-- Hi.` is a list item shape, not certified speech (the
        # r5 low 5 safe-direction limit, now visible in labelling).
        short = "He walked in.\n-- Hello there.\n-- Hi.\nHe sat down.\n"
        self.assertEqual(["Hello there."],
                         [short[a:b] for a, b in
                          spoken_spans(short, "dash_lines", weak_dash=True)])

    def test_em_dash_book_weak_lines_behave_as_main(self):
        """#2447 gate 3 blocker 1: in a `—` book, `--` lines are main's.

        The book's convention name is `dash_lines` for both dash forms, so the
        convention alone cannot certify a weak `--` line: the whole-book
        `--` evidence question must ALSO say this book uses `--` for
        dialogue, and the line must pass the shared per-line predicate. A
        lowercase hard-wrap, a ToC row and a signature row in an em-dash book
        therefore stay narration, exactly as on main, and a model's character
        label is corrected to NARRATOR.
        """
        em = "\n".join(
            "—¿Vienes mañana %d? —preguntó Juan.\n—No puedo —dijo Ana." % i
            for i in range(6))
        wrap = "Ella miró el mar y recordó\n--y lloró en silencio.\n"
        toc = "ÍNDICE\n--Capítulo I. El comienzo.\n--Capítulo II. La tormenta.\n"
        signature = "Atentamente,\n--Juan Pérez\n"
        for label, body, entry in (
                ("hard wrap", wrap, "y lloró en silencio."),
                ("toc", toc, "Capítulo II. La tormenta."),
                ("signature", signature, "Juan Pérez")):
            with self.subTest(shape=label):
                book = body + "\n" + em + "\n\n" + body
                self.assertEqual("dash_lines", detect_convention(book))
                # The em dashes are this book's dialogue; its `--` lines are
                # not evidence of a weak convention, which is why labelling
                # must ask (iter_dash_lines' weak_dash), not just the name.
                self.assertFalse(
                    dialogue_spans._weak_dash_dialogue_established(book))
                spans = spoken_spans(book, "dash_lines")
                self.assertEqual(12, len(spans))
                self.assertNotIn(entry, [book[a:b] for a, b in spans])
                mapped = apply_dialogue_map(
                    [{"speaker": "ANA", "text": entry}], book)
                row = mapped["entries"][0]
                self.assertEqual("NARRATOR", row["speaker"])
                self.assertIs(False, row["spoken"])
                self.assertEqual(1, len(mapped["narration_changes"]))
                self.assertEqual(0, mapped["ambiguous"])

    def test_em_dash_interior_ascii_dash_certifies_like_main(self):
        """#2447 gate 3 low 2 (decided in r1): the tag-resume after `--`.

        Main certifies the same split for `— Yes, he said — and left.`, so the
        `--` form does too: the narration continuation `and left.` becomes
        SPOKEN. This is the inherited em rule, pinned rather than changed; the
        PR body states it in Limits.
        """
        from three_pass_generate import quote_regions_decision
        for line, expected in (
                ("— Yes, he said -- and left.",
                 [("SPOKEN", "Yes,"), ("NARRATOR", "he said"),
                  ("SPOKEN", "and left.")]),
                ("— Come here, she said -- then, softer: Please.",
                 [("SPOKEN", "Come here,"), ("NARRATOR", "she said"),
                  ("SPOKEN", "then, softer: Please.")])):
            with self.subTest(line=line):
                text = line + "\n— Otra línea.\n"
                analysis = analyze_outer_quote_regions(text)
                self.assertNotIn("unverified_dash", analysis)
                self.assertEqual(
                    expected + [("SPOKEN", "Otra línea.")],
                    [(row["type"], row["text"]) for row in analysis["regions"]])
                regions, decision = quote_regions_decision(
                    "auto", text, analyze_outer_quote_regions(text))
                self.assertEqual(
                    expected + [("SPOKEN", "Otra línea.")],
                    [(row["type"], row["text"]) for row in regions])

    def test_hard_wrap_previous_dash_line_branch_decides_detection(self):
        """#2447 gate 3 nit 1: a `--` line after another `--` line is not a
        hard wrap.

        The first line follows finished narration; every later line follows a
        dash line that does not end in sentence punctuation. Without the
        "previous line is a dash line -> not a wrap" branch all six lines are
        hard wraps, so the book is `None` and no line is voiced.
        """
        book = "The room was quiet.\n\n" + "\n".join([
            "-- Where are you going", "-- Home, she said", "-- Why now",
            "-- Because, he said", "-- Who told you", "-- Nobody, she said"])
        self.assertEqual("dash_lines", detect_convention(book))
        self.assertEqual(6, len(spoken_spans(book)))

    def test_punctuated_signature_branch_decides_detection(self):
        """#2447 gate 3 nit 1: a punctuated signature row is not evidence.

        `is_dash_attribution` accepts a name body only without sentence-final
        punctuation, so `--J. B. Smith, Esq.` needs the shared attribution
        question to strip that stop before asking the name shape. Without it
        the six signature rows join the three anchored lines as evidence:
        9 lines, 3 anchored, which passes the one-third anchor and flips the
        book to `dash_lines`.
        """
        anchored = ["-- Where are you going?", "-- Why did you leave?",
                    "-- Come back to me?"]
        signatures = ["--J. B. Smith, Esq."] * 6
        book = "The hall was quiet.\n\n" + "\n\n".join(anchored + signatures)
        self.assertIs(False,
                      dialogue_spans.is_dash_attribution("J. B. Smith, Esq."))
        self.assertIs(True,
                      dialogue_spans._weak_dash_is_attribution("J. B. Smith, Esq."))
        self.assertIs(False,
                      dialogue_spans._weak_dash_is_structural("J. B. Smith, Esq."))
        self.assertEqual(
            3, sum(1 for _match in dialogue_spans._weak_dash_evidence(book)))
        self.assertIsNone(detect_convention(book))
        self.assertEqual([], spoken_spans(book))

    def test_ru_pl_statement_dialogue_without_anchor_stays_none(self):
        """#2447 gate 3 nit 3 (safe direction, disclosed in Limits).

        Only English, Spanish and French forms anchor weak dialogue.
        A Russian or Polish `--` book whose lines carry no `?`/`!` has no
        dialogue anchor and stays `None`, exactly as main. The em-dash rewrite
        is strong and detects, which is the asymmetry stated in the body.
        """
        russian = "-- Да, -- сказал он.\n-- Нет, -- ответила она.\n" * 6
        polish = "-- Tak, -- powiedział on.\n-- Nie, -- odpowiedziała ona.\n" * 6
        for label, book in (("russian", russian), ("polish", polish)):
            with self.subTest(language=label):
                self.assertIsNone(detect_convention(book))
                self.assertFalse(
                    dialogue_spans._weak_dash_dialogue_established(book))
                self.assertEqual([], spoken_spans(book))
                em = book.replace("--", "—")
                self.assertEqual("dash_lines", detect_convention(em))
                self.assertEqual(12, len(spoken_spans(em)))

    def test_weak_dash_paired_quote_ratio_and_guillemets(self):
        """#2447 r5 low 3 + gate 3 low 1: paired spans veto `--` only when
        they are at least as many as the counted speech-like weak lines.

        One or two paired spans (a stray quoted title) do not veto; a book
        with as many quote spans as weak evidence lines quotes its dialogue
        instead, so the weak form cannot establish a competing convention.
        A real `--` novel with a few quoted words keeps its weak evidence: an
        absolute three-span veto left all five real public-domain `--` books
        detecting nothing. Guillemets count through `_paired_spans`, so `«…»`
        votes like every other paired mark.
        """
        weak = ("The road was long.\n"
                "-- Where are you going now?\n"
                "-- Why did you leave?\n"
                "-- Come back to me.\n")
        two = ' "One." "Two."'
        three = ' "One." "Two." "Three."'
        self.assertEqual(2, len(dialogue_spans._paired_spans(weak + two)))
        self.assertTrue(
            dialogue_spans._weak_dash_dialogue_established(weak + two))
        # Three quote spans against three weak lines: the ratio veto fires.
        self.assertEqual(3, len(dialogue_spans._paired_spans(weak + three)))
        self.assertFalse(
            dialogue_spans._weak_dash_dialogue_established(weak + three))
        # More anchored weak lines than quote spans: a real `--` book with a
        # few quoted words establishes, as all five measured real books do.
        more = (weak + "-- Stay a while!\n-- Do not go!\n"
                "-- I am here!\n-- Wait!")
        self.assertEqual(
            7, sum(1 for _match in dialogue_spans._weak_dash_evidence(
                more + three)))
        self.assertTrue(
            dialogue_spans._weak_dash_dialogue_established(more + three))
        # Guillemets count as paired spans (the shortcut that used the
        # narrower QUOTE_MARKS set made this true; the comparison fixes it).
        guillemets = weak + " «One» «Two» «Three» «Four»"
        self.assertEqual(4, len(dialogue_spans._paired_spans(guillemets)))
        self.assertFalse(
            dialogue_spans._weak_dash_dialogue_established(guillemets))

    def test_a_nested_title_does_not_veto_weak_dash_dialogue(self):
        weak = ("The road was long.\n"
                "-- Where are you going now?\n"
                "-- Why did you leave?\n"
                "-- Come back to me.\n")
        # A missing closer can leave the title and speech sharing one
        # closer. They still cast one vote against the three weak lines.
        shared = weak + "“Let us read „Home” “Two.”"
        self.assertEqual(3, len(dialogue_spans._paired_spans(shared)))
        self.assertTrue(dialogue_spans._weak_dash_dialogue_established(shared))

        book = (weak + "-- Stay a while!\n-- Do not go!\n"
                "“She read «Home» aloud.” “Two.” “Three.” “Four.”")
        self.assertEqual(5, len(dialogue_spans._paired_spans(book)))
        self.assertTrue(dialogue_spans._weak_dash_dialogue_established(book))
        self.assertEqual("dash_lines", detect_convention(book))
        # A fifth independent speech ties the five weak lines and vetoes them.
        tied = book + " “Five.”"
        self.assertFalse(dialogue_spans._weak_dash_dialogue_established(tied))
        self.assertEqual("paired_quotes", detect_convention(tied))

    def test_weak_dash_hard_wrap_never_counts_as_evidence(self):
        """A `--` line that continues a sentence is narration, not dialogue."""
        hard = ("They walked on and on toward\n"
                "--The Grange at the top of the hill.\n"
                "And then they saw\n"
                "--A light in the window.\n"
                "She said nothing more and\n"
                "--The night came down at last.\n")
        self.assertEqual(
            0, sum(1 for _match in dialogue_spans._weak_dash_evidence(hard)))
        self.assertFalse(
            dialogue_spans._weak_dash_dialogue_established(hard))
        # The same three lines as paragraph starts are real speech lines.
        paragraphs = ("They walked on and on toward the house.\n\n"
                      "--The Grange at the top of the hill.\n\n"
                      "And then they saw a light.\n\n"
                      "--A light in the window.\n\n"
                      "She said nothing more.\n\n"
                      "--The night came down at last.\n")
        self.assertEqual(
            3, sum(1 for _match in
                   dialogue_spans._weak_dash_evidence(paragraphs)))

    def test_weak_dash_floor_speech_start_and_detection_count(self):
        """#2447 gate 2 nit 1: the floor, the speech-start read and the
        whole-book count each decide something.

        Two speech-like `--` lines are below the three-line floor; three are
        not. A lower-case paragraph-initial `--` line is not speech evidence
        even when it is not a hard wrap (`_starts_like_speech`). And
        `detect_convention` counts only strong lines when the weak evidence
        has not established the convention (3 em lines + 2 weak ones is below
        `MIN_CONVENTION_PAIRS`; counting the weak pair as well would reach 5).
        """
        two = ("The room was quiet.\n\n"
               "-- Where are you going now?\n\n"
               "-- Come back to me now.\n")
        self.assertEqual(2, sum(
            1 for _match in dialogue_spans._weak_dash_evidence(two)))
        self.assertFalse(
            dialogue_spans._weak_dash_dialogue_established(two))
        three = ("The room was quiet.\n\n"
                 "-- Where are you going now?\n\n"
                 "-- Come back to me now.\n\n"
                 "-- Why did you leave me.\n")
        self.assertEqual(3, sum(
            1 for _match in dialogue_spans._weak_dash_evidence(three)))
        self.assertTrue(
            dialogue_spans._weak_dash_dialogue_established(three))
        lower = ("The rain fell.\n\n"
                 "--and so the matter rested.\n\n"
                 "The wind rose.\n\n"
                 "--and the night came on.\n\n"
                 "The fire died.\n\n"
                 "--and the house was still.\n")
        self.assertEqual(0, sum(
            1 for _match in dialogue_spans._weak_dash_evidence(lower)))
        self.assertFalse(
            dialogue_spans._weak_dash_dialogue_established(lower))
        mixed = ("The room was quiet.\n\n"
                 "— First line of speech.\n"
                 "— Second line of speech.\n"
                 "— Third line of speech.\n\n"
                 "-- Where are you going now?\n\n"
                 "-- Come back to me now.\n")
        self.assertFalse(
            dialogue_spans._weak_dash_dialogue_established(mixed))
        self.assertIsNone(detect_convention(mixed))

    def test_weak_dash_detection_floor_is_min_convention_pairs(self):
        """#2447 r5 low 4: establishment takes 3 lines, detection takes 5.

        The predicate's floor is the decided three lines of evidence, but
        `detect_convention` needs `MIN_CONVENTION_PAIRS` dash lines for ANY
        convention, so a three- or four-line fragment is established yet never
        detected: the effective detection floor is 5, and the code says so.
        """
        narration = "The room was quiet for a long while.\n\n"
        lines = ["-- Where are you going now?", "-- Tell me again!",
                 "-- Why did you leave.", "-- I am sorry.",
                 "-- Come back to me."]
        for count in (3, 4):
            with self.subTest(lines=count):
                text = narration + "\n\n".join(lines[:count]) + "\n\n" + narration
                self.assertTrue(
                    dialogue_spans._weak_dash_dialogue_established(text))
                self.assertIsNone(detect_convention(text))
                self.assertEqual([], spoken_spans(text))
        complete = narration + "\n\n".join(lines) + "\n\n" + narration
        self.assertTrue(
            dialogue_spans._weak_dash_dialogue_established(complete))
        self.assertEqual("dash_lines", detect_convention(complete))
        self.assertEqual(5, len(spoken_spans(complete, "dash_lines")))

    def test_ascii_dash_prose_block_quotes_and_footnotes_stay_narration(self):
        """#2447 r5 low 2: `--` prose needs a dialogue anchor.

        A block quote and a footnote list open with the same capitalised,
        punctuated shape as speech. Without a `?`/`!` or a reporting verb in at
        least a third of the counted lines they cannot establish `--` dialogue,
        so the whole-book result is main's: convention `None`, no spoken span,
        no region, and no `spoken` key in the source map.
        """
        narration = "The evening came on quietly over the town. " * 2
        block = "\n\n".join([
            "-- The world is too much with us, late and soon.",
            "-- Getting and spending, we lay waste our powers.",
            "-- Little we see in Nature that is ours.",
            "-- This sea that bares her bosom to the moon.",
            "-- The winds that will be howling at all hours.",
            "-- And are up-gathered now like sleeping flowers.",
        ])
        footnotes = "\n\n".join(
            "--%d. See the note above." % number for number in range(1, 7))
        for label, body, first_line in (
                ("block quote", block,
                 "The world is too much with us, late and soon."),
                ("footnote", footnotes, "1. See the note above.")):
            with self.subTest(shape=label):
                book = narration + "\n\n" + body + "\n\n" + narration
                self.assertIsNone(detect_convention(book))
                self.assertFalse(
                    dialogue_spans._weak_dash_dialogue_established(book))
                self.assertEqual([], spoken_spans(book))
                self.assertEqual(
                    [], analyze_outer_quote_regions(book)["regions"])
                mapped = apply_dialogue_map(
                    [{"speaker": "ANA", "text": first_line}], book)
                self.assertIsNone(mapped["convention"])
                row = mapped["entries"][0]
                self.assertEqual("ANA", row["speaker"])
                self.assertNotIn("spoken", row)
                self.assertEqual(0, len(mapped["narration_changes"]))
                self.assertEqual(0, mapped["ambiguous"])
        # The anchor boundary: exactly one third is enough, one in four is not.
        narration = "The room was quiet for a long while.\n\n"
        third = (narration + "-- Where are you going now?\n\n"
                 "-- Come back to me.\n\n-- Why did you leave.\n\n")
        self.assertEqual(
            1, sum(1 for match in dialogue_spans._weak_dash_evidence(third)
                   if dialogue_spans._weak_dash_is_anchored(match.group(1))))
        self.assertTrue(
            dialogue_spans._weak_dash_dialogue_established(third))
        quarter = (third + "-- I am sorry.\n")
        self.assertEqual(
            1, sum(1 for match in dialogue_spans._weak_dash_evidence(quarter)
                   if dialogue_spans._weak_dash_is_anchored(match.group(1))))
        self.assertFalse(
            dialogue_spans._weak_dash_dialogue_established(quarter))
        # A reporting verb is an anchor on its own: no `?`/`!` needed.
        verbs = ("The hall was quiet.\n\n-- Come back, she said, and waited.\n\n"
                 "-- Sit down, he replied.\n\n-- Wait here, she added.\n")
        self.assertEqual(
            3, sum(1 for match in dialogue_spans._weak_dash_evidence(verbs)
                   if dialogue_spans._weak_dash_is_anchored(match.group(1))))
        self.assertTrue(
            dialogue_spans._weak_dash_dialogue_established(verbs))

    def test_ascii_dash_asides_never_outvote_paired_quotes(self):
        """#2447 r5 low 3: the asides never establish `--` dialogue.

        The review's repro is a paired-quote scene whose `--` asides outnumber
        its quote spans. The ratio veto does not fire here (16 asides against
        6 quote spans); the dialogue anchor does, because no aside carries
        `?`/`!` or a reporting verb. The asides are narration, exactly as on
        main: the book is `paired_quotes`, the aside is a NARRATOR change, and
        no aside is certified SPOKEN.
        """
        quoted = ('"I cannot stay," she said.\n\n"Then go," he answered.\n\n'
                  '"I will not come back."\n\n"You will," he said.\n\n"No."\n\n'
                  '"We shall see."')
        asides = "\n\n".join([
            "-- Or so he thought.", "-- The rain had stopped by then.",
            "-- Nobody in the town believed it.", "-- The door was already open.",
            "-- She remembered the garden.", "-- The lamps were still burning.",
            "-- It was nearly midnight.", "-- And the house was quiet."])
        book = asides + "\n\n" + quoted + "\n\n" + asides
        self.assertEqual(6, len(dialogue_spans._paired_spans(book)))
        self.assertEqual(
            16, sum(1 for _match in dialogue_spans._weak_dash_evidence(book)))
        self.assertEqual(0, sum(
            1 for match in dialogue_spans._weak_dash_evidence(book)
            if dialogue_spans._weak_dash_is_anchored(match.group(1))))
        self.assertEqual("paired_quotes", detect_convention(book))
        mapped = apply_dialogue_map(
            [{"speaker": "ANA", "text": "Or so he thought."}], book)
        row = mapped["entries"][0]
        self.assertEqual("NARRATOR", row["speaker"])
        self.assertIs(False, row["spoken"])
        self.assertNotIn("dialogue_ambiguity", row)
        self.assertEqual(1, len(mapped["narration_changes"]))
        self.assertEqual(0, mapped["ambiguous"])
        self.assertEqual(6, len(spoken_spans(book)))
        self.assertNotIn(
            "Or so he thought.",
            [book[a:b] for a, b in spoken_spans(book)])

    def test_paired_quote_book_with_anchored_ascii_asides_flips_to_dash_lines(self):
        """#2447 r7 low 1: pins the DECIDED ratio direction.

        When at least a third of the `--` asides carry `?`/`!` (here six of
        fourteen, against six quote spans), the ratio veto does not fire, the
        dialogue anchor passes, and the book detects `dash_lines`. The asides
        keep the model's character label and are `spoken: True` where a
        `paired_quotes` reading would have corrected them to `NARRATOR` /
        `spoken: False`, and the quoted dialogue routes `other_convention`.
        This is the direction `_DASH_PAIRED_VETO_RATIO = 1` implies and is
        disclosed in the body's Limits; a higher ratio would close it but
        would need the five real `--` books re-measured.
        """
        quoted = ('"I cannot stay," she said.\n\n"Then go," he answered.\n\n'
                  '"I will not come back."\n\n"You will," he said.\n\n"No."\n\n'
                  '"We shall see."')
        anchored = "\n\n".join([
            "-- Where had he seen her before?", "-- What did the letter say?",
            "-- Why had nobody told him?", "-- Who had been in the garden?",
            "-- When would the rain stop?", "-- How could she have known?"])
        narration = "\n\n".join([
            "-- Or so he thought.", "-- The rain had stopped by then.",
            "-- Nobody in the town believed it.", "-- The door was already open.",
            "-- She remembered the garden.", "-- The lamps were still burning.",
            "-- It was nearly midnight.", "-- And the house was quiet."])
        book = "\n\n".join([anchored, quoted, narration])
        self.assertEqual(6, len(dialogue_spans._paired_spans(book)))
        self.assertEqual(
            14, sum(1 for _match in dialogue_spans._weak_dash_evidence(book)))
        self.assertEqual(
            6, sum(1 for match in dialogue_spans._weak_dash_evidence(book)
                   if dialogue_spans._weak_dash_is_anchored(match.group(1))))
        self.assertEqual("dash_lines", detect_convention(book))
        mapped = apply_dialogue_map(
            [{"speaker": "ANA", "text": "Or so he thought."}], book)
        self.assertEqual("dash_lines", mapped["convention"])
        row = mapped["entries"][0]
        self.assertEqual("ANA", row["speaker"])
        self.assertIs(True, row["spoken"])
        self.assertNotIn("dialogue_ambiguity", row)
        self.assertEqual(0, len(mapped["narration_changes"]))
        self.assertEqual(
            "other_convention",
            apply_dialogue_map(
                [{"speaker": "BOB", "text": "I cannot stay,"}],
                book)["entries"][0]["dialogue_ambiguity"])

    def test_em_dash_signature_pair_still_certifies_like_main(self):
        """#2447 gate 2 Limits: `—` signatures are main's certified SPOKEN.

        The weak `--` rule is deliberately narrower; strong `—`/`–` lines keep
        main's behaviour, which main already certifies in every context.
        """
        chunk = "—John Smith\n—Mary Smith\n"
        self.assertEqual(
            [("SPOKEN", "John Smith"), ("SPOKEN", "Mary Smith")],
            [(row["type"], row["text"])
             for row in analyze_outer_quote_regions(chunk)["regions"]])

    def test_ascii_dash_narration_in_paired_quote_book_is_narration_like_main(self):
        """#2447 gate 2 low 1: a narration paragraph opening with `--` in an
        English paired-quote book is plain narration, exactly as main.

        Nothing certifies or routes the weak form without a book-level
        `dash_lines` convention, so main's `spoken: False`, ambiguous 0 stands.
        """
        book = "".join('"Line %d," said Tom.\n\n' % i for i in range(8))
        book += "--and so the matter rested for a week.\n\n"
        book += '"Done," said Tom.\n'
        mapped = apply_dialogue_map(
            [{"speaker": "NARRATOR",
              "text": "and so the matter rested for a week."}], book)
        self.assertEqual("paired_quotes", mapped["convention"])
        row = mapped["entries"][0]
        self.assertEqual("NARRATOR", row["speaker"])
        self.assertIs(False, row["spoken"])
        self.assertNotIn("dialogue_ambiguity", row)
        self.assertEqual(0, mapped["ambiguous"])

    def test_note_fragment_needs_a_letter_when_it_is_one_word(self):
        """#2447 gate 1 nit 1: `«42»` is not a note.

        Replacing the one-word branch with `return True` would surface the
        digit-only body as a note, so this row kills that mutation.
        """
        self.assertFalse(dialogue_spans._is_note_fragment("42"))
        text = "»First.« Seite «42» hier. »Second.«"
        self.assertEqual(
            [], dialogue_spans.get_other_speech_spans(text, "paired_quotes"))
        note = "»First.« He called it «odd», then left. »Second.«"
        self.assertEqual(
            ["odd"],
            [note[a:b] for a, b in
             dialogue_spans.get_other_speech_spans(note, "paired_quotes")])

    def test_note_fragment_word_ceiling_and_sentence_end(self):
        """#2447 gate 2 nit 1: both note constants are pinned.

        A six-word title-shaped body is not a note (`_NOTE_MAX_WORDS` 5 -> 6
        mutation), and a note body ending in `.` is not a note either
        (`_NOTE_SENTENCE_END` emptied). The same body one word shorter, or
        without the full stop, surfaces as on main.
        """
        six = "»First.« He read «The Times Of London Now Today» there. »Second.«"
        self.assertEqual(
            [], dialogue_spans.get_other_speech_spans(six, "paired_quotes"))
        five = "»First.« He read «The Times Of London Now» there. »Second.«"
        self.assertEqual(
            ["The Times Of London Now"],
            [five[a:b] for a, b in
             dialogue_spans.get_other_speech_spans(five, "paired_quotes")])
        stopped = "»First.« He read «The Times.» there. »Second.«"
        self.assertEqual(
            [], dialogue_spans.get_other_speech_spans(stopped, "paired_quotes"))
        unstopped = "»First.« He read «The Times» there. »Second.«"
        self.assertEqual(
            ["The Times"],
            [unstopped[a:b] for a, b in
             dialogue_spans.get_other_speech_spans(unstopped, "paired_quotes")])

    def test_one_dash_table_drives_regex_separators_lengths_and_strength(self):
        """#2395 review 1 low 4 / nit 1: the dash definition is one table."""
        import re
        self.assertTrue(dialogue_spans.DASH_MARKS)
        for mark, length, strength in dialogue_spans.DASH_MARKS:
            with self.subTest(mark=mark):
                self.assertIsNotNone(
                    re.fullmatch(dialogue_spans._DASH_MARK_PATTERN, mark))
                self.assertIn(mark, dialogue_spans._DASH_SEPS)
                self.assertEqual(length,
                                 dialogue_spans.get_dash_mark_length(
                                     "x" + mark + "y", 1))
                self.assertEqual(
                    (length, strength),
                    dialogue_spans.get_dash_mark("x" + mark + "y", 1))
                matches = list(dialogue_spans.DASH_LINE.finditer(
                    f"{mark} Spoken line."))
                self.assertEqual(1, len(matches))
                self.assertEqual(f"{mark} Spoken line.", matches[0].group(0))
        self.assertEqual(
            [strength for _mark, _length, strength in dialogue_spans.DASH_MARKS],
            ["strong", "strong", "weak"])
        # The hyphen-run guard keeps rules out of the table's `--` entry.
        for rules in ("x---y", "x----y", "---", "----"):
            with self.subTest(rules=rules):
                self.assertEqual((0, None), dialogue_spans.get_dash_mark(rules, 0))

    def test_em_and_en_dash_lines_containing_ascii_dash_are_documented_and_pinned(self):
        """#2395 review 1 low 3: `--` inside `—`/`–` lines changes segmentation.

        These are the measured head results, not main's: a correct tag split,
        a lost leading `--` on the narration, and three routings to the model.
        The PR body states these changes instead of calling em/en lines
        unchanged.
        """
        for mark in ("—", "–"):
            with self.subTest(mark=mark):
                line = f"{mark} Hola --dijo Ana--. Vamos."
                match = dialogue_spans.DASH_LINE.match(line)
                parts, ambiguous = dialogue_spans.split_dash_line(
                    line, match.start(1), match.end(1))
                self.assertIs(False, ambiguous)
                self.assertEqual(
                    [("SPOKEN", "Hola"), ("NARRATOR", "dijo Ana"),
                     ("SPOKEN", "Vamos.")],
                    [(kind, line[a:b]) for kind, a, b in parts])
                self.assertEqual(
                    [("SPOKEN", "Hola"), ("NARRATOR", "dijo Ana"),
                     ("SPOKEN", "Vamos.")],
                    [(row["type"], row["text"]) for row in
                     analyze_outer_quote_regions(line)["regions"]])
        for line, region_texts in (
            ("— ¿Quién? --preguntó Ana.",
             [("SPOKEN", "¿Quién?"), ("NARRATOR", "preguntó Ana.")]),
            ("— Non, dit-elle. -- Jamais.",
             [("SPOKEN", "Non,"), ("NARRATOR", "dit-elle."),
              ("SPOKEN", "Jamais.")]),
        ):
            with self.subTest(line=line):
                self.assertEqual(
                    region_texts,
                    [(row["type"], row["text"]) for row in
                     analyze_outer_quote_regions(line)["regions"]])
        for line in (
            "— Wait -- I forgot the keys.",
            "— The train--late again--finally came.",
            "— He said it -- loudly -- and left.",
        ):
            with self.subTest(unverified=line):
                analysis = analyze_outer_quote_regions(line)
                self.assertIs(True, analysis.get("unverified_dash"))
                self.assertEqual(
                    [(row["type"], row["text"]) for row in analysis["regions"]],
                    [("SPOKEN", line.split("—", 1)[1].strip())])

class QuoteConventionTableAndRegexTests(_ScannerTestCase):
    """Cover every paired, secondary, unclosed and dash/label convention."""

    def test_every_paired_convention_detects_and_returns_exact_offsets(self):
        # Iterate the module table so a newly added convention is tested without
        # editing this test; the literal pins the table so a REMOVED entry fails
        # here instead of silently narrowing coverage.
        self.assertEqual(
            [('"', '"'), ("“", "”"), ("„", "“"), ("„", "”"), ("「", "」"),
             ("『", "』"), ("＂", "＂"), ("«", "»"), ("»", "«")],
            dialogue_spans.PAIRED,
        )
        for opener, closer in dialogue_spans.PAIRED:
            with self.subTest(opener=opener, closer=closer):
                lines = [f"Line {i} spoken." for i in range(6)]
                source = "\n\n".join(f"Intro {i}. {opener}{line}{closer} tail." for i, line in enumerate(lines))
                self.assertEqual(
                    "paired_quotes",
                    _call_with_deadline(lambda: detect_convention(source),
                                        f"detect_convention {opener}{closer}"),
                )
                spans = _call_with_deadline(lambda: spoken_spans(source),
                                            f"spoken_spans {opener}{closer}")
                self.assertEqual(lines, [source[a:b] for a, b in spans])
                for (start, end), line in zip(spans, lines):
                    self.assertEqual(source.index(line), start)
                    self.assertEqual(start + len(line), end)

    def test_every_other_paired_entry_returns_exact_span_and_refuses_blank_lines(self):
        english_pad = "\n\n".join(f"“English {i}.”" for i in range(6))
        forward_guillemet_pad = "\n\n".join(f"«French {i}.»" for i in range(6))
        reverse_guillemet_pad = "\n\n".join(f"»Danish {i}.«" for i in range(6))
        # Keyed by the regex source so the loop below iterates the module table:
        # a removed or added pattern fails the equality check, and an addition
        # also needs a sample here, so no entry can stay untested.
        cases = {
            r"‘((?:[^‘’\n]|’(?=\w))+)’(?!\w)":
                ("single_curly", "He said ‘I don’t know, X’ softly.", "I don’t know, X"),
            r"«([^«»]+)»":
                # #2399 keeps genuine «…» inside a »…« book as other speech
                # while refusing delimiters already paired by _paired_spans.
                ("forward_guillemet_in_reverse",
                 reverse_guillemet_pad + "\n\nNote «French note» end.", "French note"),
            r"»([^»«]+)«":
                ("reverse_guillemet_in_forward",
                 forward_guillemet_pad + "\n\nNote »Danish note« end.", "Danish note"),
            r"‹([^‹›\n]+)›":
                ("single_guillemet", "She whispered ‹Bonjour› softly.", "Bonjour"),
            r"›([^›‹\n]+)‹":
                ("reverse_single_guillemet", "Er sagte ›Hallo‹ leise.", "Hallo"),
            r"‚([^‚‘\n]+)‘":
                ("low_high_single", "Er las ‚Komm her!‘ leise.", "Komm her!"),
            r"„([^„“\n]+)“":
                ("german_in_english", english_pad + "\n\nThe sign read „Ausgang“ and he left.", "Ausgang"),
            r"„([^„”\n]+)”":
                ("polish_in_english", english_pad + "\n\nThe sign read „Wyjście” and he left.", "Wyjście"),
        }
        self.assertEqual([pattern.pattern for pattern in dialogue_spans.OTHER_PAIRED], list(cases))
        for pattern in dialogue_spans.OTHER_PAIRED:
            label, source, expected = cases[pattern.pattern]
            with self.subTest(label=label):
                spans = _call_with_deadline(lambda: get_other_speech_spans(source, "paired_quotes"),
                                            f"other speech {label}")
                rendered = [source[a:b] for a, b in spans]
                self.assertIn(expected, rendered)
                start = source.index(expected)
                self.assertIn((start, start + len(expected)), spans)
        # Blank lines inside OTHER_PAIRED matches must be refused.
        self.assertEqual([], get_other_speech_spans("»A«\n\n»B«\n\n»C«\n\n«One\n\nTwo»", "paired_quotes"))
        self.assertEqual([], get_other_speech_spans("He read ‘One\n\nTwo’ aloud.", "paired_quotes"))
        # None convention returns no other speech; non-paired/non-dash conventions include cross-convention spans.
        self.assertEqual([], get_other_speech_spans("“Hi” — Dash", None))
        cross = "ANNA: Labelled.\n— Dash line.\n“Quoted line.”"
        self.assertEqual(["Quoted line."], [cross[a:b] for a, b in get_other_speech_spans(cross, "dash_lines")])
        self.assertEqual(["Dash line.", "Quoted line."],
                         [cross[a:b] for a, b in get_other_speech_spans(cross, "label_lines")])

    def test_reversed_and_single_guillemets_do_not_flag_intervening_narration(self):
        """#2399: narration between reversed guillemets (`»…«` or `›…‹`) is not other_convention."""
        # Exact issue #2399 reproduction.
        source = (
            "»First.« He walked over. »Second.«\n\n"
            "»Third.«\n\n»Fourth.«\n\n»Fifth.«\n\n»Sixth.«"
        )
        self.assertEqual([], get_other_speech_spans(source, "paired_quotes"))
        mapped = apply_dialogue_map([{"speaker": "WRONG", "text": "He walked over."}], source)
        row = mapped["entries"][0]
        self.assertEqual("NARRATOR", row["speaker"])
        self.assertIs(False, row["spoken"])
        self.assertNotIn("dialogue_ambiguity", row)
        self.assertEqual([9, 24], row["source_span"])

        # Same-paragraph variants: no padding, adjacent, single newline, unclosed trailing opener.
        for variant in (
            "»First.« He walked over. »Second.«",
            "»First.« Two words »Second.«",
            "»First.« »Second.«",
            "»First.«\nHe walked over.\n»Second.«",
            "»First.« He walked over. »Unclosed",
            "Unclosed « He walked over. »Second.«",
        ):
            with self.subTest(variant=variant):
                self.assertEqual([], get_other_speech_spans(variant, "paired_quotes"))

        # Under a non-paired primary convention, only the speeches appear, never the narration.
        self.assertEqual(
            ["First.", "Second."],
            [source[a:b] for a, b in get_other_speech_spans(
                "»First.« He walked over. »Second.«", "dash_lines")],
        )

        # Normal forward guillemets stay unchanged.
        forward = (
            "«First.» He walked over. «Second.»\n\n"
            "«Third.»\n\n«Fourth.»\n\n«Fifth.»\n\n«Sixth.»"
        )
        self.assertEqual([], get_other_speech_spans(forward, "paired_quotes"))
        fwd_row = apply_dialogue_map([{"speaker": "WRONG", "text": "He walked over."}], forward)["entries"][0]
        self.assertEqual("NARRATOR", fwd_row["speaker"])
        self.assertIs(False, fwd_row["spoken"])
        self.assertNotIn("dialogue_ambiguity", fwd_row)

        # A genuine opposite-direction quote in the same paragraph still surfaces without flagging narration.
        mixed = "»First.« He walked over. »Second.« Note «French» end."
        self.assertEqual(
            ["French"],
            [mixed[a:b] for a, b in get_other_speech_spans(mixed, "paired_quotes")],
        )

        # A short inner note consumed by the reversed-pair guard still surfaces
        # as on main; sentence-shaped narration between the pairs does not
        # (#2395 review 1 low 1).
        for text, expected in (
            ("»First.« He called it «odd», then left. »Second.«", ["odd"]),
            ("»Er sagte: «Hallo» und ging.«", ["Hallo"]),
            ("»First.« She read «The Times» in the morning. »Second.«",
             ["The Times"]),
        ):
            with self.subTest(note=text):
                self.assertEqual(
                    expected,
                    [text[a:b] for a, b in get_other_speech_spans(
                        text, "paired_quotes")],
                )

        # Documented limit: a CAPITALISED/title-shaped narration between
        # reversed pairs still reads as a note and is flagged, exactly as main
        # flags it. Only lowercase prose (`Two words`) is excluded, which is
        # why the guard's note exception is described as title-shaped
        # (#2395 review 2 nit 4).
        for text, expected in (
            ("»First.« Chapter Two »Second.«", [" Chapter Two "]),
            ("»First.« Note »Second.«", [" Note "]),
            ("»First.« Two Words »Second.«", [" Two Words "]),
        ):
            with self.subTest(title_shaped_limit=text):
                self.assertEqual(
                    expected,
                    [text[a:b] for a, b in get_other_speech_spans(
                        text, "paired_quotes")],
                )

        # Single guillemets (both `‹…›` and reversed `›…‹`): speeches only, never intervening narration.
        for text, expected in (
            ("›First.‹ He walked over. ›Second.‹", ["First.", "Second."]),
            ("‹First.› He walked over. ‹Second.›", ["First.", "Second."]),
            ("Er sagte ›Hallo‹ leise.", ["Hallo"]),
            ("She whispered ‹Bonjour› softly.", ["Bonjour"]),
        ):
            with self.subTest(single_guillemet=text):
                spans = get_other_speech_spans(text, "paired_quotes")
                self.assertEqual(expected, [text[a:b] for a, b in spans])
        # Full map check on narration between reversed single-guillemet speeches.
        single_source = (
            "“Pad 1.”\n\n“Pad 2.”\n\n“Pad 3.”\n\n“Pad 4.”\n\n“Pad 5.”\n\n"
            "›First.‹ He walked over. ›Second.‹"
        )
        entries = [
            {"speaker": "A", "text": "First."},
            {"speaker": "WRONG", "text": "He walked over."},
            {"speaker": "B", "text": "Second."},
        ]
        result = apply_dialogue_map(entries, single_source)["entries"]
        self.assertEqual("other_convention", result[0].get("dialogue_ambiguity"))
        self.assertEqual("NARRATOR", result[1]["speaker"])
        self.assertIs(False, result[1]["spoken"])
        self.assertNotIn("dialogue_ambiguity", result[1])
        self.assertEqual("other_convention", result[2].get("dialogue_ambiguity"))

        # Documented limit: one direction per text. A mixed
        # `›…‹`/`‹…›` text follows the majority shape, so the minority
        # direction's `‹Hallo›` note is dropped where main flagged it
        # (#2395 review 1 nit 4).
        limit = "›First.‹ Note ‹Hallo› end. ›Second.‹"
        self.assertEqual(
            ["First.", "Second."],
            [limit[a:b] for a, b in get_other_speech_spans(limit, "paired_quotes")],
        )
        limit_source = (
            "“Pad 1.”\n\n“Pad 2.”\n\n“Pad 3.”\n\n“Pad 4.”\n\n“Pad 5.”\n\n"
            + limit
        )
        limited = apply_dialogue_map(
            [{"speaker": "A", "text": "First."},
             {"speaker": "WRONG", "text": "Hallo"},
             {"speaker": "B", "text": "Second."}], limit_source)["entries"]
        self.assertEqual("NARRATOR", limited[1]["speaker"])
        self.assertIs(False, limited[1]["spoken"])
        self.assertNotIn("dialogue_ambiguity", limited[1])

    def test_every_unclosed_opener_skips_empty_closed_pairs_and_closed_partners(self):
        # Iterate the module table so a new unclosed opener is tested, and pin it
        # literally so a removed one fails rather than shrinking coverage.
        self.assertEqual({"“": "”", "「": "」", "『": "』", "„": "“"}, dialogue_spans.UNCLOSED_OPENERS)
        for opener, closer in dialogue_spans.UNCLOSED_OPENERS.items():
            with self.subTest(opener=opener, closer=closer):
                self.assertEqual(
                    [], _call_with_deadline(lambda: get_other_speech_spans(opener + closer, "paired_quotes"),
                                            f"empty pair {opener}{closer}"))
                if opener != "„":
                    self.assertEqual(
                        [], _call_with_deadline(lambda: get_other_speech_spans(f"Before {opener}{closer} after.",
                                                                              "paired_quotes"),
                                                f"closed pair {opener}{closer}"))
                unclosed = f"Before {opener}Open tail\n\nNext paragraph."
                spans = _call_with_deadline(lambda: get_other_speech_spans(unclosed, "paired_quotes"),
                                            f"unclosed {opener}")
                self.assertEqual(["Open tail"], [unclosed[a:b] for a, b in spans])
                expected_start = unclosed.index("Open tail")
                self.assertEqual([(expected_start, expected_start + len("Open tail"))], spans)

    def test_interior_dash_turn_and_dash_and_label_line_patterns(self):
        dash_src = "  — First em.\n\t– Second en.\n—   \nPlain line."
        self.assertEqual(["First em.", "Second en."],
                         [dash_src[a:b] for a, b in spoken_spans(dash_src, "dash_lines")])
        label_src = "  DR. O’NEIL-SMITH: Hello there.\nlower: ignored.\nNO_SPACE:ignored."
        self.assertEqual(["Hello there."],
                         [label_src[a:b] for a, b in spoken_spans(label_src, "label_lines")])
        # Interior dash ambiguities only trigger under dash_lines and require alphabetic content.
        for text, expected in (
            ("They arrived. — No, — Anna said.", ["No,"]),
            ("They arrived!\t– Wait? – he asked.", ["Wait?"]),
            ("到着した。 — 待って！ — 彼は言った。", ["待って！"]),
            ("The figure was 2. — 3, — 4.", []),
            ("The road — long, narrow — stretched on.", []),
        ):
            with self.subTest(text=text):
                spans = dialogue_spans.get_interior_dash_ambiguities(text, "dash_lines")
                self.assertEqual(expected, [text[a:b] for a, b in spans])
                self.assertEqual([], dialogue_spans.get_interior_dash_ambiguities(text, "paired_quotes"))

    def test_quote_marks_normalization_and_label_openers_preserve_non_quotes(self):
        raw = 'X "a" “b” „c“ 「d」 『e』 ＂f＂ ‘g’ don’t\t  Y'
        self.assertEqual("X a b c d e f ‘g’ don’t Y", dialogue_spans._normalize(raw))
        normalized, offsets = dialogue_spans._normalize_with_offsets(raw)
        self.assertEqual("X a b c d e f ‘g’ don’t Y", normalized)
        self.assertEqual(0, offsets[0])
        self.assertEqual(len(raw) - 1, offsets[-1])
        # Every paired opener can introduce a printed speaker label; ordinary letters like X cannot.
        for opener, closer in dialogue_spans.PAIRED:
            with self.subTest(opener=opener, closer=closer):
                source = "\n".join(f"Alice {opener}Line {i}.{closer}" for i in range(4))
                self.assertEqual(4, len(speaker_labels(source, speaker_names=["ALICE"])))
        non_opener = "\n".join(f"Alice XLine {i}." for i in range(4))
        self.assertEqual([], speaker_labels(non_opener, speaker_names=["ALICE"]))

    def test_guillemet_direction_counts_midline_closers_before_punctuation_and_space(self):
        # `«` appears first (so a tie would choose forward), while only the mid-line closer
        # followed by punctuation or space votes for reverse `("»", "«")`.
        for follow in (" ", ",", ".", ";", ":", "!", "?", "…"):
            text = f"a « b word«{follow}tail"
            with self.subTest(follow=follow):
                self.assertEqual(("»", "«"), dialogue_spans.get_guillemet_direction(text))
        # Opener-only and closer-only shape votes breaking an unfavourable first-mark order.
        self.assertEqual(("«", "»"), dialogue_spans.get_guillemet_direction("a » b «word"))
        self.assertEqual(("«", "»"), dialogue_spans.get_guillemet_direction("a » b word», c"))
        self.assertEqual(("»", "«"), dialogue_spans.get_guillemet_direction("a « b »word"))
        # First-mark tie-breakers at offset 1 and with a single padded mark.
        self.assertEqual(("«", "»"), dialogue_spans.get_guillemet_direction(" « a » "))
        self.assertEqual(("»", "«"), dialogue_spans.get_guillemet_direction(" » a « "))
        self.assertEqual(("«", "»"), dialogue_spans.get_guillemet_direction(" a « b "))
        self.assertEqual(("»", "«"), dialogue_spans.get_guillemet_direction(" a » b "))
        self.assertEqual(("«", "»"), dialogue_spans.get_guillemet_direction("«only open"))
        self.assertEqual(("»", "«"), dialogue_spans.get_guillemet_direction("»only reverse"))


class ScannerBoundaryAndMeasurementTests(_ScannerTestCase):
    """Edge offsets, paragraph boundaries, shared-mark disambiguation and unit words."""

    def test_scanner_boundary_matrix_exact_spans(self):
        # Fail fast on #651 before the loop reaches its two empty-pair cases,
        # which that regression loops on. Without this guard the method still
        # fails, but only after two 5 s deadlines.
        _assert_straight_pair_scan_is_sane("scanner boundary matrix")
        cases = [
            ("empty", "", []),
            ("only_pair", '"Hi"', [(1, 3)]),
            ("empty_pair", '""', []),
            ("offset_zero", '"Hi" then narration', [(1, 3)]),
            ("last_char", 'narration "Hi"', [(11, 13)]),
            ("leading_blank_line", '\n\n"Hi"', [(3, 5)]),
            ("extra_blank_lines_and_spaces", '"One.\n\n  \t\n\n"Two."', [(1, 17)]),
            ("adjacent_pairs", '"A""B"', [(1, 2), (4, 5)]),
            ("adjacent_curly", '“A”“B”', [(1, 2), (4, 5)]),
            ("crlf_reprise", '"One.\r\n\r\n"Two."', [(1, 14)]),
            ("crlf_narration_break", '"Unclosed.\r\n\r\nNarration.\r\n\r\n"Real."', [(29, 34)]),
            ("midline_straight_reprise", 'He said "First.\n\n"Second."', [(9, 25)]),
            ("stray_straight_before_blank", 'He said "\n\n"Second."', [(12, 19)]),
            ("closer_at_eof_after_inch", '"A 6" wide"', [(1, 10)]),
            ("non_space_X_before_reopen_is_narration_break", '“One.\n\nX“Two.”', [(9, 13)]),
            ("empty_straight_pair_after_offset_zero", 'a ""', []),
            ("unclosed_straight_after_earlier_pair", '"A." "Never closed.\n\nNarration.\n\n"Real."', [(1, 3), (34, 39)]),
            ("stray_straight_after_earlier_pair", '"A." He held a " thing.\n\n"Go."', [(1, 3), (26, 29)]),
            ("empty_curly_pair_before_stray_closer", '“” end”', []),
            ("empty_curly_pair_before_real_speech", '“” “Hi”', [(4, 6)]),
            ("adjacent_touching_mixed_quote_spans_merge", '"A“"B”', [(1, 5)]),
            ("adjacent_digit_closer_before_new_curly_opener", '“I am 12”“Next.”', [(1, 8), (10, 15)]),
            ("glued_opener_after_letter_and_space_in_curly", '“Room 5” he said. Later, a ”no” came back.', [(1, 7)]),
        ]
        for label, text, expected in cases:
            with self.subTest(label=label):
                # Deadline: a reverse-scan off-by-one on `_paired_spans` (#651)
                # loops on the two EMPTY straight pairs below, and CI has no
                # per-test timeout. #651 no longer reaches them (the plain-pair
                # guard at the top raises IndexError first, so mutmut kills it
                # as an ordinary failure), but any other mutant that hangs on
                # an empty pair still fails within the deadline instead of
                # holding the shard.
                self.assertEqual(
                    expected,
                    _call_with_deadline(lambda: spoken_spans(text, "paired_quotes"),
                                        f"scanner boundary {label}"),
                )
        # Touching mixed primary spans must merge so an OTHER_PAIRED span crossing the seam stays inside primary.
        self.assertEqual([], _call_with_deadline(lambda: get_other_speech_spans('"‘a“"b’”', "paired_quotes"),
                                                 "touching mixed quote spans"))

    def test_ambiguous_german_english_boundary_roles(self):
        def spans_of(src, label):
            return _call_with_deadline(lambda: spoken_spans(src, "paired_quotes"), label)

        # Stray `„` followed by space, with no space before `“` (tests opener = de_stack[-1] + 1).
        src_space_after_de = "„ stray“Real English.”"
        self.assertEqual(["Real English."],
                         [src_space_after_de[a:b] for a, b in spans_of(src_space_after_de, "stray space after de")])
        # Later English quote in same segment with padded closer gap (left-only and right-only).
        src_left_pad = "„German.“ narration” and “English two”"
        self.assertEqual(["German.", "English two"],
                         [src_left_pad[a:b] for a, b in spans_of(src_left_pad, "padded left")])
        src_right_pad = "„German.“narration ” and “English two”"
        self.assertEqual(["German.", "English two"],
                         [src_right_pad[a:b] for a, b in spans_of(src_right_pad, "padded right")])
        # One-char and space-at-offset-2 English quotes after stray `„` with a later English quote.
        for src, expected in (
            ("„stray “A” and “B”", ["A", "B"]),
            ("„stray “a b” and “English”", ["a b", "English"]),
            ("„He said “X” to me.“", ["He said “X” to me."]),
            ('„He said “6" wide” to me.“', ['He said “6" wide” to me.']),
            ("„He said “it's ＂5＂ wide” to me.“ end", ["He said “it's ＂5＂ wide” to me."]),
            # The gap before the stray `”` is whitespace inside the pair, not
            # speakable text, so the span ends at the last word (#2470).
            ("„German “ ”", ["German"]),
            ("„“Hi”", []),
            ("„A.““Hi.”", ["A.", "Hi."]),
            ("„“Hi” end.“", ["“Hi” end."]),
            ("„“Hi” and “Bye”", ["Hi", "Bye"]),
            ("„stray “Hi” „Polish”", ["Hi", "Polish"]),
        ):
            with self.subTest(src=src):
                self.assertEqual(expected, [src[a:b] for a, b in spans_of(src, src)])
        # Used German openers must not be double-counted by the second German closer pass.
        self.assertIsNone(_call_with_deadline(
            lambda: detect_convention("\n\n".join("„Hi” there.“" for _ in range(3))), "double counted openers"))
        # German density threshold boundaries: 4 English + 1 German drops German; 5 English + 5 German keeps both.
        eng4_de1 = "\n\n".join(f"“E{i}.”" for i in range(4)) + "\n\n„D0.“"
        self.assertEqual([f"E{i}." for i in range(4)],
                         [eng4_de1[a:b] for a, b in spans_of(eng4_de1, "eng4_de1")])
        eng5_de5 = "\n\n".join(f"“E{i}.”" for i in range(5)) + "\n\n" + "\n\n".join(f"„D{i}.“" for i in range(5))
        self.assertEqual(10, len(spans_of(eng5_de5, "eng5_de5")))

    def test_shared_mark_scan_returns_the_whole_german_pair_without_looping(self):
        # Mutant #94 (`in ('"', '＂')` -> `not in` in next_english_mark) skips the
        # curly marks it exists to find and truncates this pair to `He said `.
        # This output assertion is the detection; the pre-existing linearity
        # test repeats it as a guard so the mutant cannot reach its spin.
        self.assertEqual(
            _SHARED_MARK_SCAN_SPANS,
            _call_with_deadline(lambda: spoken_spans(_SHARED_MARK_SCAN_SOURCE, "paired_quotes"),
                                "shared mark scan"),
        )

    def test_straight_pair_scan_skips_stray_openers_without_rescanning(self):
        # Mutant #671 (`index += 1` -> `index = 1` when no closer remains)
        # restarts the straight-quote scan at the second mark and invents a span
        # inside every gap between the real pairs, which also flips detection
        # from None to "paired_quotes". Asserted by output, not by a hang; the
        # reprise linearity test repeats the span check as a guard.
        _assert_straight_pair_scan_is_sane("straight pair scan")
        self.assertEqual(
            _STRAIGHT_PAIR_SCAN_SPANS,
            _call_with_deadline(lambda: spoken_spans(_STRAIGHT_PAIR_SCAN_SOURCE, "paired_quotes"),
                                "straight pair scan"),
        )
        self.assertIsNone(_call_with_deadline(lambda: detect_convention(_STRAIGHT_PAIR_SCAN_SOURCE),
                                              "straight pair detection"))

    def test_paragraph_start_and_odd_earlier_marks_boundaries(self):
        # 2 earlier plain marks (even) -> inch mark; 3 earlier plain marks (odd) -> reprise closer.
        even_two = '"A" "B" 5"'
        self.assertTrue(dialogue_spans.is_inch_mark(even_two, len(even_two) - 1, '"', False))
        odd_three = '"A" "B" "Ends 5"'
        self.assertFalse(dialogue_spans.is_inch_mark(odd_three, len(odd_three) - 1, '"', False))
        # Earlier digit-preceded mark is excluded from parity count, including at offset 1.
        with_inch = '"Board 6" ends 5"'
        self.assertFalse(dialogue_spans.is_inch_mark(with_inch, len(with_inch) - 1, '"', False))
        self.assertFalse(dialogue_spans.is_inch_mark('6" "5"', 5, '"', False))
        self.assertFalse(dialogue_spans.is_inch_mark('"" "5"', 5, '"', False))
        # Blank-line, CRLF, single-space blank, and non-blank newline boundaries in _paragraph_start / _ends_paragraph.
        for text, pos, expected in (
            ('"Part one.\n \t\n"Part two\nends 5"', 31, False),
            ('\n\n"Ends 5"', 9, False),
            ('"5"\n\nnext', 2, False),
            ('"\n\n"5"', 5, False),
            ('"a\r\n5"', 5, False),
            ('"a\nX\n5"', 6, False),
            ('"a\n x\n5"', 7, False),
            ('a"\n \n"5"', 7, False),
            ('"a\nX5"', 5, False),
            ('"Part one. A 12"\n\nNext', 15, False),
            ('"Part one. A 12"\n\n "Next"', 15, True),
            ('"6', 0, False),
            ('6" wide', 1, True),
        ):
            with self.subTest(text=text):
                self.assertEqual(expected, dialogue_spans.is_inch_mark(text, pos, '"', False))

    def test_inch_mark_with_both_german_closers_is_hashseed_independent(self):
        # Both closers in _CLOSERS_BY_OPENER["„"] (`“` and `”`) are tested individually and together
        # so `_next_plain_mark` / `_next_any_mark` do not depend on set iteration order.
        cases = [
            ('„Es ist 5" breit“, sagte er.', 9, '"', '„', True),
            ('„Es ist 5" breit”, sagte er.', 9, '"', '„', True),
            ('„Es ist 5" sagte er. „Gut."', 9, '"', '„', False),
            ('„Es ist 5" by 8”', 9, '"', '„', True),
            ('„Es ist 5" by 8“', 9, '"', '„', True),
            ('„It is 5" by 8“ 9”', 8, '"', '„', True),
            ('„Es ist 5" sagte er. 8”', 9, '"', '„', False),
            ('“It is 6” wide', 8, '”', '“', False),
        ]
        for text, pos, mark, opener, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(expected, dialogue_spans.is_inch_mark(text, pos, mark, True, opener=opener))
        # Self-paired inside-speech edge boundaries (EOF, newline, X, glued opener near EOF, space at -2).
        for text, pos, expected in (
            ('"Room 5" —".', 7, False),
            ('"6""', 2, True),
            ('"6"\nwide"', 2, False),
            ('"6"X wide"', 2, True),
            ('"It is 6" wide', 8, False),
            ('"It is 6" a"', 8, True),
        ):
            with self.subTest(text=text):
                self.assertEqual(expected, dialogue_spans.is_inch_mark(text, pos, '"', True))

    def test_different_mark_inside_self_paired_opener_judges_real_closer_by_shape(self):
        """#2398: a different inch mark inside `"` or `＂` is True when a closer-shaped end exists."""
        cases = [
            ('＂The board is 6" wide,＂ he said.', 15, '"', '＂', True),
            ('"The board is 6” wide," he said.', 15, '”', '"', True),
            ('＂The board is 6” wide,＂ he said.', 15, '”', '＂', True),
            ('"The board is 6＂ wide," he said.', 15, '＂', '"', True),
            ('"The board is 6” wide"', 15, '”', '"', True),
            ('＂The board is 6" wide＂', 15, '"', '＂', True),
            ('"The board is 6” by 8"', 15, '”', '"', True),
            # Opener-shaped or padded later self-paired mark cannot close this speech, so this mark closes.
            ('"It was 1945” he said. "Next speech."', 12, '”', '"', False),
            ('"It was 1945” he said. "5 people came."', 12, '”', '"', False),
            ('"It was 1945” he held a " thing.', 12, '”', '"', False),
            ('＂It was 1945" he said. ＂Next speech.＂', 12, '"', '＂', False),
            ('"Room 5” he said. —"No."', 7, '”', '"', False),
            # No later closer, or only digit-preceded closer with non-measurement tail.
            ('"The board is 6” wide', 15, '”', '"', False),
            ('"The board is 6” she said 8"', 15, '”', '"', False),
        ]
        for text, pos, mark, opener, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(
                    expected,
                    dialogue_spans.is_inch_mark(text, pos, mark, True, opener=opener),
                )

    def test_every_measurement_unit_and_link_is_recognized(self):
        units = (
            "wide", "long", "tall", "high", "deep", "thick", "thin", "broad",
            "across", "square", "cubic", "diameter", "radius",
            "inch", "inches", "foot", "feet", "ft", "cm", "mm", "meter", "meters",
            "metre", "metres", "kilometer", "kilometre", "mile", "miles", "pound",
            "pounds", "lb", "lbs", "oz", "kg", "gram", "grams", "g", "litre",
            "liter", "litres", "liters", "gallon", "gallons",
        )
        # This deliberately pins the private table: set equality kills every
        # constant mutant that drops or reorders a unit. Update this tuple (and
        # this comment) whenever a unit is legitimately added to _MEASURE_UNITS.
        self.assertEqual(set(units), set(dialogue_spans._MEASURE_UNITS))
        for unit in units:
            with self.subTest(unit=unit):
                self.assertTrue(dialogue_spans.is_measurement_continuation(f'6" {unit}', 1))
                self.assertTrue(dialogue_spans.is_measurement_continuation(f'6" {unit.upper()}"', 1))
                self.assertTrue(dialogue_spans.is_measurement_continuation(f'6" {unit}, 8"', 1))
                self.assertTrue(dialogue_spans.is_measurement_continuation(f'6" {unit} × 8"', 1))
                self.assertTrue(dialogue_spans.is_measurement_continuation(f'6" {unit} and 8"', 1))
                self.assertFalse(dialogue_spans.is_measurement_continuation(f'6" {unit} and 8 people', 1))
        for link in ("by", "x", "and", "to"):
            with self.subTest(link=link):
                self.assertTrue(dialogue_spans.is_measurement_continuation(f'6" {link} 8.5"', 1))
                self.assertTrue(dialogue_spans.is_measurement_continuation(f'6" {link.upper()} 8,5"', 1))
                self.assertFalse(dialogue_spans.is_measurement_continuation(f'6" {link} 8, next', 1))
        # Boundary cases for _number_ends_at, _number_ends_at_a_mark and _unit_word_ends_measurement.
        for text, expected in (
            ('6"', False),
            ('6"   ', False),
            ('6" unknown', False),
            ('6" by 8', False),
            ('6" by 8.', False),
            ('6" by 8X5"', False),
            ('6" by 8.a"', False),
            ('6" by 8a5"', False),
            ('6" and "', False),
            ('6" and foo"', False),
            ('6" and f"x', False),
            ('6" wide,8"', True),
            ('6" wide foo', False),
            ('6",8"', True),
        ):
            with self.subTest(text=text):
                self.assertEqual(expected, dialogue_spans.is_measurement_continuation(text, 1))


class SourceSpanFragmentVerificationTests(_ScannerTestCase):
    """Verify every guard and boundary in get_source_span_fragments."""

    def test_valid_partitions_at_zero_and_eof_and_with_whitespace_and_quotes(self):
        source = '“Alpha\t  beta”  X'
        spans = dialogue_spans.get_source_span_fragments(
            source, "Alpha beta X", [0, len(source)], ["Alpha", "beta", "X"])
        self.assertEqual([[1, 6], [9, 13], [16, 17]], spans)
        self.assertEqual(["Alpha", "beta", "X"], [source[a:b] for a, b in spans])

        # Non-zero start offset with tuple span and single-character fragments.
        prefixed = "PREFIX: A  B!"
        spans2 = dialogue_spans.get_source_span_fragments(
            prefixed, "A B!", (8, len(prefixed)), ["A", "B!"])
        self.assertEqual([[8, 9], [11, 13]], spans2)
        self.assertEqual(["A", "B!"], [prefixed[a:b] for a, b in spans2])
        # Collapsed spaces record the first space's offset, not the last.
        self.assertEqual(("a b", [0, 1, 3]), dialogue_spans._normalize_with_offsets("a  b"))

    def test_every_source_span_error_reason_code_and_fragment_number(self):
        explicit = dialogue_spans.SourceSpanError("invalid_span", fragment_number=2, entry_number=7)
        self.assertEqual(("invalid_span", 2, 7),
                         (explicit.reason_code, explicit.fragment_number, explicit.entry_number))

        def assert_error(expected_code, expected_fragment, *args):
            with self.assertRaises(dialogue_spans.SourceSpanError) as ctx:
                dialogue_spans.get_source_span_fragments(*args)
            self.assertEqual(expected_code, ctx.exception.reason_code)
            self.assertEqual(expected_fragment, ctx.exception.fragment_number)
            self.assertIsNone(ctx.exception.entry_number)

        assert_error("source_unavailable", 1, None, "Alpha", [0, 5], ["Alpha"])
        assert_error("source_unavailable", 1, 123, "Alpha", [0, 5], ["Alpha"])
        for bad_span in (None, "05", [0], [0, 2, 4], [0.0, 5], [0, True]):
            with self.subTest(bad_span=bad_span):
                assert_error("invalid_span", 1, "Alpha", "Alpha", bad_span, ["Alpha"])
        for oob in ([-1, 3], [0, 0], [3, 2], [0, 6]):
            with self.subTest(oob=oob):
                assert_error("span_out_of_bounds", 1, "Alpha", "Alpha", oob, ["Alpha"])
        assert_error("source_text_mismatch", 1, "   ", "", [0, 3], [""])
        assert_error("source_text_mismatch", 1, "Alpha", "Beta", [0, 5], ["Beta"])
        assert_error("fragment_partition_mismatch", 1, "Alpha beta", "Alpha beta", [0, 10], [])
        assert_error("fragment_partition_mismatch", 1, "Alpha beta", "Alpha beta", [0, 10], [""])
        assert_error("fragment_partition_mismatch", 1, "Alpha beta", "Alpha beta", [0, 10], ["Wrong", "beta"])
        assert_error("fragment_partition_mismatch", 2, "Alpha beta", "Alpha beta", [0, 10], ["Alpha", ""])
        assert_error("fragment_partition_mismatch", 2, "Alpha beta", "Alpha beta", [0, 10], ["Alpha", "gamma"])
        assert_error("fragment_partition_mismatch", 1, "Alpha beta", "Alpha beta", [0, 10], ["Al", "pha beta"])
        assert_error("fragment_partition_mismatch", 1, "Alpha beta", "Alpha beta", [0, 10], ["Alpha"])
        assert_error("fragment_partition_mismatch", 2, "Alpha beta gamma", "Alpha beta gamma", [0, 16], ["Alpha", "beta"])

        # Corrupt offsets trigger fragment_offsets_unverified.
        bad_offset_cases = [
            ("out_of_bounds", 1, "Alpha beta", ["Alpha", "beta"],
             ("Alpha beta", [0, 1, 2, 3, 99, 5, 6, 7, 8, 9])),
            ("reversed", 1, "Alpha beta", ["Alpha", "beta"],
             ("Alpha beta", [4, 1, 2, 3, 0, 5, 6, 7, 8, 9])),
            ("overlap_same_text", 2, "Alpha Alpha", ["Alpha", "Alpha"],
             ("Alpha Alpha", [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4])),
            ("wrong_slice", 1, "Alpha beta", ["Alpha", "beta"],
             ("Alpha beta", [1, 2, 3, 4, 5, 6, 6, 7, 8, 9])),
        ]
        for label, frag_num, src, frags, fake in bad_offset_cases:
            with self.subTest(label=label):
                with patch.object(dialogue_spans, "_normalize_with_offsets", return_value=fake):
                    assert_error("fragment_offsets_unverified", frag_num,
                                 src, src, [0, len(src)], frags)


class OutputContractThresholdAndNullDefaultTests(_ScannerTestCase):
    """Pin report keys/counters, label thresholds, and None/empty defaults."""

    def test_apply_dialogue_map_full_result_dict_for_unmarked_dash_and_paired_scripts(self):
        unmarked = apply_dialogue_map([{"speaker": "ALICE", "text": "Plain."}], "Plain narration.")
        self.assertEqual({
            "entries": [{"speaker": "ALICE", "text": "Plain."}],
            "convention": None,
            "located": 0,
            "spoken": 0,
            "ambiguous": 0,
            "speaker_changes": [],
            "narration_changes": [],
        }, unmarked)

        dash_source = (
            "\n\n".join(f"— Line {i}." for i in range(5))
            + "\n\nNarration walked on.\n\nThey stopped. — Wait, — Anna said.\n\n“Quoted.”"
        )
        dash_entries = [
            {"speaker": "ANNA", "text": "Line 0."},
            {"speaker": "ANNA", "text": "Wait,"},
            {"speaker": "ANNA", "text": "Quoted."},
            {"speaker": "ANNA", "text": "Narration walked on."},
            {"speaker": "ANNA", "text": "Not in source."},
        ]
        with self.assertLogs("dialogue_spans", "WARNING") as logs:
            dash_result = apply_dialogue_map(dash_entries, dash_source)
        self.assertEqual(
            {"entries", "convention", "located", "spoken", "ambiguous", "speaker_changes", "narration_changes"},
            set(dash_result.keys()),
        )
        self.assertEqual("dash_lines", dash_result["convention"])
        self.assertEqual(4, dash_result["located"])
        self.assertEqual(1, dash_result["spoken"])
        self.assertEqual(2, dash_result["ambiguous"])
        self.assertEqual([], dash_result["speaker_changes"])
        self.assertEqual([{"type": "source_narration", "before": "ANNA", "after": "NARRATOR"}],
                         dash_result["narration_changes"])
        self.assertEqual("interior_dash_turn", dash_result["entries"][1]["dialogue_ambiguity"])
        self.assertEqual("other_convention", dash_result["entries"][2]["dialogue_ambiguity"])
        self.assertNotIn("spoken", dash_result["entries"][1])
        self.assertNotIn("source_span", dash_result["entries"][4])
        # Counts and kinds are the contract; the sentence's wording is not
        # (#2364 does not action message prose). The prefix pins the literal as a
        # whole (a wrapped or replaced literal changes it) and the parenthetical
        # pins the counts/kinds; the trailing sentence can be reworded freely.
        self.assertEqual(1, len(logs.output))
        self.assertRegex(logs.output[0], r"^WARNING:dialogue_spans:Dialogue map: ")
        self.assertIn("(1 interior_dash_turn, 1 other_convention)", logs.output[0])

        paired_source = (
            "\n\n".join(f"Alice “Spoken {i}.”" for i in range(5))
            + "\n\nPlain tag.\n\n‘Secondary speech.’"
        )
        paired_entries = [
            {"speaker": "WRONG", "text": "Spoken 0."},
            {"speaker": "BOB", "text": "Plain tag."},
            {"speaker": "BOB", "text": "Secondary speech."},
            {"speaker": "BOB", "text": "Unlocated line.", "spoken": True,
             "source_span": [0, 1], "source_speaker": "OLD", "dialogue_ambiguity": "stale"},
        ]
        with self.assertLogs("dialogue_spans", "WARNING") as logs2:
            paired_result = apply_dialogue_map(paired_entries, paired_source, speaker_names=["ALICE"])
        self.assertEqual("paired_quotes", paired_result["convention"])
        self.assertEqual(3, paired_result["located"])
        self.assertEqual(1, paired_result["spoken"])
        self.assertEqual(1, paired_result["ambiguous"])
        self.assertEqual([{"type": "printed_speaker_label", "before": "WRONG", "after": "ALICE"}],
                         paired_result["speaker_changes"])
        self.assertEqual([{"type": "source_narration", "before": "BOB", "after": "NARRATOR"}],
                         paired_result["narration_changes"])
        self.assertEqual("other_convention", paired_result["entries"][2]["dialogue_ambiguity"])
        self.assertEqual({"speaker": "BOB", "text": "Unlocated line."}, paired_result["entries"][3])
        self.assertIn("1 other_convention", logs2.output[0])

    def test_speaker_labels_and_uses_speaker_labels_thresholds_and_non_string_names(self):
        two_lines = "\n".join(f"Alice “Line {i}.”" for i in range(2))
        three_lines = "\n".join(f"Alice “Line {i}.”" for i in range(3))
        self.assertEqual([], speaker_labels(two_lines, speaker_names=["ALICE"]))
        self.assertEqual(3, len(speaker_labels(three_lines, speaker_names=[None, 42, "", "  ", "ALICE"])))
        self.assertEqual(2, len(speaker_labels(two_lines, minimum_repeats=2, speaker_names=["ALICE"])))
        self.assertEqual([], speaker_labels("Alice “Only one.”", minimum_repeats=2, speaker_names=["ALICE"]))
        self.assertFalse(uses_speaker_labels("Plain narration with no quotes.", speaker_names=["ALICE"]))
        # Exact default threshold 0.3: 3/10 is True, 3/11 is False.
        ten_spans = three_lines + "\n" + "\n".join(f"“Unlabelled {i}.”" for i in range(7))
        eleven_spans = three_lines + "\n" + "\n".join(f"“Unlabelled {i}.”" for i in range(8))
        self.assertTrue(uses_speaker_labels(ten_spans, speaker_names=["ALICE"]))
        self.assertFalse(uses_speaker_labels(eleven_spans, speaker_names=["ALICE"]))
        whitespace_pairs = three_lines + "\n" + "“ ”\n" * 8
        self.assertEqual(3, len(spoken_spans(whitespace_pairs)))
        self.assertFalse(uses_speaker_labels(whitespace_pairs, speaker_names=["ALICE"]))
        six_spans = three_lines + "\n" + "\n".join(f"“Unlabelled {i}.”" for i in range(3))
        seven_spans = three_lines + "\n" + "\n".join(f"“Unlabelled {i}.”" for i in range(4))
        self.assertTrue(uses_speaker_labels(six_spans, threshold=0.5, speaker_names=["ALICE"]))
        self.assertFalse(uses_speaker_labels(seven_spans, threshold=0.5, speaker_names=["ALICE"]))

    def test_none_missing_and_empty_defaults_never_introduce_sentinels(self):
        # Include literal "XXXX" in the source so any "" -> "XXXX" mutation becomes observable.
        source = "\n\n".join(f"XXXX “Line {i}.”" for i in range(5)) + "\n\n“XXXX”"
        entries = [
            {"speaker": None, "text": ""},
            {"speaker": None},
            {},
            {"speaker": "", "text": "Line 0."},
        ]
        marked = mark_entries(entries, source, "paired_quotes")
        for row in marked[:3]:
            self.assertNotIn("source_span", row)
            self.assertNotIn("spoken", row)
            self.assertNotIn("source_speaker", row)
        self.assertTrue(marked[3]["spoken"])
        self.assertNotIn("source_speaker", marked[3])

        # Also exercise the Aho-Corasick fallback path with a missing text key.
        out_of_order = [{"text": "Line 4."}, {}, {"text": "Line 0."}]
        marked_ooo = mark_entries(out_of_order, source, "paired_quotes")
        self.assertNotIn("source_span", marked_ooo[1])
        self.assertTrue(marked_ooo[2]["spoken"])

        # None / missing speaker in apply_source_speakers and apply_source_narration records "" as before.
        fixed_sp, sp_changes = apply_source_speakers([
            {"speaker": None, "text": "Hi", "source_speaker": "Alice"},
            {"text": "Hi", "source_speaker": "Bob"},
        ])
        self.assertEqual(["ALICE", "BOB"], [r["speaker"] for r in fixed_sp])
        self.assertEqual([
            {"type": "printed_speaker_label", "before": "", "after": "ALICE"},
            {"type": "printed_speaker_label", "before": "", "after": "BOB"},
        ], sp_changes)

        fixed_nar, nar_changes = apply_source_narration([
            {"speaker": None, "text": "Walked.", "spoken": False},
            {"text": "Ran.", "spoken": False},
        ])
        self.assertEqual(["NARRATOR", "NARRATOR"], [r["speaker"] for r in fixed_nar])
        self.assertEqual([
            {"type": "source_narration", "before": "", "after": "NARRATOR"},
            {"type": "source_narration", "before": "", "after": "NARRATOR"},
        ], nar_changes)

        self.assertEqual("", dialogue_spans._normalize(None))
        self.assertEqual(("", []), dialogue_spans._normalize_with_offsets(None))
        # Non-silent leading letter X must not be skipped before a speaker label.
        self.assertEqual([], speaker_labels("\n".join(f"XAlice “Line {i}.”" for i in range(4)),
                                            speaker_names=["ALICE"]))
        # Printed label with a space right after the opening quote uses entry_start - 2.
        padded_label_src = "\n".join(f"Alice “ Line {i}.”" for i in range(5))
        padded_marked = mark_entries([{"speaker": "WRONG", "text": "Line 0."}],
                                     padded_label_src, "paired_quotes", speaker_names=["ALICE"])
        self.assertEqual("Alice", padded_marked[0].get("source_speaker"))

    def test_mark_entries_cursor_boundary_and_touching_span_exclusivity(self):
        # Cursor starts at 0 so the first duplicate at offset 0 is matched first.
        dup_zero = mark_entries([{"text": "First."}], "“First.” “First.”", "paired_quotes")
        self.assertEqual([1, 7], dup_zero[0]["source_span"])
        # Cursor advances past needle so the following occurrence is picked, not an earlier one.
        fwd = mark_entries([{"text": "AAA"}, {"text": "B"}], "“X” “B” “AAA” “B”", "paired_quotes")
        self.assertEqual([15, 16], fwd[1]["source_span"])
        # Out-of-order fallback respects bisect_left(occurrences, cursor) and used-position exclusion.
        bisected = mark_entries(
            [{"text": "Late."}, {"text": "Mid."}, {"text": "Oh."}],
            "“Oh.” “Mid.” “Oh.” “Late.” “Oh.”",
            "paired_quotes",
        )
        self.assertEqual([14, 17], bisected[2]["source_span"])
        distinct = mark_entries(
            [{"text": "Oh."}, {"text": "Late."}, {"text": "Mid."}, {"text": "Oh."}],
            "“Mid.” “Oh.” “Late.” “Oh.”",
            "paired_quotes",
        )
        self.assertEqual([8, 11], distinct[0]["source_span"])
        self.assertEqual([22, 25], distinct[3]["source_span"])
        # Entries merely touching a spoken, interior-dash, or other-speech boundary do not overlap it.
        touch_spoken = mark_entries([{"text": "«"}, {"text": "»"}], "«Hello.»", "paired_quotes")
        self.assertFalse(touch_spoken[0]["spoken"])
        self.assertFalse(touch_spoken[1]["spoken"])
        touch_ambig = mark_entries(
            [{"text": "—"}, {"text": "No,"}, {"text": "— Anna said."}],
            "They arrived. —No, — Anna said.",
            "dash_lines",
        )
        self.assertFalse(touch_ambig[0]["spoken"])
        self.assertEqual("interior_dash_turn", touch_ambig[1]["dialogue_ambiguity"])
        self.assertFalse(touch_ambig[2]["spoken"])
        touch_other = mark_entries(
            [{"text": "He said ‘"}, {"text": "Hi"}, {"text": "’ softly."}],
            "He said ‘Hi’ softly.",
            "paired_quotes",
        )
        self.assertFalse(touch_other[0]["spoken"])
        self.assertEqual("other_convention", touch_other[1]["dialogue_ambiguity"])
        self.assertFalse(touch_other[2]["spoken"])


class AhoCorasickMatchPositionsTests(_ScannerTestCase):
    """Exercise failure links, dictionary suffix outputs and repeated needles."""

    def test_suffix_failure_links_and_repeated_needles_exact_positions(self):
        self.assertEqual(
            {"he": [2, 11, 17], "she": [1, 16], "his": [7], "hers": [2, 11]},
            dialogue_spans.get_source_match_positions("ushers his hers she", ["he", "she", "his", "hers"]),
        )
        # Repeated needle and empty needle in the same call.
        self.assertEqual(
            {"he": [2, 11, 17], "she": [1, 16], "his": [7], "hers": [2, 11]},
            dialogue_spans.get_source_match_positions(
                "ushers his hers she", ["he", "she", "his", "hers", "he", ""]),
        )
        # Multi-hop failure links and chained output links.
        self.assertEqual(
            {"a": [0, 4], "ab": [0, 4], "bab": [], "bc": [1], "bca": [], "c": [2, 3], "caa": []},
            dialogue_spans.get_source_match_positions("abccab", ["a", "ab", "bab", "bc", "bca", "c", "caa"]),
        )
        self.assertEqual(
            {"abcd": [0], "bcd": [1], "cd": [2], "d": [3], "bce": [7]},
            dialogue_spans.get_source_match_positions("abcde abce", ["abcd", "bcd", "cd", "d", "bce"]),
        )
        # Mismatches and start state must return to root node 0, never node 1.
        self.assertEqual({"he": [], "xy": [0]}, dialogue_spans.get_source_match_positions("xye", ["he", "xy"]))
        self.assertEqual({"he": [], "xy": []}, dialogue_spans.get_source_match_positions("e", ["he", "xy"]))
        self.assertEqual({"he": [], "xy": []}, dialogue_spans.get_source_match_positions("ze", ["he", "xy"]))
        self.assertEqual({"he": []}, dialogue_spans.get_source_match_positions("", ["he"]))


def _spoken_texts(source):
    return [source[a:b] for a, b in spoken_spans(source, "paired_quotes")]


class QuoteLineBreakRegionTests(_ScannerTestCase):
    """#2507: OCR quote damage is repaired only where the old pairing visibly fails.

    The repair reads a group of paragraphs differently only when the old
    pairing leaves one of its marks unpaired, or an unpaired curly mark owns
    one of its straight marks. Every other paragraph keeps the old spans.
    """

    PREFIXES = ("", "He nodded. ", "He nodded.\n\n", "He nodded.\r\n\r\n")
    LINE_BREAKS = ("\n", "\r", "\r\n")

    def test_an_unclosed_distinct_opener_does_not_take_the_next_lines_closer(self):
        for prefix in self.PREFIXES:
            for opener, closer in [pair for pair in dialogue_spans.PAIRED
                                   if pair[0] != pair[1]]:
                for nl in self.LINE_BREAKS:
                    source = (f"{prefix}{opener}Hello{nl}Then she said "
                              f"{opener}Goodbye{closer} and left.")
                    with self.subTest(source=source):
                        self.assertEqual(["Goodbye"], _spoken_texts(source))

    def test_a_curly_mark_printed_straight_does_not_pair_across_the_line(self):
        for prefix in self.PREFIXES:
            for nl in self.LINE_BREAKS:
                for source in (f'{prefix}“He said hello" she replied.{nl}"Wait," he said.',
                               f'{prefix}“He said hello"{nl}"Wait," she replied.',
                               f'{prefix}"He said hello” she replied.{nl}"Wait," he said.'):
                    with self.subTest(source=source):
                        self.assertEqual(["Wait,"], _spoken_texts(source))

    def test_a_crlf_hard_wrap_is_a_line_not_a_paragraph(self):
        for source, expected in (
            ('He turned. "I have been thinking about it\r\nand we should leave," he said. "Come?"',
             ["I have been thinking about it\r\nand we should leave,", "Come?"]),
            ("“Hello\r\nworld,” he said.", ["Hello\r\nworld,"]),
        ):
            with self.subTest(source=source):
                self.assertEqual(expected, _spoken_texts(source))

    def test_straight_text_with_one_paragraph_per_line_reopens_at_the_line(self):
        # Five marks: the old pairing closes the first speech at the reopening
        # and voices the narration after it.
        for prefix in ("", "He nodded.\n\n", '"One," he said.\n'):
            source = f'{prefix}"First para.\n"Second para," he said. Then "Hi," she said.'
            expected = ["One,"] if prefix.startswith('"') else []
            with self.subTest(source=source):
                self.assertEqual(expected + ['First para.\n"Second para,', "Hi,"],
                                 _spoken_texts(source))

    def test_a_nested_quote_in_a_wrapped_speech_keeps_the_outer_speech(self):
        # Depth pairing keeps the inner quotation inside the outer speech (#3868/#3870).
        for prefix in self.PREFIXES:
            for nl in self.LINE_BREAKS:
                source = f'{prefix}"I told him{nl}that "run" was all." She left.'
                with self.subTest(source=source):
                    self.assertEqual([f'I told him{nl}that "run" was all.'], _spoken_texts(source))
        for source, expected in (
            ('He nodded.\n\n"I told him that "run" was all." She left.',
             ['I told him that "run" was all.']),
            ('"He said hello\nThen she said "Wait," and left.',
             ["Wait,"]),
        ):
            with self.subTest(source=source):
                self.assertEqual(expected, _spoken_texts(source))

    def test_a_nested_distinct_quote_keeps_the_outer_speech_at_a_paragraph_start(self):
        # Round 3 Low 1: the same text after a blank line, after narration in
        # the paragraph and at offset 0 gives the same outer speech.
        for prefix in self.PREFIXES + ("Il dit :\n\n",):
            for nl in self.LINE_BREAKS:
                for source, expected in (
                    (f"{prefix}«Je lui ai dit que le mot{nl}n'était pas «courir» mais «marcher»,» dit-elle.",
                     [f"Je lui ai dit que le mot{nl}n'était pas «courir", "marcher"]),
                    (f"{prefix}“I told him{nl}that “run” was all.” She left.",
                     [f"I told him{nl}that “run"]),
                    (f"{prefix}„Ich sagte ihm,{nl}das Wort sei „laufen“ gewesen.“ Sie ging.",
                     [f"Ich sagte ihm,{nl}das Wort sei „laufen"]),
                ):
                    with self.subTest(source=source):
                        self.assertEqual(expected, _spoken_texts(source))

    def test_a_repair_stays_inside_the_paragraph_that_fails(self):
        for source, expected in (
            ('He nodded. "I told him\nthat "run" was all." She left.\n\n'
             '“He said hello" she replied.\n"Wait," he said.',
             ['I told him\nthat "run" was all.', "Wait,"]),
            ("Il hocha la tête.\n\n«Je lui ai dit que le mot\nn'était pas «courir» mais "
             "«marcher»,» dit-elle.\n\n«Bonjour\nPuis elle dit «Adieu» et partit.",
             ["Je lui ai dit que le mot\nn'était pas «courir", "marcher", "Adieu"]),
        ):
            with self.subTest(source=source):
                self.assertEqual(expected, _spoken_texts(source))

    def test_a_damaged_paragraph_leaves_a_paragraph_the_old_pairing_reads_alone(self):
        # The first paragraph nests a quote at a line start. The old pairing
        # reads it right; reading each line start as a reopening pairs it
        # wrongly but completely, so a damaged paragraph in the same run must
        # not carry that reading into it.
        consistent = '"You told me\n"never" before," she said,\n"and I believed you."'
        old_spans = ['You told me\n"never" before,', "and I believed you."]
        between = '\n\n"Yes," he said.\n\n"No," she said.'
        for damaged, repaired in (
            ('"Wait for me,\n"Come back," he said.', ['Wait for me,\n"Come back,']),
            ('“He said hello" she replied.\n"Wait," he said.', ["Wait,"]),
            ('"He said hello” she replied.\n"Wait," he said.', ["Wait,"]),
        ):
            for source, expected in (
                (f"{consistent}\n\n{damaged}", old_spans + repaired),
                (f"{consistent}{between}\n\n{damaged}", old_spans + ["Yes,", "No,"] + repaired),
                (f"{damaged}{between}\n\n{consistent}", repaired + ["Yes,", "No,"] + old_spans),
            ):
                with self.subTest(source=source):
                    self.assertEqual(expected, _spoken_texts(source))
        # An owned straight mark the old pairing leaves unpaired is repaired by
        # dropping it, so it does not make its paragraph fail.
        source = f'{consistent} He paused. “He said hello" she replied.'
        self.assertEqual(old_spans, _spoken_texts(source))

    def test_a_nested_term_survives_a_wrap_and_a_later_dangling_opener(self):
        for nl in ("\n", "\r\n"):
            prefix = f'"You told me{nl}"never" before," she said. "And I was sure of it.'
            for tail in ('Narration here.', '"But then I saw you," she said.'):
                source = prefix + nl * 2 + tail
                expected = [f'You told me{nl}"never" before,']
                if tail.startswith('"'):
                    expected.append(f'And I was sure of it.{nl}{nl}"But then I saw you,')
                with self.subTest(source=source):
                    self.assertEqual(expected, _spoken_texts(source))

    def test_a_verse_is_not_a_nested_term_when_the_next_marks_are_damaged(self):
        verse = 'One\n"Two\n"Three'
        for tail, rest in (('\n“Wait!" she said. "Go," he said.', ['Go,']),
                           ('"\n\n"Go," he said.', ['Go,']),
                           ('" Go"', ['Go'])):
            source = f'"{verse}" she sang.{tail}'
            with self.subTest(source=source):
                self.assertEqual([verse] + rest, _spoken_texts(source))

    def test_a_nested_term_ends_the_run_of_verse_openers(self):
        source = '"Wait.\n"—she said.\n"Say\n"now" again," he said. "Go'
        self.assertEqual(['Wait.', 'Say\n"now" again,'], _spoken_texts(source))

    def test_a_crlf_reopening_keeps_the_first_paragraph_before_another_speech(self):
        speech = 'Then\r\nwe stopped.\r\n\r\n"Then we stopped!'
        for tail, expected in (
                ('"Bring the lamp “21” before?" St.\r\nClair said.', ['Bring the lamp “21” before?']),
                ('"Say\r\n"now" again," he said. "Go', ['Say\r\n"now" again,'])):
            source = f'"{speech}" he sang.\r\n{tail}'
            with self.subTest(source=source):
                self.assertEqual([speech] + expected, _spoken_texts(source))

    def test_a_curly_reopening_cannot_borrow_a_later_speech_closer(self):
        self.assertEqual(['Wait.\n\n“Go'], _spoken_texts('"Wait.\n\n“Go" she said.'))
        self.assertEqual(['Oh.'], _spoken_texts('"Wait.\n\n“Oh.” I said “Go" she said.'))

    def test_damaged_marks_before_verse_keep_all_three_lines_and_the_tag(self):
        # The first closer is missing and the next is mismatched. The
        # recovered speech still includes both tags, but loses no verse.
        speech = ('Go home now! she said. "Look at the sky,” Tom asked.\n\n'
                  '"We waited all night\n"We waited all night\n"We waited all night')
        self.assertEqual([speech], _spoken_texts(f'"{speech}" she\nsang.'))

    def test_a_damaged_continuation_keeps_the_completed_pairs_before_it(self):
        prefix = '"You told me\n"never" before," she said. "And I was sure of it.'
        for middle in ('', '\n\n"And more of it.'):
            for damaged in ('"But then I saw you” she said.', '“But then I saw you" she said.'):
                source = f'{prefix}{middle}\n\n{damaged}\n\n"Go," he said.'
                with self.subTest(source=source):
                    spoken = _spoken_texts(source)
                    expected = ['You told me\n"never" before,']
                    expected.append(f'And I was sure of it.{middle}\n\n{damaged[0]}But then I saw you')
                    self.assertEqual(expected + ["Go,"], spoken)

    def test_a_damaged_continuation_can_have_no_earlier_pair(self):
        for opening, closing in (('"', '”'), ('“', '"')):
            source = f'"More.\n\n{opening}Q{closing} x.'
            self.assertEqual([f'More.\n\n{opening}Q'], _spoken_texts(source))

    def test_a_line_start_mark_inside_a_paragraph_can_end_the_continuation(self):
        # Both line starts reopen. Neither reporting tag is speech.
        source = '"One,\n"two" she said. "Three.\n"Four.\n\n"Five” he said.'
        self.assertEqual(['One,\n"two', 'Three.\n"Four.\n\n"Five'], _spoken_texts(source))

    def test_the_nested_prefix_ends_before_the_continuation(self):
        # Pin today's reading on a mark-heavy line.
        source = '"a "b”\n"c\n"more\n\n "” x.'
        self.assertEqual(['a', 'c'], _spoken_texts(source))

    def test_a_mismatched_continuation_needs_no_nested_line(self):
        for later in ('', '\n\n"Go," he said.'):
            source = '"x" y "z.\n\n"Q” he said.' + later
            self.assertEqual(['x', 'z.\n\n"Q'] + (['Go,'] if later else []), _spoken_texts(source))
        self.assertEqual(['x', 'Go,'], _spoken_texts('"x" y "z.\n\nNarration.\n\n"Go," he said.'))

    def test_the_tail_itself_cannot_count_as_an_earlier_closer(self):
        source = '"Q\n"R" s. "T\n\n "m” n "o" p'
        self.assertEqual(['Q\n"R', 'T\n\n "m', 'o'], _spoken_texts(source))

    def test_a_straight_mark_claimed_by_a_curly_quote_cannot_start_a_continuation(self):
        source = '"A\n"b" c. "D "e”\n\n "m” n "o" p'
        self.assertEqual(['A\n"b', 'o'], _spoken_texts(source))

    def test_the_first_claimed_reopening_stops_the_speech_before_the_second(self):
        source = '"A,\n"n" b," she said. "C.\n\n"Q”\n\n"But” she said.'
        self.assertEqual(['A,\n"n" b,', 'C.\n\n"Q'], _spoken_texts(source))

    def test_a_final_straight_closer_needs_no_mark_after_it(self):
        # The final straight mark closes the curly quote. Looking for
        # another closer would read past the end of the mark list.
        source = ('a "b\n"c" d "e\n \n"But she said.\n \n'
                  '"V\n"V\n"V" she sang. "T.\n \n“But" x.')
        self.assertEqual(['b\n"c', 'e\n \n"But she said.\n \n"V\n"V\n"V', 'T.\n \n“But'], _spoken_texts(source))

    def test_a_nested_line_repair_keeps_the_paragraph_reopening(self):
        source = ('"A first para.\n\n"Second para\n"quoted" end," she said. '
                  '"Third.\n\n"But then” x.\n\n"Go," he said.')
        self.assertEqual(['A first para.\n\n"Second para\n"quoted" end,', 'Third.\n\n"But then', 'Go,'],
                         _spoken_texts(source))

    def test_a_nested_line_repair_leaves_earlier_verse_alone(self):
        source = ('"V\n"V\n"V\n\n"You told me\n"never" before," she said. '
                  '"And sure.\n\n"But then” x.\n\n"Go," he said.')
        self.assertEqual(['V\n"V\n"V\n\n"You told me\n"never" before,', 'And sure.\n\n"But then', 'Go,'],
                         _spoken_texts(source))

    def test_a_continuation_repair_stops_at_intervening_narration(self):
        # The unclosed C cannot change the completed pairs before it.
        source = ('Narration here.\n \n"A,\n"n" b," she said. "C.\n \n'
                  'Narration here.\n \n"But” she said.\n \n“Q,” he said.')
        self.assertEqual(['A,\n"n" b,', 'Q,'], _spoken_texts(source))

    def test_a_line_start_closer_can_be_a_reopening(self):
        source = '"x" y\n"a\n"b c. "T.\n\n"But” s.\n\n"Go," he said.'
        self.assertEqual(['x', 'a\n"b c.', 'Go,'], _spoken_texts(source))

    def test_a_mid_paragraph_curly_opener_is_not_a_reopening(self):
        # The mid-paragraph curly opener cannot end the earlier pairs.
        source = '"A\n"n" b," she said. "C.\n\n"x “But" she said.\n\n"Go," he said.'
        self.assertEqual(['A\n"n" b,', 'C.\n\n"x “But', 'Go,'], _spoken_texts(source))
        rows = [{"text": t, "speaker": "AVA"} for t in ("she said.", "But", "she said.", "Go,")]
        mapped, changes = apply_source_narration(mark_entries(rows, source, "paired_quotes"))
        self.assertEqual(["NARRATOR", "AVA", "NARRATOR", "AVA"], [r["speaker"] for r in mapped])
        self.assertEqual(2, len(changes))
        self.assertEqual(source.rindex("she said."), mapped[2]["source_span"][0])

    def test_mixed_close_depends_on_the_earlier_pairs_and_outside_text(self):
        lead = '"A\n"n" b," she said. '
        speech = '"The crane lurched.\n\n"Then I heard “Run!"'
        reply = '\n\n"Step back!" he said.'
        tag = ' she whispered.'
        self.assertEqual(['A\n"n" b,', speech[1:-1], 'Step back!'], _spoken_texts(lead + speech + tag + reply))
        # #3384 item 5: without earlier straight pairs, a mixed-mark report
        # releases only for the strict closed pattern (pronoun/title or
        # corroborated name + core verb + terminal punctuation).
        fronted_stateless = speech + ' she replied.' + '\n\n"Step back!"'
        self.assertEqual([speech[1:-1], 'Step back!'], _spoken_texts(fronted_stateless))
        fronted = speech + ' Rosa replied.' + '\n\n"Step back!"'
        self.assertEqual([speech[1:-1], 'Step back!'],
                         [fronted[a:b] for a, b in spoken_spans(fronted, "paired_quotes", speaker_names=("Rosa",))])
        # Raw bounds read the same names.
        self.assertEqual(spoken_spans(fronted, "paired_quotes", speaker_names=("Rosa",)),
                         spoken_spans(fronted, "paired_quotes", speaker_names=("Rosa",), strip_edges=False))
        fronted_manner = speech + ' In a whisper, Rosa replied.' + '\n\n"Step back!"'
        self.assertEqual([fronted_manner[1:-1]], _spoken_texts(fronted_manner))
        nested = lead + speech + '\n\n"and keep running." she said.'
        self.assertEqual(['A\n"n" b,', speech[1:] + '\n\n"and keep running.'], _spoken_texts(nested))

    def test_mixed_close_does_not_vote_in_convention_detection(self):
        base = '"A\n"n" b," she said. "C.\n\n"x “But" she said.\n\n"Go," he said.'
        for anchor, prefix, expected in (
                (' "One."', "", None),
                (' "One." "Two."', "ROSA: ", "label_lines"),
                (' "One." "Two."', "— ", "dash_lines"),
                (' "One." "Two."', "", "paired_quotes")):
            with self.subTest(expected=expected):
                lines = [f"Call the pilot {i}." for i in range(6)] if prefix else []
                source = base + anchor + "\n\n" + "\n".join(prefix + t for t in lines)
                rows = [dict(text=t, speaker="ROSA") for t in ["she said.", "she said.", *lines]]
                result = apply_dialogue_map(rows, source)
                self.assertEqual(expected, result["convention"])
                after = result["entries"]
                if expected is None:
                    self.assertEqual(rows, after)
                elif expected == "paired_quotes":
                    self.assertEqual("NARRATOR", after[1]["speaker"])
                    self.assertEqual([35, 44], after[1]["source_span"])
                else:
                    self.assertIsNone(after[1].get("spoken"))
                    self.assertEqual("ROSA", after[1]["speaker"])
                    for row in after[2:]:
                        self.assertIs(row["spoken"], True)
                        self.assertEqual("ROSA", row["speaker"])
                        self.assertEqual(row["text"], source[slice(*row["source_span"])])

        # Splitting the report early would also turn a tied low-high
        # convention into a minority and discard these unrelated pairs.
        source = base + "\n\n„Eins.“ „Zwei.“ „Drei.“"
        self.assertEqual(["Eins.", "Zwei.", "Drei."], _spoken_texts(source)[-3:])

    def test_mixed_close_requires_a_report_and_an_independent_turn(self):
        lead = '"A\n"n" b," she said. '
        speech = '"The tide was rising.\n\n"I could see the “reef"'
        for suffix, reply, release in (
                # #3092 + #3383 + #3384: evidenced reporting shapes release,
                # while object/name phrases and non-reports stay unsplit.
                ("she whispered.", "Turn north,", True),
                ("they asked.", "Turn north,", True),
                ("she murmured softly.", "Turn north,", False),
                ("she murmured quietly.", "Turn north,", False),
                ("she called Sally.", "Turn north,", False),
                ("she called family.", "Turn north,", False),
                ("With a sigh, she called Lily.", "Turn north,", False),
                # #3384 items 3 and 4: caseless replies and stacked punctuation release.
                ("she said.", "快走。", True),
                ("she said?!", "Turn north,", True),
                # Precision-first: manner prefixes and uncorroborated bare names keep main.
                ("With a sigh, she said.", "Turn north,", False),
                ("With a nod, Mr. Vale replied.", "Turn north,", False),
                ("In a whisper, she replied.", "Turn north,", False),
                ("Noor said.", "Turn north,", False),
                ("sagte Nein.", "Turn north,", False),
                ("In a whisper, repeated Password.", "Turn north,", False),
                ("just off the bow.", "Turn north,", False),
                ("very clearly,", "beneath the water,", False),
                ("she said.", "beneath the water,", False),
                ("she said, and we left.", "Turn north,", False),
                ("she said. I kept moving.", "Turn north,", False),
                ("she said,", "Turn north,", False)):
            with self.subTest(suffix=suffix, reply=reply):
                body = speech + " " + suffix + '\n\n"' + reply + '"'
                source = lead + body + ' he said.'
                expected = [speech[1:-1], reply] if release else [body[1:-1]]
                self.assertEqual(['A\n"n" b,'] + expected, _spoken_texts(source))
                _, row = mark_entries([dict(text=t, speaker="ADA") for t in ("reef", suffix)],
                                      source, "paired_quotes")
                self.assertIs(row["spoken"], not release)
                self.assertEqual(source.rindex(suffix), row["source_span"][0])

        for clause in ("she called Sally.", "she called family.", "In a whisper, she called Lily."):
            self.assertFalse(dialogue_spans.is_quote_reporting_tag(clause), clause)

    def test_mixed_close_checks_the_object_and_the_reply_before_allowing_cuts(self):
        from badigadi_source_chunks import _safe_cut_points

        lead = '"Oh\n"m" Fine," Nell said. "Wait at the ferry.\n\n"The “rigging" '
        for tag, reply, tail, release in (
                ("she said.", "West Pier", " was the heading.", False),
                ("she said.", "Low Tide", " is the name carved into the beam.", False),
                ("she said.", "Stop!", " was printed above it.", False),
                ("she said.", "Lift the gate,", " she called 911.", False),
                ("she called 911.", "Lift the gate,", " Ora said.", False),
                ("she called #.", "Lift the gate,", " Ora said.", False),
                ("she called Sally.", "Lift the gate,", " Ora said.", False),
                ("she called quietly.", "Lift the gate,", " he said.", False),
                ("she said.", "Lift the gate,", " Ora said.", False),
                ("she said.", "Lift the gate,", " Mr. Vale said.", True),
                ("she said.", "Lift the gate,", " he said.", True),
                ("she said.", "Lift the gate!", "", True),
                ("she said.", "Lift the gate!", ' "Hurry!"', True)):
            with self.subTest(tag=tag, reply=reply, tail=tail):
                source = lead + tag + '\n\n"' + reply + '"' + tail + '\n\n"One." "Two." "Three."'
                rows = [dict(text=t, speaker="IRIS") for t in ("The “rigging", tag, reply)]
                forced = mark_entries(rows, source, "paired_quotes")
                after, changes = apply_source_narration(forced)
                auto = apply_dialogue_map(rows, source)
                self.assertEqual((after, changes), (auto["entries"], auto["narration_changes"]))
                self.assertEqual("NARRATOR" if release else "IRIS", after[1]["speaker"])
                end = len(lead) + len(tag)
                self.assertEqual([len(lead), end], after[1]["source_span"])
                cuts = _safe_cut_points(source, "paired_quotes")
                self.assertEqual([end, end + 1] if release else [], [n for n in cuts if end <= n <= end + 1])

    def test_mixed_close_follows_each_punctuated_reply_to_its_end(self):
        from badigadi_source_chunks import _safe_cut_points

        lead = '"Ah\n"q" Yes," Maren said. "Stand by the bridge.\n\n"The “turnstile" '

        def read_map(rows, source):
            return (mark_entries(rows, source, "paired_quotes"), apply_dialogue_map(rows, source),
                    _safe_cut_points(source, "paired_quotes"), _safe_cut_points(source))

        for labels in ('"Painted Gate!"', '"Rusty Key!" "Paper Boat!"', '"Bright Salt!" "Old Stair!" "Dry Well!"'):
            for separator in ("…", "...", ",", " —", ".", "!", "?"):
                with self.subTest(labels=labels, separator=separator):
                    reply = f"{labels} she said{separator} was the title on its cover."
                    source = lead + 'she said.\n\n' + reply + '\n\n"One." "Two." "Three."'
                    rows = [dict(text=t, speaker="ELI") for t in ("The “turnstile", "she said.", reply)]

                    # Keep the original pair, including the report and its gap.
                    with patch.object(aisha_quote_conventions, "_is_independent_quote_turn", return_value=False):
                        expected = read_map(rows, source)
                    self.assertEqual("ELI", expected[1]["entries"][1]["speaker"])
                    self.assertEqual(expected, read_map(rows, source))
        for reply, release in (
                ('"West Pier!" she said, was the title carved into the beam.', False),
                ('"West Pier!" she said — was the title carved into the beam.', False),
                ('"West Pier!" she said, reaching for the cleat.', False),
                ('"West Pier!" she said.', True),
                ('"West Pier!" she said. The door swung shut.', True),
                ('"West Pier!" she said. "Run!"', True),
                ('"West Pier!" she said. "Blue Hill!" was the label.', False),
                ('"West Pier!" she said…', False),
                ('"West Pier!" she said...', False),
                ('"Copper Moon"', False),
                ('"Copper Moon" "Frost Bell" were the labels on the two drawers.', False),
                ('"Copper Moon" "Frost Bell" "Quiet Bridge" were the labels.', False),
                ('"Copper Moon" he said.', False),
                ('"Look out!" "Frost Bell" was the title.', False),
                ('"Look out!" "Take cover!" "Run!" were the labels.', False),
                ('"Look out!" "Take cover!"', True),
                # A turn that ends its line is complete before the name is read.
                ('"Look out!"\n"Take cover!" "Run," Ada said.', True),
                ('"Look out!"\n"Take cover!" "Run," she said.', True),
                ('"Close the hatch," répondit-elle.', True),
                ('"Close the hatch," she murmured softly.', False),
                ('"Close the hatch,"', False),
                ('"Look out," "Take cover!"', False)):
            with self.subTest(reply=reply):
                source = lead + 'she said.\n\n' + reply + '\n\n"One." "Two." "Three."'
                rows = [dict(text=t, speaker="ELI") for t in ("The “turnstile", "she said.", reply)]
                after, changes = apply_source_narration(mark_entries(rows, source, "paired_quotes"))
                auto = apply_dialogue_map(rows, source)
                self.assertEqual((after, changes), (auto["entries"], auto["narration_changes"]))
                self.assertEqual("NARRATOR" if release else "ELI", after[1]["speaker"])
                self.assertEqual([66, 75], after[1]["source_span"])
                for mode in (None, "paired_quotes"):
                    cuts = _safe_cut_points(source, mode)
                    self.assertEqual([75, 76] if release else [], [c for c in cuts if c in (75, 76)])

    def test_a_title_period_cannot_end_a_reply_attribution(self):
        from badigadi_source_chunks import _safe_cut_points

        lead = '"Hm\n"g" Sure," Ava said. "Watch the gate.\n\n"The “chain" she said.\n\n'
        anchors = '\n\n"One." "Two." "Three." "Four." "Five."'

        def read_map(rows, source):
            return (mark_entries(rows, source, "paired_quotes"), apply_dialogue_map(rows, source + anchors),
                    spoken_spans(source, "paired_quotes", strip_edges=False),
                    _safe_cut_points(source, "paired_quotes"), _safe_cut_points(source + anchors))

        for title in ("Dr.", "Mr.", "Rev.", "Prof.", "Capt."):
            for ending in (", was the label on the gate.", " — was the label on the gate.",
                           "... was the label on the gate.", " was the label on the gate.",
                           ". Mira went home.", "."):
                reply = f'"Drop it!" said {title} Miller{ending}'
                source = lead + reply
                rows = [dict(text=t, speaker="AVA", type="SPOKEN") for t in
                        ("The “chain", "she said.", "Drop it!", f"said {title} Miller{ending}")]
                with self.subTest(reply=reply):
                    actual = read_map(rows, source)
                    # An inverted name or title is never on the table: main's map stays (#3092).
                    release = False
                    self.assertEqual("NARRATOR" if release else "AVA", actual[1]["entries"][1]["speaker"])
                    for cuts in actual[-2:]:
                        self.assertEqual([65, 66] if release else [], [c for c in cuts if c in (65, 66)])
                    if not release:
                        with patch.object(aisha_quote_conventions, "_is_independent_quote_turn", return_value=False):
                            self.assertEqual(read_map(rows, source), actual)

    def test_every_dotted_title_is_read_before_a_reply_attribution_ends(self):
        from badigadi_source_chunks import _safe_cut_points

        lead = '"Hm\n"g" Sure," Ava said. "Watch the gate.\n\n"The “chain" she said.\n\n'
        anchors = '\n\n"One." "Two." "Three." "Four." "Five."'

        def read_map(rows, source):
            return (mark_entries(rows, source, "paired_quotes"), apply_dialogue_map(rows, source + anchors),
                    spoken_spans(source, "paired_quotes", strip_edges=False),
                    _safe_cut_points(source, "paired_quotes"), _safe_cut_points(source + anchors))

        # Known titles in a row, initials, and abbreviations no shared list names.
        for verb, title in (("said", "Dr. St."), ("said", "Rev. Dr."), ("said", "Lt. Col."),
                            ("said", "Dr. A."), ("said", "Insp."), ("said", "Det."), ("said", "Msgr."),
                            ("said", "Comdr."), ("said", "Sen."), ("said", "Insp. J."),
                            ("dijo", "Sra."), ("sagte", "Hr."), ("répondit", "Mme. Ste.")):
            for ending in (", was the label on the gate.", " — was the label on the gate.",
                           "… was the label on the gate.", ", fue el lema.", ". Mira went home.", "."):
                tag = f"{verb} {title} Miller{ending}"
                reply = f'"Drop it!" {tag}'
                source = lead + reply
                rows = [dict(text=t, speaker="AVA", type="SPOKEN") for t in
                        ("The “chain", "she said.", "Drop it!", tag)]
                with self.subTest(reply=reply):
                    actual = read_map(rows, source)
                    # No title, listed or not, can authorize the split (#3092).
                    release = False
                    self.assertEqual("NARRATOR" if release else "AVA", actual[1]["entries"][1]["speaker"])
                    for cuts in actual[-2:]:
                        self.assertEqual([65, 66] if release else [], [c for c in cuts if c in (65, 66)])
                    if not release:
                        with patch.object(aisha_quote_conventions, "_is_independent_quote_turn", return_value=False):
                            self.assertEqual(read_map(rows, source), actual)

    def test_a_quote_that_is_the_subject_of_the_tail_keeps_the_mixed_span(self):
        from badigadi_source_chunks import _safe_cut_points

        lead = '"Hm\n"g" Sure," Ava said. "Watch the gate.\n\n"The “chain" she said.\n\n'
        anchors = '\n\n"One." "Two." "Three." "Four." "Five."'

        def read_map(rows, source):
            return (mark_entries(rows, source, "paired_quotes"), apply_dialogue_map(rows, source + anchors),
                    spoken_spans(source, "paired_quotes", strip_edges=False),
                    _safe_cut_points(source, "paired_quotes"), _safe_cut_points(source + anchors))

        for tail, release in (
                # The quotation answers, says or adds something: no speaker is named.
                ("answered the question.", False), ("answered their doubts.", False),
                ("called attention to the frayed rope.", False), ("said enough.", False),
                ("said it all.", False), ("said it.", False), ("repeated the order.", False),
                ("added a new condition.", False), ("sagte es laut.", False), ("sagte es.", False),
                # A pronoun followed by more words may be an object, not the speaker.
                ("said one thing.", False), ("said they all.", False),
                # Role NPs (#3384 item 11) require speaker_names corroboration;
                # trailing adverbs keep main under precision-first.
                ("answered the deckhand.", False), ("said the foreman.", False),
                ("said he quietly.", False),
                # Inverted English pronouns, German pronouns and titled/role
                # speakers release statelessly (#3383); uncorroborated bare names
                # and inverted names keep main.
                ("answered Noora.", False), ("said she.", True), ("dijo Ana.", False),
                ("sagte sie.", True), ("Vale replied.", False), ("Mr. Vale replied.", True),
                ("Ana dijo.", False), ("Pierre répondit.", False),
                # Only a tabled pronoun and verb release.
                ("répondit-elle.", True), ("she answered.", True), ("they replied.", True)):
            for quote in ('"Drop it!"', '"Did it move?"'):
                reply = f"{quote} {tail}"
                source = lead + reply
                rows = [dict(text=t, speaker="AVA", type="SPOKEN") for t in
                        ("The “chain", "she said.", quote[1:-1], tail)]
                with self.subTest(reply=reply):
                    actual = read_map(rows, source)
                    self.assertEqual("NARRATOR" if release else "AVA", actual[1]["entries"][1]["speaker"])
                    for cuts in actual[-2:]:
                        self.assertEqual([65, 66] if release else [], [c for c in cuts if c in (65, 66)])
                    if not release:
                        with patch.object(aisha_quote_conventions, "_is_independent_quote_turn", return_value=False):
                            self.assertEqual(read_map(rows, source), actual)

    # Round 15 (#3092): the release trusts only `_REPLY_ATTRIBUTIONS`, a
    # tabled pronoun and verb that agree. Every tail here keeps main's map at
    # either end of the split: names, titles, objects, inverted order, wrong
    # agreement, extra words, other languages and unfinished punctuation.
    _SCORE13_WITNESSES = (
        "sagte Nein.", "Called Dispatch.", "repeated Password.", "Repeated Dr. Pepper.",
        "repeated They.", "dijo Ellas.", "сказал Они.",
        "said Rev. Fr. Vale should chair the meeting.", 'said Inc. "Vale is available."',
        "In a whisper, repeated Password.", "answered Noora.", "said Rev. Dr. Vale.",
        "said Dr. St. Clair.", "said Dr. St. Clair. Noor read the gauge.", "said Noora.",
    )
    _CLOSED_LIST_KEEPS = (
        # Determiners and inanimate nouns, in several languages.
        "said the wall.", "said The Notice.", "The Notice said.", "said a voice.",
        "sagte der Bildschirm.", "Der Bildschirm sagte.", "dit le panneau.", "dijo el cartel.",
        "zei het bord.", "said my brother.",
        # Places, labels, objects, numbers and days.
        "said West Pier.", "said Los Angeles.", "repeated Last Call.", "said DELAY.",
        "SIGN ONE said.", "EXIT said.", "said Nothing.", "repeated Tuesday.", "said Yes.",
        # Inverted names and non-tabled/wrong-case pronouns keep main.
        "said Delia.", "Ana dijo.", "dijo Ana.",
        "said Mrs. Vale.", "said Dr. Vale. Noor left.", "called Henrik.",
        "sagte Es.", "Es sagte.", "said It.", "said You.", "dijo Usted.",
        # Abbreviations and initials.
        "said Adj. Jean de Vries, was the heading on the form.", "said Insp. Vale.",
        "said Capt. Vale.", "said Dr. A. Vale.", "said J. Vale.", "said Vale Jr.",
        "she said Dr.", "she said Inc.",
        # Full-width, glued, stacked or unfinished punctuation.
        "Delia said。A door slammed.", "she said。", "she said！", "she said 829.",
        "she said.Next.", "she said;", "she said (aside).", "she said．",
    )
    _ENGLISH_PRONOUNS = ("he", "she", "they", "I", "we", "you")
    _ENGLISH_VERBS = ("said", "asked", "answered", "replied", "called", "shouted",
                      "whispered", "cried", "added")

    @classmethod
    def _near_misses(cls):
        """Near misses around the closed rules: each differs in a disallowed way."""
        tails = []
        for verb in cls._ENGLISH_VERBS:
            tails += [
                f"HE {verb.upper()}.", f"him {verb}.", f"them {verb}.", f"it {verb}.",
                f"one {verb}.", f"i {verb}.", f"she {verb} it.",
                f"he {verb} Dispatch.", f"they {verb} Password.",
                f"she quietly {verb}.", f"she {verb}…", f"she {verb}...",
                f"she {verb},", f"she  {verb}.", f"she\n{verb}.", f"she {verb}:",
                f"she {verb} Dr. Vale.", f"the wall {verb}.",
            ]
        for verb in ("dit", "répondit", "reprit", "demanda-t", "cria-t", "ajouta-t",
                     "murmura-t", "répliqua-t"):
            tails += [f"{verb}-ils.", f"{verb}-elles.", f"{verb}-on.", f"{verb}-Il."]
        for verb in ("dirent", "répondirent", "reprirent", "demandèrent", "crièrent",
                     "ajoutèrent", "murmurèrent", "répliquèrent"):
            tails += [f"{verb}-il.", f"{verb}-elle."]
        tails += ["demanda-il.", "cria-elle.", "ajouta-il.", "murmura-elle.", "dit-t-il.",
                  "Dit-il.", "DIT-IL.", "dit–il.", "dit‑il.", "dit -il."]
        return tuple(tails)

    _CLOSED_LIST_RELEASES_REPORT_END = (
        "she said.", "they asked.", "he answered.", "I replied.", "we called.", "you shouted.",
        "she whispered.", "they cried!", "he added?", "répondit-elle.",
        "dit-il.", "demanda-t-elle.", "dirent-ils.", "répondirent-elles.",
        # #3383 and #3384 strict closed-pattern additions (pronouns, titles,
        # stacked punctuation; role NPs and bare names release when corroborated).
        "She said.", "said she.", "Mr. Vale said.", "Dr. Vale said.", "Dr. Ömer said.",
        "she said?!",
        "elle dit.", "Elle dit.", "il répondit.", "ella dijo.", "Ella dijo.",
        "dijo ella.", "dijeron ellas.", "er sagte.", "Er sagte.", "Sie sagten.",
        "sagte er.", "sagte sie.", "sagte ich.", "она сказала.", "Она сказала.", "сказала она.",
        "сказали они.", "lei disse.", "disse ela.", "zij zei.", "ona powiedziała.",
    )
    _CLOSED_LIST_RELEASES_REPLY_ONLY = (
        "she said. Noor left.",
        "said she. Noor left.",
    )
    _CLOSED_LIST_RELEASES = _CLOSED_LIST_RELEASES_REPORT_END + _CLOSED_LIST_RELEASES_REPLY_ONLY
    _REPLY_LEAD = '"Ah\n"r" Yes," Delia said. "Wait by the sluice.\n\n"The “padlock"'
    _ANCHORS = '\n\n"One." "Two." "Three." "Four." "Five."'

    def _read_split(self, report, reply, separator=" "):
        """The map, spans and cuts for one report and one reply paragraph."""
        from badigadi_source_chunks import _safe_cut_points

        quote, _, tail = reply.partition('" ')
        source = f"{self._REPLY_LEAD}{separator}{report}\n\n{reply}"
        rows = [dict(text=t, speaker="MIKA", type="SPOKEN") for t in
                ("The “padlock", report, quote[1:].rstrip('"'), tail)]
        return (apply_source_narration(mark_entries(rows, source, "paired_quotes")),
                apply_dialogue_map(rows, source + self._ANCHORS),
                spoken_spans(source, "paired_quotes", strip_edges=False),
                _safe_cut_points(source, "paired_quotes"), _safe_cut_points(source + self._ANCHORS))

    def _assert_keeps_main(self, report, reply, separator=" "):
        actual = self._read_split(report, reply, separator)
        self.assertEqual("MIKA", actual[0][0][1]["speaker"])
        # Main's whole result: the mixed span is not split.
        with patch.object(aisha_quote_conventions, "_is_mixed_reprise_close", return_value=False):
            self.assertEqual(self._read_split(report, reply, separator), actual)

    def _assert_releases(self, report, reply):
        actual = self._read_split(report, reply)
        self.assertEqual("NARRATOR", actual[0][0][1]["speaker"])
        self.assertEqual("NARRATOR", actual[1]["entries"][1]["speaker"])
        end = len(self._REPLY_LEAD) + 1 + len(report)
        for cuts in actual[-2:]:
            self.assertEqual([end, end + 1], [c for c in cuts if c in (end, end + 1)])

    def test_reply_release_keeps_main_at_both_ends_without_a_tabled_attribution(self):
        for tail in self._SCORE13_WITNESSES + self._CLOSED_LIST_KEEPS:
            for quote in ('"Hold the line!"', '"Hold the line,"'):
                with self.subTest(end="reply", tail=tail, quote=quote):
                    self._assert_keeps_main("they asked.", f"{quote} {tail}")
            with self.subTest(end="report", tail=tail):
                self._assert_keeps_main(tail, '"Steady!" she said.')
        # #3382 item 1: next-pair adjacency guard — lowercase text between a
        # valid attribution and a following quote must keep main's map.
        for reply in (
                '"Steady!" she said. the rope held. "Run!"',
                '"Hold fast!" they asked. a bell rang. "Now!"',
                '"Go," he replied. the door shut. "Wait!"'):
            with self.subTest(end="reply_adjacency", reply=reply):
                self._assert_keeps_main("they asked.", reply)
        # The report follows the close after exactly one space.
        for separator in ("\n", "\t", "  ", "\u00a0"):
            with self.subTest(end="report", separator=separator):
                self._assert_keeps_main("she said.", '"Steady!" she said.', separator)

    def test_reply_release_near_misses_keep_main_at_report_end(self):
        near = self._near_misses()
        self.assertGreaterEqual(len(near), 150)
        for tail in near:
            with self.subTest(end="report", tail=tail):
                self._assert_keeps_main(tail, '"Steady!" she said.')

    def test_reply_release_near_misses_keep_main_at_reply_end(self):
        near = self._near_misses()
        self.assertGreaterEqual(len(near), 150)
        for tail in near:
            for quote in ('"Hold the line!"', '"Hold the line,"'):
                with self.subTest(end="reply", tail=tail, quote=quote):
                    self._assert_keeps_main("they asked.", f"{quote} {tail}")

    def test_reply_release_with_a_tabled_pronoun_and_verb(self):
        for report, reply in (("they asked.", '"Steady!" she said.'), ("they asked.", '"Steady!" they asked.'),
                              ("she said.", '"Steady!" she said.')):
            with self.subTest(report=report, reply=reply):
                self._assert_releases(report, reply)
        # #3382 item 2: list expected report-end and reply-only tails as literals
        # rather than calling the production reader to compute expectations.
        for tail in self._CLOSED_LIST_RELEASES:
            for quote in ('"Hold the line!"', '"Hold the line,"'):
                with self.subTest(end="reply", tail=tail, quote=quote):
                    self._assert_releases("they asked.", f"{quote} {tail}")
        for tail in self._CLOSED_LIST_RELEASES_REPORT_END:
            with self.subTest(end="report_release", tail=tail):
                self._assert_releases(tail, '"Steady!" she said.')
        for tail in self._CLOSED_LIST_RELEASES_REPLY_ONLY:
            with self.subTest(end="report_keep_main", tail=tail):
                self._assert_keeps_main(tail, '"Steady!" she said.')

    def test_score13_witnesses_keep_main_with_the_original_lead(self):
        # Even with a corroborated named report ("Delia said."), every non-report
        # witness on the reply end still keeps main's map.
        for tail in self._SCORE13_WITNESSES:
            with self.subTest(tail=tail):
                self._assert_keeps_main("Delia said.", f'"Steady!" {tail}')
        # Uncorroborated bare name stays on main; corroborated bare name releases.
        self._assert_keeps_main("Delia said.", '"Steady!" she said.')
        source = f'{self._REPLY_LEAD} Delia said.\n\n"Steady!" she said.'
        rows = [dict(text=t, speaker="DELIA", type="SPOKEN") for t in
                ("The “padlock", "Delia said.", "Steady!", "she said.")]
        after, _ = apply_source_narration(mark_entries(rows, source, "paired_quotes"))
        self.assertEqual("NARRATOR", after[1]["speaker"])

    def test_one_table_holds_the_reply_attributions(self):
        # Rule 15: both ends of the split read this one table and reader.
        table = dialogue_spans._REPLY_ATTRIBUTIONS
        for entry in ("she said", "She said", "said she", "I replied", "you added",
                      "dit-il", "elle dit", "Elle dit", "demanda-t-elle", "dirent-elles",
                      "ella dijo", "Ella dijo", "dijo ella", "er sagte", "Er sagte",
                      "Sie sagten", "sagte sie", "она сказала", "Она сказала"):
            self.assertIn(entry, table)
        for entry in ("Delia said", "said you", "called you", "Sie sagte",
                      "dit-ils", "dirent-il", "demanda-il", "sagte Es", "dijo Ellas"):
            self.assertNotIn(entry, table)
        for tail, end in (("she said.", 9), ("dit-il. Noor", 7), ("they asked!", 11),
                          ("Mr. Vale said.", 14), ("Dr. Ömer said.", 14),
                          ("said she.", 9), ("She said.", 9), ("she said?!", 10)):
            with self.subTest(tail=tail):
                self.assertEqual(end, dialogue_spans._read_reply_attribution(tail, 0, len(tail)))
        # Bare names and role NPs require speaker_names corroboration (Owner Decision 1 default).
        corroborated = dialogue_spans._get_corroborated_names(
            ("Noor", "Élodie", "Jane Eyre", "THE DECKHAND", "THE FOREMAN", "THE PILOT")
        )
        for tail, end in (("Noor said.", 10), ("Élodie said.", 12), ("Jane Eyre said.", 15),
                          ("answered the deckhand.", 22), ("said the foreman.", 17),
                          ("the pilot said.", 15), ("The pilot said.", 15)):
            self.assertIsNone(dialogue_spans._read_reply_attribution(tail, 0, len(tail)))
            self.assertEqual(end, dialogue_spans._read_reply_attribution(tail, 0, len(tail), corroborated))
        for tail in ("said Rev. Dr. Vale.", "Adj. Vale said.", "Foo. Vale said.",
                     "she said", "she said...", "she said it.", "called you.",
                     "Warning said.", "London said.", "Nobody said.",
                     "she said, was the title.", "she said, during the night.",
                     "she said, reaching for the cleat, was the title.",
                     "she said, reaching for Mr. Vale, was carved on the beam.",
                     "said the wall.", "The Notice said."):
            with self.subTest(tail=tail):
                self.assertIsNone(dialogue_spans._read_reply_attribution(tail, 0, len(tail)))

    def test_manner_tags_do_not_certify_a_digit_ended_german_quote(self):
        from three_pass_generate import get_step1_quote_decisions

        controls = dict(quoted_must_be_spoken=True, unquoted_must_be_narrator=True, auto_quote_roles=True)
        for tag, speakers in (("In a low voice, she said.", None),
                              ("With a nod, she called.", None),
                              ("In a whisper, Rosa replied.", ("Rosa",))):
            with self.subTest(tag=tag):
                source = f'„Dock 5“ {tag}\n\n„Go ashore.“'
                auto, = get_step1_quote_decisions([source], dict(controls, segmentation="auto"))
                quotes, = get_step1_quote_decisions([source], dict(controls, segmentation="quotes"))
                self.assertEqual((None, None, "auto_quote_unverified"), auto)
                self.assertEqual("quote_forced", quotes[1])
                # Precision-first: leading manner phrases keep main on mixed quotes too.
                mixed = f'"A\n"n" b," she said. "C.\n\n"x “But" {tag}\n\n"Go," he said.'
                spans = spoken_spans(mixed, "paired_quotes", speaker_names=speakers)
                self.assertEqual(['A\n"n" b,', f'C.\n\n"x “But" {tag}\n\n"Go,'],
                                 [mixed[a:b] for a, b in spans])

    def test_owner_rules_and_issue_2705_item_9_turkish_speaker_label(self):
        # Owner rule: a lone "…" or "..." reply is speech and certifies an independent turn.
        self._assert_releases("she said.", '"…"')
        self._assert_releases("she said.", '"…" he said.')
        self._assert_releases("she said.", '"..."')
        self._assert_releases("she said.", '"..." he said.')
        # Owner rule: quoted thought and mimicked speech stay SPOKEN.
        thought_src = '"Wait," she thought, "he never locked the gate."'
        thought_rows = [{"text": "Wait,", "speaker": "ADA", "type": "SPOKEN"},
                        {"text": "she thought,", "speaker": "ADA", "type": "SPOKEN"},
                        {"text": "he never locked the gate.", "speaker": "ADA", "type": "SPOKEN"}]
        thought_after, _ = apply_source_narration(mark_entries(thought_rows, thought_src, "paired_quotes"))
        self.assertEqual(["ADA", "NARRATOR", "ADA"], [r["speaker"] for r in thought_after])
        # Owner rule: a multi-paragraph quoted letter never stops the book.
        letter_src = '"I can go.\n\nWe can wait.\n\nYou must stay."'
        for role, spk in (("SPOKEN", "ADA"), ("NARRATOR", "NARRATOR")):
            rows = [{"text": "I can go.", "speaker": spk, "type": role},
                    {"text": "We can wait.", "speaker": spk, "type": role},
                    {"text": "You must stay.", "speaker": spk, "type": role}]
            after, changes = apply_source_narration(mark_entries(rows, letter_src, "paired_quotes"))
            self.assertEqual([spk, spk, spk], [r["speaker"] for r in after])
            self.assertEqual([], changes)
        # #2705 item 9: Turkish dotless ı / dotted İ speaker_labels folding (both sides),
        # mixed-case repeat counting, and combining marks (NFD + Malayalam).
        self.assertEqual([(6, "Kılıç")],
                         dialogue_spans.speaker_labels("Kılıç “Merhaba.”", speaker_names=["KILIÇ"], minimum_repeats=1))
        self.assertEqual([(6, "KILIÇ")],
                         dialogue_spans.speaker_labels("KILIÇ “Merhaba.”", speaker_names=["Kılıç"], minimum_repeats=1))
        self.assertEqual([(5, "Ayşe")],
                         dialogue_spans.speaker_labels("Ayşe “Merhaba.”", speaker_names=["AYŞE"], minimum_repeats=1))
        self.assertEqual([(5, "İpek")],
                         dialogue_spans.speaker_labels("İpek “Merhaba.”", speaker_names=["IPEK"], minimum_repeats=1))
        self.assertEqual(
            3,
            len(dialogue_spans.speaker_labels(
                "Kılıç “A.”\nKILIÇ “B.”\nKılıç “C.”", speaker_names=["KILIÇ"], minimum_repeats=3)),
        )
        self.assertEqual(
            [(6, "I\u0307pek")],
            dialogue_spans.speaker_labels("I\u0307pek “Merhaba.”", speaker_names=["IPEK"], minimum_repeats=1),
        )
        self.assertEqual(
            [(5, "രാജൻ")],
            dialogue_spans.speaker_labels("രാജൻ “ഹലോ.”", speaker_names=["രാജൻ"], minimum_repeats=1),
        )

    def test_round2_findings_controls_and_mutant_guards(self):
        # F1: all near-miss signs, places, indefinites, verb+you, non-participle
        # -ing words, and second-clause participle tails keep origin/main.
        for tail in (
                "Warning said.", "Caution said.", "Danger said.", "Label said.",
                "Plaque said.", "Clock said.", "Radio said.", "Voice said.",
                "London said.", "Paris replied.", "Harbor asked.", "Pier shouted.",
                "Nobody said.", "Everyone said.", "Never said.", "What said.",
                "called you.", "answered you.", "asked you.",
                "she said, during the night.", "she said, heading on the beam.",
                "she said, wording carved on the post.", "she said, warning on the gate.",
                "she said, according to the plaque.", "she said, including the date.",
                "she said, reaching for the cleat, was the title.",
                "she said, reaching for Dr. Vale, was the title.",
                "she said, reaching for Mr. Vale, was carved on the beam.",
                "Adj. Vale said.", "Foo. Vale said.", "Sie sagte."):
            with self.subTest(f1_keep=tail):
                self._assert_keeps_main(tail, '"Steady!" she said.')
                self._assert_keeps_main("they asked.", f'"West Pier!" {tail}')
        # Unicode corroborated names release only when corroborated (no manner prefixes).
        for tail, spk in (("Noor said.", "Noor"), ("Élodie said.", "Élodie"),
                          ("Jane Eyre said.", "Jane Eyre")):
            self._assert_keeps_main(tail, '"Steady!" she said.')
            src = f'{self._REPLY_LEAD} {tail}\n\n"Steady!" she said.'
            rows = [dict(text=t, speaker="MIKA", type="SPOKEN") for t in
                    ("The “padlock", tail, "Steady!", "she said.")]
            after, _ = apply_source_narration(
                mark_entries(rows, src, "paired_quotes", speaker_names=(spk,)))
            self.assertEqual("NARRATOR", after[1]["speaker"])
        self._assert_keeps_main("she said, reaching for Mr. Vale.", '"Steady!" she said.')
        self._assert_keeps_main("she said.", '"West Pier!" she said, reaching for Mr. Vale.')

        # To-file #1: ordinal "No. 3"" is not an inch mark even when global parity is flipped.
        ord_src = (
            '"Unclosed earlier paragraph.\n\n'
            '"No. 1 is clear. No. 3"   I paused   "here is No. 2."'
        )
        self.assertFalse(dialogue_spans.is_inch_mark(ord_src, ord_src.index('3"') + 1, '"', False))
        ord_rows = [
            dict(text="No. 1 is clear. No. 3", type="SPOKEN", speaker="HASTINGS"),
            dict(text="I paused", type="NARRATOR", speaker="NARRATOR"),
            dict(text="here is No. 2.", type="SPOKEN", speaker="HASTINGS"),
        ]
        ord_after, ord_changes = apply_source_narration(mark_entries(ord_rows, ord_src, "paired_quotes"))
        self.assertEqual(["HASTINGS", "NARRATOR", "HASTINGS"], [r["speaker"] for r in ord_after])
        self.assertEqual([], ord_changes)

    def test_round3_frozen_reply_controls(self):
        # Precision-first reply controls: strict closed pattern (pronoun/title or
        # speaker_names-corroborated name/role + core verb + terminal punctuation).
        # Manner PPs, -ly adverbs, and participle tails all keep origin/main.
        for tail in ("Rev. Dr. Vale said.", "sagte ich.", "Dr. O\u0308mer said."):
            with self.subTest(r3_release=tail):
                self._assert_releases(tail, '"Steady!" she said.')
                self._assert_releases("they asked.", f'"Hold the line!" {tail}')

        for tail in (
                "With a sigh, he replied.", "with a nod, she said.",
                "With a dry laugh, he answered.", "In a trembling voice, she whispered.",
                "he murmured softly.", "she replied gruffly.",
                "she said, reaching for J. Vale.", "she said, pointing toward St. Clair.",
                "she said, reaching for Dr. A. Vale.",
                "she said, unbolting the hatch.", "she said, fidgeting with the latch.",
                "she said, muttering under her breath.", "she said, nodding slowly.",
                "she said, smiling and nodding.", "she said, grinning through clenched teeth.",
                "she said, gripping the rusted latch.", "she said, turning left.",
                "she said, looking at Ada. The door closed.",
                "she said, looking at Ada. A door closed.",
                # Score3 nit 2: mixed-language modifiers keep main at both ends.
                "In a whisper, er sagte.", "er sagte quietly.", "er sagte, smiling."):
            with self.subTest(r4_precision_keep=tail):
                self._assert_keeps_main(tail, '"Steady!" she said.')
                self._assert_keeps_main("they asked.", f'"Hold the line!" {tail}')

        # Non-Latin scripts + lone ellipsis replies (#3384 i4 + owner rule).
        for quote in ('"快走。"', '"行って。"', '"빨리 가."', '"שלום."', '"مرحبا."', '"नमस्ते."'):
            with self.subTest(r3_nonlatin=quote):
                self._assert_releases("she said.", f"{quote} he said.")

        # Corroborated bare names (including NFD/NFC and common-word cast names)
        # and corroborated role NPs (Owner Decision 1 default).
        for tail, names in (
                ("Will said.", ("Will",)), ("Paris replied.", ("Paris",)),
                ("Voice said.", ("Voice",)), ("Warning said.", ("Warning",)),
                ("Page cried.", ("Page",)), ("Kılıç said.", ("KILIÇ",)),
                ("Jose\u0301 said.", ("José",)), ("José said.", ("Jose\u0301",)),
                ("I\u0307pek said.", ("İpek",)),
                ("answered the deckhand.", ("THE DECKHAND",)),
                ("said the foreman.", ("THE FOREMAN",)),
                ("said the crowd.", ("THE CROWD",)),
                ("the pilot said.", ("PILOT",)), ("The pilot said.", ("THE PILOT",)),
                ("answered a sailor.", ("SAILOR",)), ("replied an officer.", ("THE OFFICER",)),
                ("said the old man.", ("THE OLD MAN",)),
                ("The sheriff asked.", ("SHERIFF",)),
                ("said the saloon-keeper.", ("THE SALOON-KEEPER",))):
            with self.subTest(r3_corrob=tail):
                self._assert_keeps_main(tail, '"Steady!" she said.')
                src = f'{self._REPLY_LEAD} {tail}\n\n"Steady!" she said.'
                rows = [dict(text=t, speaker="MIKA", type="SPOKEN") for t in
                        ("The “padlock", tail, "Steady!", "she said.")]
                after, _ = apply_source_narration(
                    mark_entries(rows, src, "paired_quotes", speaker_names=names))
                self.assertEqual("NARRATOR", after[1]["speaker"])

        # Reserved labels and ALLCAPS stay blocked even when listed in speaker_names (R2_05, R2_17).
        for tail, names in (
                ("Narrator said.", ("NARRATOR",)),
                ("Unknown said.", ("UNKNOWN",)),
                ("KILIÇ said.", ("Kılıç",)),
                ("said the narrator.", ("THE NARRATOR", "NARRATOR")),
                ("said the wall.", ("THE DECKHAND",))):
            with self.subTest(r3_corrob_blocked=tail):
                src = f'{self._REPLY_LEAD} {tail}\n\n"Steady!" she said.'
                rows = [dict(text=t, speaker="MIKA", type="SPOKEN") for t in
                        ("The “padlock", tail, "Steady!", "she said.")]
                after, _ = apply_source_narration(
                    mark_entries(rows, src, "paired_quotes", speaker_names=names))
                self.assertEqual("MIKA", after[1]["speaker"])

        # Score2 F1 + stress near-miss reply controls: every one must keep main at both ends.
        for tail in (
                # Score2 common-word names (uncorroborated)
                "Will said.", "May asked.", "March replied.", "Grace called.",
                "Chase shouted.", "Grant answered.", "Mark whispered.", "Rose murmured.",
                "Page cried.", "Hope added.", "Winter asked.", "Stone called.",
                "Sign said.", "Note said.",
                # Score2 foreign near-misses
                "sagte Sie.", "Sie fragte.", "fragte Sie.", "sagten Sie.",
                "man sagte.", "sagte man.", "usted dijo.", "Usted dijo.",
                "dijo usted.", "ella dijo algo.", "on dit.", "On dit.", "dit-on.",
                "elle dit rien.", "он сказал что.", "zij zei niets.",
                "on powiedziała.", "ona powiedział.", "dijo nada.", "dijo verdad.",
                "sagte nichts.", "dit rien.", "сказал правду.", "disse lui qualcosa.",
                # Score2 inanimate / bad-case roles & titles
                "said the sign.", "said the clock.", "the radio said.", "said the note.",
                "said the letter.", "said the book.", "the sign said.", "The sign said.",
                "said The Captain.", "St. Clair said.", "Inc. Vale said.", "Mr. VALE said.",
                # Score2 F1 non-honorific abbreviation traps + chained initials (R3_01, R3_02)
                "she said, reaching for J. Vale, was the title.",
                "she said, pointing toward St. Clair, was carved on the beam.",
                "she said, looking at Mt. Hood, was the caption.",
                "she said, saluting Gen. Lee, was the order.",
                "she said, glancing at Gov. Hall, was the headline.",
                "she said, reading Ch. IV, was the heading.",
                "she said, reaching for Dr. A. Vale, was the title.",
                "she said, reaching for Dr. I. Vale, was the title.",
                # Score2 F1 gerund/finite traps (R3_04)
                "she said, writing on the wall was the message.",
                "she said, opening in the fence was the entrance.",
                "she said, reading on the dial was the warning.",
                "she said, drawing on the board was the title.",
                "she said, bearing on the compass was north.",
                "she said, crossing on the map was flooded.",
                "she said, setting of the stone was loose.",
                "she said, offering on the table was bread.",
                "she said, greeting on the card was brief.",
                "she said, smiling and the sign was carved on the beam.",
                # Structural stress & mutant killers (R2_01, R2_02, R2_04, R3_04..R3_09)
                "she said, writing on the wall.",
                "she said, painting on the wall.",
                "she said, opening in the fence.",
                "she said, setting of the stone.",
                "she said, smiling and the door closed.",
                "she said, reaching for the cleat was wrong.",
                "she said, reaching for the cleat sounded right.",
                "she said, pointing to the beam marked the edge.",
                "she said, heading toward the pier read the sign.",
                "she said, crossing the line broke the rule.",
                "she said, holding the rope left marks.",
                "she said, reaching for the heavy brass lantern near the door.",
                "she said, smiling; the door opened.",
                "she said, smiling: a brief pause.",
                "she said, reaching for the rope; a brief pause.",
                "she said, reaching for the rope: a brief pause.",
                "she said, reaching for the rope and the bell.",
                "she said, reaching for Dr. again.",
                "she called family.",
                "she shouted again."):
            with self.subTest(r3_keep=tail):
                self._assert_keeps_main(tail, '"Steady!" she said.')
                self._assert_keeps_main("they asked.", f'"West Pier!" {tail}')

    def test_round3_frozen_case_folding_and_mutant_guards(self):
        # Frozen case-folding & label table (F4, score3 F5 S3_01/S3_02/S3_14, score3 nits 1 & 3).
        import unicodedata
        for text, names, min_rep, count in (
                ("Jose\u0301 “Hola.”", ["José"], 1, 1),
                ("José “Hola.”", ["Jose\u0301"], 1, 1),
                ("José “A.”\nJose\u0301 “B.”\nJOSÉ “C.”", ["José"], 3, 3),
                ("E\u0301lodie “Bonjour.”", ["Élodie"], 1, 1),
                ("O\u0308mer “Merhaba.”", ["Ömer"], 1, 1),
                ("Kılıc\u0327 “Merhaba.”", ["Kılıç"], 1, 1),
                ("I\u0307pek “Merhaba.”", ["İpek"], 1, 1),
                ("İpek “Merhaba.”", ["I\u0307pek"], 1, 1),
                # S3_01: 2-char label must still match (visible == 2).
                ("Jo “Hi.”", ["Jo"], 1, 1),
                # S3_02: 1-char NFD label must continue (not break) so later valid labels match.
                ("E\u0301 “A.”\nJosé “B.”", ["E\u0301", "José"], 1, 1),
                ("A\u200d “A.”\nJosé “B.”", ["A\u200d", "José"], 1, 1),
                # Score3 nit 1: non-precomposed 1-base-letter NFD rejected like precomposed 1-char.
                ("E\u0301 “A.”", ["E\u0301"], 1, 0),
                ("É “A.”", ["É"], 1, 0),
                ("X\u0301 “Hi.”", ["X\u0301"], 1, 0),
                ("E\u0301\u0323 “Hi.”", ["E\u0301\u0323"], 1, 0),
                ("A\u200d “Hi.”", ["A\u200d"], 1, 0),
                ("A\u0301\u200d “Hi.”", ["A\u0301\u200d"], 1, 0),
                ("X\u0301\u200d “Hi.”", ["X\u0301\u200d"], 1, 0),
                # Score3 nit 3: 12-letter accented name matches in both NFD and NFC.
                (unicodedata.normalize("NFD", "É" * 12) + " “Hi.”", ["É" * 12], 1, 1),
                (("É" * 12) + " “Hi.”", ["É" * 12], 1, 1),
                ("രാജന്‍ “ഹലോ.”", ["രാജൻ"], 1, 1),
                ("രാജന്‍ “ഹലോ.”", ["രാജന്‍"], 1, 1),
                ("രാജൻ “ഹലോ.”", ["രാജന്‍"], 1, 1),
                ("രാജൻ “A.”\nരാജന്‍ “B.”\nരാജൻ “C.”", ["രാജൻ"], 3, 3)):
            with self.subTest(label_case=text, names=names):
                self.assertEqual(
                    count,
                    len(dialogue_spans.speaker_labels(text, minimum_repeats=min_rep, speaker_names=names)),
                )

        # To-file #1 nit fix (R3_23) + S3_14 (`6" No. 4` at digit_start == 0).
        xno_src = 'xNo. 12345678" wide board'
        self.assertTrue(dialogue_spans.is_inch_mark(xno_src, xno_src.index('"'), '"', False))
        self.assertTrue(dialogue_spans.is_inch_mark('6" No. 4', 1, '"', False))
        for ord_s in ('No. 3" end', 'No. 12" end'):
            self.assertFalse(dialogue_spans.is_inch_mark(ord_s, ord_s.index('"'), '"', False))

    def test_round3_hf_mutation_survivor_guards(self):
        # Targeted tests killing survivors on the remaining precision-first code:
        # 1. _is_corroborated_reply_role explicit 'a <role>' and 'an <role>' forms.
        for tail, names in (("answered a sailor.", ("A SAILOR",)),
                            ("replied an officer.", ("AN OFFICER",))):
            with self.subTest(role_art=tail):
                src = f'{self._REPLY_LEAD} {tail}\n\n"Steady!" she said.'
                rows = [dict(text=t, speaker="MIKA", type="SPOKEN") for t in
                        ("The “padlock", tail, "Steady!", "she said.")]
                after, _ = apply_source_narration(
                    mark_entries(rows, src, "paired_quotes", speaker_names=names))
                self.assertEqual("NARRATOR", after[1]["speaker"])

        # 2. L2353 / L2315: corroborated bare name and role on the reply end.
        for tail, names in (("Noor said.", ("Noor",)),
                            ("answered the deckhand.", ("THE DECKHAND",))):
            with self.subTest(reply_end_corrob=tail):
                src = f'{self._REPLY_LEAD} they asked.\n\n"West Pier!" {tail}'
                rows = [dict(text=t, speaker="MIKA", type="SPOKEN") for t in
                        ("The “padlock", "they asked.", "West Pier!", tail)]
                after_no, _ = apply_source_narration(
                    mark_entries(rows, src, "paired_quotes"))
                self.assertEqual("MIKA", after_no[1]["speaker"])
                after_yes, _ = apply_source_narration(
                    mark_entries(rows, src, "paired_quotes", speaker_names=names))
                self.assertEqual("NARRATOR", after_yes[1]["speaker"])

        # 3. L2345: single-paragraph quote with stray curly mark (no paragraph reopen)
        # must not split via _is_mixed_reprise_close.
        single_para_src = '"The “padlock" she said.\n\n"Steady!" she said.'
        self.assertEqual(['The “padlock" she said.\n\n"Steady!'], _spoken_texts(single_para_src))

        # 4. L3593 / L3595: printed speaker label on a non-first line or with
        # leading indentation must advance past the label prefix (#3384 i2, B16).
        for prefix in ('Intro.\n\nIVO: "A pebble."\n\n', '  IVO: "A pebble."\n\n'):
            with self.subTest(label_prefix=prefix):
                src = prefix + '「I can help.\n\nWe can wait.\n\nYou must stay.」'
                rows = [dict(text=t, speaker="ELI", type="SPOKEN")
                        for t in ("I can help.", "We can wait.", "You must stay.")]
                after, _ = apply_source_narration(mark_entries(rows, src, "paired_quotes"))
                self.assertEqual(["ELI", "ELI", "ELI"], [r["speaker"] for r in after])

    def test_round4_frozen_score3_f1_to_f4_controls(self):
        # Frozen score3 F1-F4 reproductions asserting origin/main's answer.
        # F1: participle-tail clause traps, two-sentence breaks, and mid-sentence
        # abbreviation traps must keep main at both ends.
        for tail in (
                "she said, reaching for the cleat scared her.",
                "she said, reaching for the cleat mattered most.",
                "she said, lifting the gate freed them.",
                "she said, reaching for the rail died down.",
                "she said, pulling the cord rang twice.",
                "she said, turning the key woke him.",
                "she said, reaching for the cleat makes sense.",
                "she said, looking down after fog cleared.",
                "she said, nodding her head as rain poured.",
                "she said, eyeing the pier before bells rang.",
                "she said, looking at Ada. Noor stared.",
                "she said, looking at Ada. No.",
                "she said, reading the case vs. Vale, was the heading.",
                "she said, reading the note cf. Vale, was the caption.",
                "she said, saluting GEN. Lee, was the order.",
                "she said, reading CH. IV, was the heading.",
                "she said, reading No. One, was the heading.",
                "she said, saluting Col. Still, was the order.",
                "she said, citing Approx. Five, was the note."):
            with self.subTest(f1_keep=tail):
                self._assert_keeps_main(tail, '"Steady!" she said.')
                self._assert_keeps_main("they asked.", f'"West Pier!" {tail}')

        # F2: _has_reporting_clause must match origin/main (False) on fresh
        # KO/ZH/JA/EN ordinary speech sentences.
        for mid in (
                "민수가 내게 말했다.", "지수가 제게 말했다.", "그가 네게 물었다.",
                "민수가 내게 조용히 말했다.", "그것이 말했다.", "바람이 속삭였다.",
                "민수가 거짓을 웃으며 말했다.",
                "明天继续说。", "回头接着说。", "大家继续说。", "可以接着说。",
                "应该大声说。", "必须大声说。", "最好小声说。", "有人小声说。",
                "无人大声说。", "坐下继续说。", "当时他轻声说。", "各位继续说。",
                "とりあえずは答えた。", "ともだちが答えた。", "となりが答えた。",
                "としよりが言った。", "とくにかれが答えた。", "と私たちは答えた。",
                "と僕たちは言った。", "と花子はそうは言った。",
                "The guard shouted rarely.", "The guard shouted annually.",
                "He called recently.", "She asked actually.",
                "They called frequently.", "The officer spoke rarely.",
                "She said merely.", "The wind whispered softly.",
                "The dog barked loudly.", "The thunder roared fiercely.",
                "The fire roared brightly."):
            with self.subTest(f2_speech_rc=mid):
                self.assertFalse(dialogue_spans._has_reporting_clause(mid))

        # F3: Spanish _has_reporting_clause must match origin/main on the 8
        # regressed tags (True) and on `desde las sombras mentiras.` (False).
        for mid in (
                "Bruna ha dicho al capitán cansado.",
                "Bruna ha dicho con el tono del rey viejo.",
                "Bruna ha dicho con voz ronca y cansada.",
                "Bruna ha dicho en un tono bajo y frío.",
                "Bruna ha dicho con bastante calma.",
                "Bruna ha dicho con demasiada calma.",
                "Bruna ha dicho con una gran sonrisa triste.",
                "Bruna ha dicho con un tono casi alegre."):
            with self.subTest(f3_es_tag_rc=mid):
                self.assertTrue(dialogue_spans._has_reporting_clause(mid))
        self.assertFalse(
            dialogue_spans._has_reporting_clause("Bruna ha dicho desde las sombras mentiras.")
        )

        # F4: non-manner -ly adverbs and -ly nouns/adjectives/verbs must keep
        # main at both ends.
        for tail in (
                "she said really.", "she asked actually.", "she said probably.",
                "she asked possibly.", "she called rarely.", "she asked recently.",
                "she called annually.", "she called quarterly.", "she said fortnightly.",
                "she said nearly.", "she said merely.", "she said solely.",
                "she said usually.", "she called filly.", "she called dragonfly.",
                "she added underbelly.", "she said panoply.", "she called telly.",
                "she asked lively.", "she called prickly.", "she called unruly.",
                "she said reapply.", "she said resupply."):
            with self.subTest(f4_keep=tail):
                self._assert_keeps_main(tail, '"Steady!" she said.')
                self._assert_keeps_main("they asked.", f'"West Pier!" {tail}')

    def test_round5_score4_f1_to_f4_and_nit_guards(self):
        from pass_quality import analyze_outer_quote_regions

        # F1: is_inch_mark No. guard must not cross newlines/paragraphs, must not
        # truncate balanced inside-speech measurements, and must respect explicit
        # measurement continuations, while preserving Q1464 flipped-parity No. 3".
        f1_cases = (
            (
                'She answered No.\n6" pipe lay beside "the door."',
                ["the door."],
                [("NARRATOR", 'She answered No.\n6" pipe lay beside'), ("SPOKEN", "the door.")],
            ),
            (
                'She answered No.\n\n6" boards lay beside "the door."',
                ["the door."],
                [("NARRATOR", 'She answered No.\n\n6" boards lay beside'), ("SPOKEN", "the door.")],
            ),
            (
                'She shook her head. "No. 6" nails won\'t hold."',
                ['No. 6" nails won\'t hold.'],
                [("NARRATOR", "She shook her head."), ("SPOKEN", 'No. 6" nails won\'t hold.')],
            ),
            (
                'He said, "No. 6" pipe is too wide."',
                ['No. 6" pipe is too wide.'],
                [("NARRATOR", "He said,"), ("SPOKEN", 'No. 6" pipe is too wide.')],
            ),
        )
        for src, expected_spans, expected_regions in f1_cases:
            with self.subTest(f1_src=src):
                self.assertEqual(expected_spans, _spoken_texts(src))
                regions = [
                    (r["type"], r["text"].strip())
                    for r in analyze_outer_quote_regions(src)["regions"]
                    if r["text"].strip()
                ]
                self.assertEqual(expected_regions, regions)
        # Explicit measurement continuation after No. outside speech stays inch mark.
        meas_src = 'No. 6" wide board'
        self.assertTrue(dialogue_spans.is_inch_mark(meas_src, meas_src.index('"'), '"', False))
        # Q1464-shaped flipped-parity ordinal reference still returns False (and kills B04).
        ord_src = 'Prefix No. 3" end'
        self.assertFalse(dialogue_spans.is_inch_mark(ord_src, ord_src.index('"'), '"', False))
        for ordinal in ('No.\t3" end', 'No.       3" end'):
            with self.subTest(ordinal=ordinal):
                self.assertFalse(dialogue_spans.is_inch_mark(
                    ordinal, ordinal.index('"'), '"', False))
        q1464_src = '"Unclosed earlier.\n\n"No. 1 is clear. No. 3"   I paused   "here is No. 2."'
        self.assertEqual(
            ['Unclosed earlier.\n\n"No. 1 is clear. No. 3', 'here is No. 2.'],
            _spoken_texts(q1464_src),
        )

        # F2: reject possessive inanimate subjects, contractions, pluralized acronyms,
        # malformed apostrophe/hyphen parts, and duplicate/incompatible honorifics.
        for tail in (
                "Mr. Vale's Note said.", "Mr. Vale's Sign said.", "Mr. Vale's Letter said.",
                "Mr. Vale’s Notice said.", "Dr. Smith's Report said.", "Lady Grey's Book said.",
                "Mr. Vale's Friend said.", "Mr. Vale's called.", "Mr. Vale's said.",
                "Dr. Smith's asked.", "Mr. Vale'S said.", "Mr. Vale’S said.",
                "Mr. A'a said.", "Mr. A-a said.", "Mr. Smith-a-Jones said.",
                "Mr. vale said.", "Mr. Is said.",
                "Mr. PhDs said.", "Dr. MDs said.", "Mr. URLs said.",
                "Mr. Valeʼs Note said.", "Mr. PhDs-Smith said.", "Mr. X\u0301s said.",
                "Mr. X\u0903s said.", "Mr. X\u034fs said.", "Mr. A\u0903Ba said.",
                "Mr. PhD\u034fs-Smith said.", "Mr. X\ufe00s said.",
                "Mr. Ed-ABc said.", "Mr. VAlid said.", "Mr. AB-Smith said.", "Mr. Smith-PhDs said.",
                "Mr. VALEs said.", "Mr. OKs said.", "Mr. ABCde said.",
                "Mr. Sir Vale said.", "Miss Mr. Vale said.", "Mr. Mr. Vale said.",
                "Dr. Dr. Vale said.", "Lady Capt. Vale said.",
                # C05 & C06: 3-title and 3-name-token caps.
                "Rev. Dr. Prof. Vale said.", "Mr. John Paul Vale said."):
            with self.subTest(f2_reject=tail):
                self.assertIsNone(dialogue_spans._read_reply_attribution(tail, 0, len(tail)))
                self._assert_keeps_main(tail, '"Steady!" she said.')
                self._assert_keeps_main("they asked.", f'"West Pier!" {tail}')

        self.assertIs(False, dialogue_spans._is_capitalized_name(""))
        for bad_name in ("Vale-", "O''Brien", "X", "AB-Smith", "PhDs"):
            with self.subTest(bad_name=bad_name):
                self.assertIs(False, dialogue_spans._is_capitalized_name(bad_name))
        # Keep genuine titled shapes, mixed-case surnames, and valid stacked titles working.
        for tail in (
                "Mr. O'Brien said.", "Mrs. Smith-Jones said.", "Msgr. Vale asked.",
                "Comdr. Vale replied.", "Mme. Vale murmured.", "M. Vale muttered.",
                "Sra. Vale whispered.", "Hr. Vale shouted.",
                "Mr. McDonald said.", "Mr. DeVries said.", "Mr. D'Arcy said.",
                "Mr. Jo said.", "Mr. Ty said.",
                "Prof. Dr. Vale said.", "Rev. Fr. Vale said.", "Rev. Mr. Vale said.",
                "Rev. Msgr. Vale said.", "Lt. Comdr. Vale said.", "Mr. OʼBrien said.",
                "Rev. Dr. Vale said.", "Lt. Col. Vale said.", "Det. Insp. Vale asked."):
            with self.subTest(f2_accept=tail):
                self.assertEqual(len(tail), dialogue_spans._read_reply_attribution(tail, 0, len(tail)))

        # Spy argument types for N1-N3 and ensure article stripping stays anchored (F25).
        # Run before F3 so N1/N2 raise AssertionError instead of short-circuiting with errors.
        real_merge_allowed = dialogue_spans.is_speaker_merge_allowed
        seen_merge_args = []

        def check_merge_args(first, second):
            self.assertIsInstance(first, str)
            self.assertIsInstance(second, str)
            seen_merge_args.append((first, second))
            return real_merge_allowed(first, second)

        with patch_family([aisha_quote_conventions, dialogue_spans],
                          "is_speaker_merge_allowed", side_effect=check_merge_args):
            self.assertEqual(
                frozenset({"noor"}),
                dialogue_spans._get_corroborated_names((123, "NOOR")),
            )
            self.assertEqual(
                frozenset({"the crowd"}),
                dialogue_spans._get_corroborated_names(("THE CROWD",)),
            )
            self.assertEqual(
                frozenset({"anne-marie", "mira-the-guide"}),
                dialogue_spans._get_corroborated_names(("ANNE-MARIE", "MIRA-THE-GUIDE")),
            )
            role_src = f'{self._REPLY_LEAD} said the crowd.\n\n"Steady!" she said.'
            self.assertEqual(
                ['Ah\n"r" Yes,', 'Wait by the sluice.\n\n"The “padlock', 'Steady!'],
                [role_src[a:b] for a, b in dialogue_spans.spoken_spans(
                    role_src, "paired_quotes", speaker_names=("THE CROWD",))],
            )
        self.assertEqual(
            [
                ("NOOR", "NOOR"),
                ("THE CROWD", "THE CROWD"),
                ("crowd", "crowd"),
                ("ANNE-MARIE", "ANNE-MARIE"),
                ("MIRA-THE-GUIDE", "MIRA-THE-GUIDE"),
                ("THE CROWD", "THE CROWD"),
                ("crowd", "crowd"),
                ("crowd", "crowd"),
            ],
            seen_merge_args,
        )

        # F3: article-prefixed reserved labels never enter corroborated_names,
        # and skipping invalid/reserved entries never stops processing later names.
        self.assertEqual(
            frozenset(),
            dialogue_spans._get_corroborated_names((
                "THE NARRATOR", "THE UNKNOWN", "THE NARRATION", "THE NARRATIVE",
                "A NARRATOR", "AN UNKNOWN",
                "THE-NARRATOR", "A-NARRATOR", "AN-UNKNOWN",
            )),
        )
        self.assertEqual(
            frozenset({"the foreman", "noor"}),
            dialogue_spans._get_corroborated_names((
                None, "", "   ", "NARRATOR", "THE NARRATOR", "THE FOREMAN", 123, "NOOR",
            )),
        )
        for tail, names in (
                ("The Narrator said.", ("THE NARRATOR",)),
                ("The Unknown said.", ("THE UNKNOWN",)),
                ("The Narration said.", ("THE NARRATION",)),
                ("The Narrative said.", ("THE NARRATIVE",))):
            with self.subTest(f3_reject=tail):
                src_r = f'{self._REPLY_LEAD} {tail}\n\n"Steady!" she said.'
                self.assertEqual(
                    _spoken_texts(src_r),
                    [src_r[a:b] for a, b in dialogue_spans.spoken_spans(
                        src_r, "paired_quotes", speaker_names=names)],
                )
                src_p = f'{self._REPLY_LEAD} they asked.\n\n"West Pier!" {tail}'
                self.assertEqual(
                    _spoken_texts(src_p),
                    [src_p[a:b] for a, b in dialogue_spans.spoken_spans(
                        src_p, "paired_quotes", speaker_names=names)],
                )
                rows = [dict(text=t, speaker=names[0], type="SPOKEN")
                        for t in ("The “padlock", tail, "Steady!", "she said.")]
                after, _ = apply_source_narration(mark_entries(rows, src_r, "paired_quotes"))
                self.assertEqual(names[0], after[1]["speaker"])

        # F4: remaining non-equivalent mutation survivor guards (B05, B06, B09, B13).
        # B05: U+0300 combining grave accent in _LABEL_COMBINING_MARKS.
        self.assertEqual(
            [(9, "He\u0301le\u0300ne")],
            dialogue_spans.speaker_labels(
                "He\u0301le\u0300ne “Bonjour.”", minimum_repeats=1, speaker_names=["Hélène"]
            ),
        )
        # B06: is_speaker_merge_allowed(name, name) with group labels.
        self.assertEqual(
            frozenset({"crowd", "everyone"}),
            dialogue_spans._get_corroborated_names(("CROWD", "EVERYONE")),
        )
        self.assertEqual(frozenset({"the crowd"}), dialogue_spans._get_corroborated_names(("THE CROWD",)))
        for label_src in ('  Alice “Hello.”', "\u00ad Alice “Hello.”"):
            with self.subTest(label_src=label_src):
                self.assertEqual(
                    [(8, "Alice")],
                    dialogue_spans.speaker_labels(label_src, minimum_repeats=1, speaker_names=["Alice"]),
                )
        # B09: paired curly quotes inside the reply prevent mixed-reprise split.
        b09_src = '"The tide was rising.\n\n"I saw “reef" she said.\n\n"Step “back” now!" he said.'
        self.assertEqual(1, len(_spoken_texts(b09_src)))
        # B13: odd index == 1 mixed reprise still releases.
        b13_src = '"First." "The tide.\n\n"I saw “reef" she said.\n\n"Step back!"'
        self.assertEqual(['First.', 'The tide.\n\n"I saw “reef', 'Step back!'], _spoken_texts(b13_src))

        # Nit 2: 1-consonant Indic Mc + ZWJ asymmetry in speaker_labels.
        self.assertEqual(
            [],
            dialogue_spans.speaker_labels("ക\u0d3e “ഹലോ.”", minimum_repeats=1, speaker_names=["ക\u0d3e"]),
        )
        self.assertEqual(
            [],
            dialogue_spans.speaker_labels(
                "ക\u0d3e\u200d “ഹലോ.”", minimum_repeats=1, speaker_names=["ക\u0d3e\u200d"]
            ),
        )
        self.assertEqual(
            [(6, "പാല്\u200d")],
            dialogue_spans.speaker_labels("പാല്‍ “ഹലോ.”", minimum_repeats=1, speaker_names=["പാൽ"]),
        )

    def test_damage_within_one_paragraph_leaves_its_verse_intact(self):
        # The paragraph starts with a curly quote, but the speech with
        # the damaged title starts after that break. It never continued.
        source = 'Intro.\n\n“Hi” she said. "One\n"Two\n"Three" she sang. "I said “Wait" twice."'
        self.assertEqual(['Hi', 'One\n"Two\n"Three', 'I said “Wait" twice.'], _spoken_texts(source))

    def test_a_damaged_continuation_keeps_the_clean_reading_of_verse(self):
        # The middle line stays in the verse with either closing mark.
        for closer in ('"', '”'):
            source = ('"Verse one\n"Verse two\n"Verse three" she sang. "And I was sure of it.'
                      f'\n\n"But then I saw you{closer} she said.\n\n"Go," he said.')
            with self.subTest(closer=closer):
                self.assertEqual(['Verse one\n"Verse two\n"Verse three',
                                  'And I was sure of it.\n\n"But then I saw you', 'Go,'],
                                 _spoken_texts(source))

    def test_a_reprise_can_need_both_paragraphs_to_repair_its_lines(self):
        for lines in (3, 5, 7):
            speech = '\n"'.join(['Verse'] * lines) + '\n\n"Four\n"Five,'
            with self.subTest(lines=lines):
                self.assertEqual([speech], _spoken_texts(f'"{speech}" she said.'))

    def test_another_curly_opener_does_not_close_the_first_one(self):
        self.assertEqual(["go."], _spoken_texts('“Hi" she said.\n“Bye," he said, "go."'))

    def test_a_tab_after_the_line_break_keeps_the_reopening(self):
        source = '"Wait for me,\n\t"Come back," he said. "Go” now.'
        self.assertEqual(['Wait for me,\n\t"Come back,'], _spoken_texts(source))

    def test_a_repair_covers_every_paragraph_its_pairs_join(self):
        # Both readings carry this speech across its paragraphs, so the repair
        # of the last paragraph's line-start mark covers the first one too.
        speech = '"It was a long night.\n\n"We waited for the\n"rescue," he said.'
        whole = 'It was a long night.\n\n"We waited for the\n"rescue,'
        for source, expected in (
            (speech, [whole]),
            (f'He nodded.\n\n{speech} "Yes."', [whole, "Yes."]),
            # A CRLF hard wrap in the first paragraph: its repair carries the
            # speech into the reprise paragraph, which pairs fully on its own.
            ('"It was late and we were\r\ntired.\r\n\r\n"Are you ready?" she asked.',
             ['It was late and we were\r\ntired.\r\n\r\n"Are you ready?']),
        ):
            with self.subTest(source=source):
                self.assertEqual(expected, _spoken_texts(source))

    def test_a_paragraph_the_old_pairing_reads_is_not_joined_to_a_damaged_one(self):
        # A padded closer at a line start reads as a reopening, which would
        # carry the first speech into the damaged paragraph after it. The
        # first paragraph pairs fully, so both keep the old spans.
        damaged = '"The town was quiet and\n"cold over all" about the hills, said the man.'
        self.assertEqual(['The town was quiet and\n"cold over all'], _spoken_texts(damaged))
        source = f'"We left at dawn, \'go home.\'\n" he said.\n\n{damaged}\n\n"Yes," she said.'
        self.assertEqual(["We left at dawn, 'go home.'", "cold over all", "Yes,"],
                         _spoken_texts(source))

    def test_a_guillemet_reprise_after_a_nested_quote_keeps_the_whole_speech(self):
        from badigadi_source_chunks import _safe_cut_points

        for nested in ("“va-t'en”", ": “Va-t'en.”", '"va-t\'en"', "“va” et “viens”"):
            for nl in self.LINE_BREAKS:
                speech = f"Il m'a dit {nested}{nl}«Alors je suis parti"
                source = f"«{speech}», dit-elle."
                with self.subTest(source=source):
                    self.assertEqual([speech], _spoken_texts(source))
                    self.assertEqual([], [cut for cut in _safe_cut_points(source, "paired_quotes")
                                          if 0 < cut <= len(speech)])
        # A nested quote that does not close leaves the line above open.
        self.assertEqual(["Bye"], _spoken_texts("«Hello” she said.\n«Bye» he said."))

    def test_each_rule_of_the_gate_is_pinned(self):
        for source, expected in (
            # A curly mark owns a straight one only within its paragraph.
            ('“Para one.\n\n"Wait," he said.\n"Go," she said.', ["Wait,", "Go,"]),
            # A `“` that closes German `„` owns no straight mark.
            ('„Gut“ sagte er. "Ja," sagte sie.\n"Nein," sagte er.', ["Gut", "Ja,", "Nein,"]),
            # A narration break ends every quote open before it.
            ("«A dit\nque «B» puis\n\npartit» x.", ["B"]),
            # French spacing: a no-break space after an opener is inside the quote.
            ("«\xa0Hello\nThen she said «\xa0Goodbye\xa0» and left.", ["Goodbye"]),
            ("«\u202fHello\nThen she said «\u202fGoodbye\u202f» and left.", ["Goodbye"]),
            ("«\xa0Hello\n«\xa0Goodbye\xa0» she said.", ["Hello\n«\xa0Goodbye"]),
            # An ordinary space or a line break after an opener still reads as
            # an OCR closer.
            ("«Hello «\nThen she said «Goodbye» and left.", ["Hello «\nThen she said «Goodbye"]),
            ("«Hello\nworld «\nThen she said «Goodbye» and left.",
             ["Hello\nworld «\nThen she said «Goodbye"]),
        ):
            with self.subTest(source=source):
                self.assertEqual(expected, _spoken_texts(source))

    def test_shapes_the_old_pairing_reads_consistently_are_unchanged(self):
        for source, expected in (
            # Round 3 Low 2: an OCR-spaced closer wrapped to the next line.
            ('He said, "Hello there,\n" and left. "OK," she said.', ["Hello there,", "OK,"]),
            ('He said, "Hello there,\r" and left. "OK," she said.', ["Hello there,", "OK,"]),
            # Round 3 Low 3: a line that closes before a reopening.
            ("“He told me, ‘Go home.’\n“So I did,” she said.",
             ["He told me, ‘Go home.’\n“So I did,"]),
            ("«Nous partîmes à l'aube.*\n«Et nous arrivâmes le soir», dit-il.",
             ["Nous partîmes à l'aube.*\n«Et nous arrivâmes le soir"]),
            # Quoted verse and paragraph reprises.
            ("“The sun was shining on the sea,\n“Shining with all his might\n"
             "“He did his very best to make\n“The billows smooth and bright.”\nThen silence.",
             ["The sun was shining on the sea,\n“Shining with all his might\n"
              "“He did his very best to make\n“The billows smooth and bright."]),
            ("“Twinkle, twinkle, little star\n“How I wonder what you are.”",
             ["Twinkle, twinkle, little star\n“How I wonder what you are."]),
            ("«First para.\n«Second para,» he said. Then «Hi,» she said.",
             ["First para.\n«Second para,", "Hi,"]),
            ("« Premier paragraphe.\n«Second paragraphe,» dit-il.",
             ["Premier paragraphe.\n«Second paragraphe,"]),
            ("«Hello\n«Goodbye» she said.", ["Hello\n«Goodbye"]),
            ("«Hello\r\n«Goodbye» she said.", ["Hello\r\n«Goodbye"]),
            ('"A.\r\n"B." x.\r\n"C.\r\n"D." y.', ['A.\r\n"B.', 'C.\r\n"D.']),
            # Glued and padded straight openers on a wrapped speech.
            ('He said—"5 dollars\nplease," and left. "OK," she said.', ["5 dollars\nplease,", "OK,"]),
            ('He said:" Hello there\nfriend," and left. "OK," she said.',
             ["Hello there\nfriend,", "OK,"]),
            ('He said"Hello there my\nfriend," and left. "OK," she said.',
             ["Hello there my\nfriend,", "OK,"]),
            ('"I have been thinking\n", he said. "Come?"', ["I have been thinking", "Come?"]),
            # An OCR-padded opener is not an unclosed opener to refuse.
            ("She said: “ No.\n“Then “why,” he asked.", ["No.\n“Then “why,"]),
            ("“Wait\n“ Stop. “Go,” she said.", ["Wait\n“ Stop. “Go,"]),
            # Every line begins with a mark, so the speech runs on until the mark after a space.
            ('"Wait\n"Stop\n"Listen to "me," she said.', ['Wait\n"Stop\n"Listen to']),
            # Stray marks, inches and nesting.
            ('He held a " thing up.\r\n"Go home," she said.', ["Go home,"]),
            ('"Wait\n"Stop\n"Listen to me," she said.', ['Wait\n"Stop\n"Listen to me,']),
            ('It was 5" wide. "Hi," he said.\n"Bye," she said.', ["Hi,", "Bye,"]),
            ('“He said "hi" to me,” she said. "Ok."', ['He said "hi" to me,', "Ok."]),
        ):
            with self.subTest(source=source):
                self.assertEqual(expected, _spoken_texts(source))

    def test_kept_trade_offs_are_chosen_not_accidental(self):
        for source, expected in (
            # The outer quote has no closer of its own, so it is refused at the
            # line break; the nested quotes stay.
            ("“I told him the word was\nnot “run” but “walk,” she said.", ["run", "walk,"]),
            # A line-start reprise is a reopening, not an unclosed opener.
            ("«Hello\n«Goodbye» she said.", ["Hello\n«Goodbye"]),
            # Missing closing straight quotes no longer swap narration into speech (#3868).
            ('He said, "Hello.\nShe waited. "Come in," he said.', ["Come in,"]),
            ('"A.\n"B." x.\n"C.\n"D." y.', ['A.\n"B.', 'C.\n"D.']),
            # A CRLF wrap before a nested term keeps the nested term inside its speech (#3870).
            ('"You told me\r\n"never" before," she said,\r\n"and I believed you."',
             ['You told me\r\n"never" before,', "and I believed you."]),
        ):
            with self.subTest(source=source):
                self.assertEqual(expected, _spoken_texts(source))

    def test_callers_see_real_speech_and_unswallowed_narration(self):
        # mark_entries, _safe_cut_points and get_attribution_tag_proofs all
        # read spoken_spans.
        from badigadi_source_chunks import _safe_cut_points
        from pass_quality import get_attribution_tag_proofs

        guillemet = "«Hello\nThen she said «Goodbye» and left."
        marked = mark_entries(
            [{"speaker": "A", "text": "Then she said"},
             {"speaker": "NARRATOR", "text": "Goodbye"}],
            guillemet, "paired_quotes",
        )
        self.assertIs(False, marked[0]["spoken"])
        self.assertIs(True, marked[1]["spoken"])

        straight = '“He said hello" she replied.\n"Wait," Alice said.'
        marked_straight = mark_entries(
            [{"speaker": "A", "text": "she replied."},
             {"speaker": "NARRATOR", "text": "Wait,"}],
            straight, "paired_quotes",
        )
        self.assertNotEqual(True, marked_straight[0].get("spoken"))
        self.assertIs(True, marked_straight[1]["spoken"])
        self.assertIn(straight.index("\n"), _safe_cut_points(straight, "paired_quotes"))

        proofs, _continuations = get_attribution_tag_proofs(
            [{"type": "SPOKEN", "speaker": "BOB", "text": "Wait,"}],
            straight,
            established_names=("ALICE", "BOB"),
        )
        self.assertEqual("ALICE", proofs[0]["speaker"])

    def test_pass_quality_reads_line_breaks_through_the_shared_pattern(self):
        import pass_quality

        self.assertIs(dialogue_spans.LINE_BREAK, pass_quality._LINE_BREAK)
        self.assertEqual(["\r\n", "\r", "\n"],
                         re.findall(dialogue_spans.LINE_BREAK, "a\r\nb\rc\nd"))

    def test_distinct_region_checks_copy_nothing_and_search_linearly(self):
        class MeasuredSource(str):
            def __new__(cls, value):
                result = super().__new__(cls, value)
                result.search_extent = result.copied_characters = 0
                return result

            def find(self, needle, start=0, end=None):
                stop = len(self) if end is None else end
                result = super().find(needle, start, stop)
                self.search_extent += max(
                    0, (result + len(needle) if result != -1 else stop) - start)
                return result

            def __getitem__(self, index):
                if isinstance(index, slice):
                    self.copied_characters += len(range(*index.indices(len(self))))
                return super().__getitem__(index)

        for shape, value, expected in (
            ("unclosed_per_line", ("«hello\nworld " * 4096) + "«real»", ["real"]),
            ("reopened_stanza", ("«hello\n" * 4096) + "«real»",
             [("«hello\n" * 4096)[1:] + "«real"]),
        ):
            with self.subTest(shape=shape):
                measured = MeasuredSource(value)
                spans = _call_with_deadline(
                    lambda: dialogue_spans._paired_spans(measured),
                    f"distinct region chain {shape}",
                )
                self.assertEqual(expected, [value[a:b] for a, b in spans])
                self.assertEqual(0, measured.copied_characters)
                self.assertLessEqual(measured.search_extent, 12 * len(value))

    def test_repeated_curly_reopenings_need_no_second_walk(self):
        source = "“para.\n" * 4096 + "x”"
        with patch.object(aisha_quote_conventions, "_get_unclosed_openers",
                          side_effect=AssertionError("unneeded nesting walk")), patch_family(
                [aisha_quote_conventions, dialogue_spans],
                "_PAIRED_MARK_RE", wraps=aisha_quote_conventions._PAIRED_MARK_RE) as marks:
            self.assertEqual([source[1:-1]], _spoken_texts(source))
            marks.finditer.assert_not_called()
        # An earlier mark can pair with the apparent opener.
        self.assertEqual(["a"], _spoken_texts("a»\n«x\n«a»"))
        # A mid-line opener really can take the only closer.
        self.assertEqual(["real"], _spoken_texts("“first\nthen “real”"))

    def test_region_repairs_stay_linear(self):
        for shape, unit, tail in (
            ("straight_unpaired_per_line", '"para.\n', 'x"'),
            ("straight_issue_lines", '“He said hello" she replied.\n"Wait," he said.\n', ""),
            ("straight_issue_lines_crlf", '"He said hello” she replied.\r\n"Wait," he.\r\n', ""),
            ("orphan_curly_beside_straight", '“"x ', ""),
            ("guillemet_unclosed_lines", "«Hello\nThen she said «Bye» and left. ", ""),
            ("nested_wrapped_chain", "«le mot\npas «x» mais «y»,» dit-il. ", ""),
        ):
            with self.subTest(shape=shape):
                assert_linear_time(
                    self, lambda source, shape=shape: _call_with_deadline(
                        lambda: dialogue_spans._paired_spans(source), f"region chain {shape}", HANG_SECONDS),
                    lambda count, unit=unit, tail=tail: unit * count + tail, 2000)


class PrintedSpeakerLabelIssue3907Tests(unittest.TestCase):
    """#3907: printed speaker labels with digits, 1-letter words, leading apostrophes, or 4+ words."""

    def test_printed_speaker_names_with_digits_one_letter_apostrophe_or_four_words(self):
        for names in (
            ["Emma", "Guard 2"],
            ["Player 1", "Player 2"],
            ["Emma", "Guard 1", "Guard 2", "Guard 3"],
            ["Emma", "Mr. X"],
            ["Emma", "Agent 47"],
            ["Emma", "The Voice of Reason"],
            ["Emma", "'Arry"],
            ["Emma", "’Arry"],
            ["Emma", "The Man in the Iron Mask"],
        ):
            with self.subTest(names=names):
                lines = [(name, f"Line {i} of {name} here.") for i in range(6) for name in names]
                source = "\n".join(f"{name} “{line}”" for name, line in lines)
                rows = [{"text": line, "speaker": "NARRATOR"} for _, line in lines]
                entries = apply_dialogue_map(
                    rows, source, speaker_names=[n.upper() for n in names]
                )["entries"]
                got = {
                    n: sum(row["speaker"] == n.upper() for (m, _), row in zip(lines, entries, strict=True) if m == n)
                    for n in names
                }
                self.assertEqual({n: 6 for n in names}, got)

    def test_one_letter_and_uncorroborated_printed_names_stay_rejected(self):
        self.assertEqual([], speaker_labels("\n".join(f"K “Line {i}.”" for i in range(6)), speaker_names=["K"]))
        self.assertEqual([], speaker_labels("\n".join(f"'A “Line {i}.”" for i in range(6)), speaker_names=["'A"]))
        self.assertEqual(
            [],
            speaker_labels("\n".join(f"Guard 2 “Line {i}.”" for i in range(6)), speaker_names=["EMMA"]),
        )
        self.assertEqual(
            [],
            speaker_labels("\n".join(f"2nd Guard “Line {i}.”" for i in range(6)), speaker_names=["2ND GUARD"]),
        )


class GuillemetEllipsisDirectionIssue3908Tests(unittest.TestCase):
    """#3908: one stray guillemet must not flip direction when speech starts with ellipsis or punctuation."""

    def test_stray_guillemet_does_not_flip_ellipsis_or_punctuation_speech(self):
        cases = (
            ("Menu » Chapitre\nElle attend. « … Oui » dit-elle. Il part.", ("«", "»"), ["… Oui"]),
            ("Menu » Chapitre\nElle attend. «… Oui» dit-elle. Il part.", ("«", "»"), ["… Oui"]),
            ("Menu » Chapitre\nElle attend. « ... Oui » dit-elle. Il part.", ("«", "»"), ["... Oui"]),
            ("Menu » Chapitre\nElle attend. «... Oui» dit-elle. Il part.", ("«", "»"), ["... Oui"]),
            ("Menu » Chapitre\nElle attend. « … » dit-elle. Il part.", ("«", "»"), ["…"]),
            ("Menu » Chapitre\nElle attend. «…» dit-elle. Il part.", ("«", "»"), ["…"]),
            ("Menu » Chapitre\nElle attend. « ... » dit-elle. Il part.", ("«", "»"), ["..."]),
            ("Menu » Chapitre\nElle attend. « ? » dit-elle. Il part.", ("«", "»"), ["?"]),
            ("Menu » Chapitre\nElle attend. «!» dit-elle. Il part.", ("«", "»"), ["!"]),
            ("Menu » Chapitre\n« … Oui » dit-elle.", ("«", "»"), ["… Oui"]),
            ("Menu « Chapitre\nElle dit: » … Oui « dit-elle. Il part.", ("»", "«"), ["… Oui"]),
            ("Menu « Chapitre\nElle dit: » … « dit-elle. Il part.", ("»", "«"), ["…"]),
            ("Menu « Chapitre\nElle dit: » Oui «… Il part.", ("»", "«"), ["Oui"]),
            ("Menu « Chapitre\n» Oui « … » Non «", ("»", "«"), ["Oui", "Non"]),
        )
        for text, expected_dir, expected_spans in cases:
            with self.subTest(text=text):
                self.assertEqual(expected_dir, dialogue_spans.get_guillemet_direction(text))
                self.assertEqual(
                    expected_spans,
                    [text[a:b] for a, b in spoken_spans(text, "paired_quotes")],
                )


class HardWrappedSpacedCjkIssue3871Tests(unittest.TestCase):
    """#3871: hard-wrapped Chinese/Japanese text with spaces inside straight quotes."""

    def test_hard_wrapped_spaced_cjk_quotes_do_not_swap_roles(self):
        line = '他说" 你过来 "Tom走了。' * 24
        for width in (17, 23, 29, 37):
            for space in (" ", "\xa0", "\u2009", "\u3000"):
                wrapped = "\n".join(
                    line.replace(" ", space)[at:at + width]
                    for at in range(0, len(line), width)
                )
                with self.subTest(width=width, space=repr(space)):
                    spans = [
                        wrapped[a:b].replace("\n", "").strip(space + " ")
                        for a, b in spoken_spans(wrapped, "paired_quotes")
                    ]
                    self.assertEqual(["你过来"] * 24, spans)

    def test_short_title_above_spaced_cjk_quotes_does_not_swap_roles(self):
        text = '"第一章"\n他说" 你过来 "Tom走了，她说" 我不走。 "Tom坐下了。'
        self.assertEqual(
            ["第一章", "你过来", "我不走。"],
            [text[a:b].strip() for a, b in spoken_spans(text, "paired_quotes")],
        )

    def test_spaced_cjk_quote_after_cjk_colon_before_latin_note_stays_spoken(self):
        text = '他说：" 男子需要的\n很少。 "（note）\n她答，" 好的。 "（ok）'
        self.assertEqual(
            ["男子需要的\n很少。", "好的。"],
            [text[a:b].strip() for a, b in spoken_spans(text, "paired_quotes")],
        )


class StraightQuoteDepthIssues3868And3870Tests(unittest.TestCase):
    """#3868 (missing closer) and #3870 (nested closer "") via paragraph nesting depth."""

    def test_missing_closing_quote_does_not_swap_following_speech_and_narration(self):
        text = (
            'The dog lay by the stove. "Take the lamp, said Clara.\n'
            'Rain ran down the glass. "Then we wait," said Tom.\n'
            'The clock had stopped. "Quiet now," said Clara.\n'
        )
        self.assertEqual(
            ["Then we wait,", "Quiet now,"],
            [text[a:b] for a, b in spoken_spans(text, "paired_quotes")],
        )

    def test_two_missing_closers_in_one_paragraph_keep_clean_speeches_spoken(self):
        text = (
            'The dog lay still. "Take the lamp, said Clara.\n'
            'Rain ran down. "Then we wait," said Tom.\n'
            'The wind rose. "Lock the door, said Clara.\n'
            'The clock stopped. "Quiet now," said Tom.\n'
        )
        self.assertEqual(
            ["Then we wait,", "Quiet now,"],
            [text[a:b] for a, b in spoken_spans(text, "paired_quotes")],
        )

    def test_nested_quotation_at_end_of_speech_keeps_later_speech_spoken(self):
        source = '"She told me "go away."" Ada sat down. "Fine," said Ben.' + '\n\n"Yes."' * 5
        self.assertEqual(
            ['She told me "go away."', "Fine,", "Yes.", "Yes.", "Yes.", "Yes.", "Yes."],
            [source[a:b] for a, b in spoken_spans(source, "paired_quotes")],
        )
        rows = [
            ("She told me go away.", "BEN"),
            ("Ada sat down.", "NARRATOR"),
            ("Fine,", "BEN"),
            ("said Ben.", "NARRATOR"),
            *[("Yes.", "ADA")] * 5,
        ]
        rows = [dict(text=t, type="NARRATOR" if s == "NARRATOR" else "SPOKEN", speaker=s) for t, s in rows]
        entries = apply_dialogue_map(rows, source)["entries"]
        self.assertEqual(["BEN", "NARRATOR", "BEN", "NARRATOR"], [row["speaker"] for row in entries[:4]])

    def test_nested_quotation_at_start_middle_and_adjacent_speeches(self):
        for text, expected in (
            ('""Go away," she told me," said Ben. "Fine."', ['"Go away," she told me,', "Fine."]),
            ('"She told me "I am going" and then left," said Ada. "Good."', ['She told me "I am going" and then left,', "Good."]),
            ('"Hello.""Next."', ["Hello.", "Next."]),
            ('He stared. "..." she replied. "Okay."', ["...", "Okay."]),
            ('He asked "?" and waited. "Yes."', ["?", "Yes."]),
        ):
            with self.subTest(text=text):
                self.assertEqual(expected, [text[a:b] for a, b in spoken_spans(text, "paired_quotes")])

    def test_paragraph_ending_on_closing_quote_after_nested_quote_does_not_merge_next_paragraph(self):
        for text, expected in (
            (
                '"You call it "luck"--"\n\n"Wait a moment," said Ada.',
                ['You call it "luck"--', "Wait a moment,"],
            ),
            (
                '"He whispered "run" at the gate."\n\n\n"Let him go," she said.',
                ['He whispered "run" at the gate.', "Let him go,"],
            ),
            (
                '"She told me "go away" and kept talking.\n\n"Then we walked on."',
                ['She told me "go away" and kept talking.\n\n"Then we walked on.'],
            ),
        ):
            with self.subTest(text=text):
                self.assertEqual(expected, [text[a:b] for a, b in spoken_spans(text, "paired_quotes")])

    def test_unspaced_cjk_straight_quotes_with_ocr_spaces_stay_aligned(self):
        text = '他指着" 甲"字笑道："乙"字好看，" 丙"字更好看．又写了"丁"字。'
        self.assertEqual(
            ["甲", "乙", "丙", "丁"],
            [text[a:b].strip() for a, b in spoken_spans(text, "paired_quotes")],
        )

    def test_exact_tie_prefers_same_line_closer_over_cross_line_neutral_pair(self):
        text = '他说， "第一句没关\n第二行是旁白。\n他答应了"是"，便走了。'
        self.assertEqual(
            ["是"],
            [text[a:b] for a, b in spoken_spans(text, "paired_quotes")],
        )


class CjkReportingTagIssues3869And3202Tests(unittest.TestCase):
    """#3869 and #3202: Chinese and Japanese reporting tags require a pronoun or name subject."""

    def test_long_chinese_and_japanese_speeches_keep_voice_before_reporting_tags(self):
        parts = (
            "你问我那笔钱都到哪里去了。",
            "我们先还了磨坊的账，又还了铁匠铺的账，因为他们两家都有年纪很小的孩子。",
            "这就是全部的实情，我已经不想再说第二遍了。",
        )
        for tag in (
            "她说。", "罗莎说。", "他问道。", "妈妈说。", "她說。", "马威问。", "他低声答道。",
            "那人说。", "她轻轻地说。", "她輕輕地說。", "他冷笑道。", "众人道。",
            "她对他说。", "她對他說。", "他又问。", "老人慢慢地说。", "她回答道。", "曾先生说。",
        ):
            with self.subTest(tag=tag):
                self.assertTrue(dialogue_spans.is_quote_reporting_tag(tag))
                source = "“" + "\n\n".join(parts) + "”" + tag + "\n\n“一。”“二。”“三。”“四。”“五。”"
                rows = [dict(text=t, type="SPOKEN", speaker="ADA") for t in parts]
                spks = [row["speaker"] for row in apply_dialogue_map(rows, source)["entries"]]
                self.assertEqual(["ADA", "ADA", "ADA"], spks)

        for tag in ("と彼は言った。", "と母は言った。", "と花子は答えた。", "とアリスは尋ねた。", "と父は言いました。"):
            with self.subTest(tag=tag):
                self.assertTrue(dialogue_spans.is_quote_reporting_tag(tag))

    def test_cjk_speech_clauses_and_first_person_are_not_reporting_tags(self):
        for non_tag in (
            "明天继续说。", "回头接着说。", "大家继续说。", "可以接着说。",
            "应该大声说。", "必须大声说。", "最好小声说。", "有人小声说。",
            "无人大声说。", "坐下继续说。", "当时他轻声说。", "各位继续说。",
            "我说。", "你说。", "我们说。", "听说。", "据说。", "别说。", "门关上了。",
            "慢慢说。", "老實說。", "快点回答！", "下水道。", "新闻报道。",
            "法律顾问。", "民间传说。", "曾经说。", "她对我说。",
            "哭着说。", "早知道。", "孔孟之道。",
            "とりあえずは答えた。", "ともだちが答えた。", "となりが答えた。",
            "としよりが言った。", "とくにかれが答えた。", "と私たちは答えた。",
            "と僕たちは言った。", "と花子はそうは言った。", "と言った。",
        ):
            with self.subTest(non_tag=non_tag):
                self.assertFalse(dialogue_spans.is_quote_reporting_tag(non_tag))
                self.assertFalse(dialogue_spans._has_reporting_clause(non_tag))


class StraightQuoteEdgeGuardTests(unittest.TestCase):
    """Listener-visible guard tests covering every edge branch of straight-quote depth and CJK spacing."""

    def test_spaced_quotes_with_three_to_one_unspaced_edges_stay_spaced(self):
        # 3 unspaced line edges vs 1 spaced line edge (<= 4x) keeps spacing == 0 so
        # spaced non-CJK quotations do not flip speech and narration (#3871).
        text = (
            'ก"ข"\n'
            'ค"ง"\n'
            'จ"ฉ"\n\n'
            'เขาพูด" สวัสดี "เธอตอบ" ลาก่อน "แล้วไป\n'
            '" ไปเถอะ "เขาว่า'
        )
        self.assertEqual(
            ["ข", "ง", "ฉ", "สวัสดี", "ลาก่อน", "ไปเถอะ"],
            [text[a:b] for a, b in spoken_spans(text, "paired_quotes")],
        )

    def test_spaced_cjk_lookback_scans_past_three_punctuation_and_newline_chars(self):
        # Even when spacing < 0 (9 unspaced vs 2 spaced edges), scanning back up to
        # 4 chars past `——\n` finds CJK context before a spaced quote before Latin text.
        text = (
            '他说"甲"\n她说"乙"\n他说"丙"\n她说"丁"\n他说"戊"\n'
            '她说"己"\n他说"庚"\n她说"辛"\n他说"壬"\n\n'
            '他说——\n" 男子需要的\n很少。 "Tom走了。她答……\n" 好的。 "Tom笑了。'
        )
        self.assertEqual(
            ["男子需要的\n很少。", "好的。"],
            [text[a:b] for a, b in spoken_spans(text, "paired_quotes")][-2:],
        )

    def test_cjk_fullstop_followed_by_space_and_quote_closes_speech(self):
        text = '他说："好． "鳳姐道，可以。"'
        self.assertEqual(["好．"], [text[a:b] for a, b in spoken_spans(text, "paired_quotes")])

    def test_hard_wrapped_cjk_opener_stays_neutral_and_keeps_following_quote(self):
        text = '他说 "一\n写着是"\n贾氏宗祠。"'
        self.assertEqual(["贾氏宗祠。"], [text[a:b] for a, b in spoken_spans(text, "paired_quotes")])

    def test_post_nested_paragraph_ending_on_closer_does_not_reopen_next_paragraph(self):
        text = '"He cried, "Come back!"\n\n"Next speaker," she said.'
        self.assertEqual(
            ['He cried, "Come back!', "Next speaker,"],
            [text[a:b] for a, b in spoken_spans(text, "paired_quotes")],
        )

    def test_nested_quote_cannot_cross_a_blank_line(self):
        text = '"He started, "Wait a minute.\n\n" and left."'
        self.assertEqual(
            ['Wait a minute.\n\n" and left.'],
            [text[a:b] for a, b in spoken_spans(text, "paired_quotes")],
        )

    def test_closer_shaped_stray_marks_do_not_pair_across_crlf_break(self):
        text = 'a." a." a." \r\na." '
        self.assertEqual(["a."], [text[a:b] for a, b in spoken_spans(text, "paired_quotes")])

    def test_exact_neutral_tie_prefers_same_line_pair_over_cross_line_pair(self):
        text = 'He said, "unclosed\nline two x"foo"y end. Also "Done," she said.'
        self.assertEqual(
            ["foo", "Done,"],
            [text[a:b] for a, b in spoken_spans(text, "paired_quotes")],
        )

    def test_nested_question_mark_reply_opens_depth_two_instead_of_closing_outer_speech(self):
        text = '"He asked me "?" and waited." "Yes."'
        self.assertEqual(
            ['He asked me "?" and waited.', "Yes."],
            [text[a:b] for a, b in spoken_spans(text, "paired_quotes")],
        )


class StraightQuoteShapeRuleTests(unittest.TestCase):
    """Each rule that tells an opening straight mark from a closing one.

    `<` and `>` stand for the marks of a speech; a plain `"` lies inside a speech
    or is the damaged mark.
    """

    def assert_speeches(self, *marked_texts):
        for marked in marked_texts:
            text = marked.replace("<", '"').replace(">", '"')
            expected = [part.split(">")[0].strip() for part in marked.split("<")[1:]]
            with self.subTest(text=text):
                self.assertEqual(expected, [text[a:b].strip() for a, b in spoken_spans(text, "paired_quotes")])

    def test_a_speech_can_begin_with_a_stop_or_a_dash(self):
        self.assert_speeches(
            "<?> he wrote.\n\n<We ran.>",
            "<.45 calibre,> he said. <We ran.>",
            "Go. <.45 men ran on.> He sat. <Yes,> he said.",
            "<It was nothing-->—he stopped—<—come down.>",
            "<We ran on)>[4] He sat. <Yes,> he said.",
            "<'All was \"good.\"'> He left. <We ran.>",
        )

    def test_a_chinese_mark_opens_only_after_a_line_start_a_colon_or_a_bracket(self):
        self.assert_speeches(
            "<走吧， >他低声说。<我再也没有见过他。>",
            "他說： <走吧。>她笑了。<好。>",
            "他说：<——走吧。>她笑了。<好。>",
            "他看了看日历。<4月1日出发。>他说。",
            "<倒了『好』>[4]向导說。<走吧。>",
        )

    def test_a_latin_name_beside_a_chinese_or_japanese_mark_proves_nothing(self):
        self.assert_speeches(
            "<你好，Tom！>Ann说。<你好。>",
            "<你认识Tom？>Ann问他。他走到窗前看了很久。<不认识。>",
            "<OK，>Tom说，<走吧。>",
            "<Tom……>Ann说。<OK——>Tom说。<走吧。>",
            "<你好（Tom）>Ann说。<现在是1920。>Tom说。<你好，Tom～>Ann说。<好。>",
            '<……>"Tom说。\n\n<？>',
            "<行こう、Tom！>Annは言った。<うん。>",
        )

    def test_chinese_marks_can_hold_a_sign_or_nothing(self):
        self.assert_speeches(
            '他常用<大馬虎>這句話嚇人。這三個字寫起來，須是""。我走了。<走吧。>他說。',
            '<もう行こう、>"と彼は言った。\n彼は紙に<？>と書いた。\n彼女は紙に<！>と書いた。',
        )

    def test_a_thai_or_hindi_vowel_sign_belongs_to_its_word(self):
        self.assert_speeches(
            "<ฝนตกทั้งสัปดาห์>ชายชราถาม\nเขาหันมาถามว่า<ใครเอาเสื้อฉันไป>",
            '<अगर रास्ता>--कुछ देर कोई नहीं बोला--"<अभी खुला है।>',
        )

    def test_a_lost_space_costs_no_letter(self):
        self.assert_speeches(
            "<Stop that!>he said. <I never saw him.>",
            '<Stop that!>he said. <I never saw him.>"',
            '<Она читала "дом" у огня.>Он закрыл дверь и сел.',
            '<"La barca è pronta." sussurrò lei. Ha piovuto tutta la settimana.>Chiuse la porta.\n'
            '<Smettila subito!\n"Dobbiamo partire.>',
        )

    def test_a_doubled_mark_costs_no_letter(self):
        self.assert_speeches(
            '<당장 그만둬!>"라고 철수가 대답했다, <누가 내 외투를 가져갔어?>',
            '<马上住手！>"李雷答道。<走吧。>她说。<船已经准备好了。>',
            '（<——我们跑了>"他说。<好。>他说。',
            '<谁拿了我的外衣？>12 他关上门，坐了下来。\n"<走吧。>',
            "<もう行かなければ、>\"と太郎が答えた。<彼女は言った。'雨だった。'>",
            '<We ran home>".Then he sat.\n<Yes,> he said.',
            "<We left.> <I love coffee>… <It rained.> \nNobody… <Miss Reed.>… <None left.>… <We agree.>\n"
            'He sat. <We may.>" <Goodbye—sweet Ann>… ',
        )

    def test_one_mark_can_close_a_speech_and_the_quotation_at_its_end(self):
        self.assert_speeches(
            '<Si voltò e chiese, "C\'è ancora del pane?">Nessuno parlò.',
            '<He turned and asked: "Is there any bread left?>',
            '<Who took my coat? "The boat is ready.>\n<We must go,> said Clara.\n'
            "<Is there any bread?> asked Tom, <I never saw him.>",
        )

    def test_a_speech_runs_on_over_a_single_line_break(self):
        self.assert_speeches(
            'He sat down. <The aunt was poor, and she had seen as\nlittle as\n"good money,> he said.',
            '他走了。<我们跑了\n"我们跑了>他坐下。<好。>他说。',
            '他走了。<5个人跑了\n"5个人跑了>。他坐下。<好。>他说。',
            '<好。><没有人受伤，船已经准备好了。\n"我们该走了。>他坐下来。',
            "　<好，好，好，谁拿了我的外衣？><\n好。><我们该走了，>",
            '彼女は言った、<もう行かなければ。\n"二度と会わなかった。\n"一週間ずっと雨だった。>',
            '<ฉันไม่เคยเจอเขาอีกเลย\n"ฝนตกทั้งสัปดาห์ เราต้องไปแล้ว\n"ยังมีขนมปังไหม>เธอกระซิบ',
            '< 下了整整一个星期的雨。走吧。\n"谁拿了我的外衣？下了整整一个星期的雨。>',
        )

    def test_a_padded_or_doubled_mark_at_a_line_start_opens(self):
        self.assert_speeches(
            '< The boat is ready.\n\n"Nobody was hurt,> said Clara.',
            'He sat.\n\n< the boat is ready.\n\n"Nobody was hurt,> said Clara.',
            '他坐下来。\n\n< 我们该走了。\n\n"走吧。>她说。',
            '"<船已经准备好了。\n"还有面包吗？>',
            '"<我们该走了。\n\n"没有人受伤。>她说。',
            '他坐下来。\n"<我们该走了。\n"没有人受伤。>她说。',
            '<I ran down the hill.\n" Stop, said the guard. He waited.\n"I looked back.>\nHe nodded.\n<Good,> she said.',
            # A small letter or no word behind it: the mark closes the line above.
            '<Wait.\n> she said. He sat.\n<Good,> she said.',
            '<Go home.\n> . . . He sat.\n<Good,> she said.',
        )

    def test_a_space_before_a_note_or_a_dash_costs_no_letter(self):
        self.assert_speeches(
            "<Nobody was hurt? >12\n\n<The boat is ready.>",
            'He read, <They wrote, "1885, June or July," and signed it.> <Yes,> she said.',
            "<船准备好了。 >[4]他坐下来。<没有人受伤？>12",
            "<船准备好了 >—他坐下来—<没有人受伤。>",
        )

    def test_a_line_of_fixed_width_breaks_anywhere(self):
        """The break before a mark says nothing about the mark, whichever width cuts the page."""
        page = ("他们沿着河边走了很久，天快黑了，街上一个人也没有。老人关上门点了灯，坐在窗前等孩子们回来。"
                "风起来了，河水慢慢地涨上来，把小船推到了石桥的另一边。那天晚上谁也没有睡着，大家都在听外面的雨声。\n"
                "　　<下了整整一个星期的雨。>他说。<好。><谁拿了我的外衣？>她关上门点了灯。<走吧！><好。>他说：<走吧。>\n"
                "　　<没有人受伤，我们该走了，船已经准备好了。>老人低声说。<我们再也没有见过他，我们再也没有见过他。>")
        for width in range(20, 41):
            cut = re.sub(rf"([^\n]{{{width}}})(?=[^\n])", r"\1\n", page)
            self.assert_speeches(cut, cut.replace("\n", "\r\n"))

    def test_quoted_terms_inside_a_chinese_or_japanese_speech_stay_in_it(self):
        self.assert_speeches(
            '甲說：<你好。>乙說：<他說的"自由"，你信嗎？這就是"面子"，懂了吧？>大家笑了。甲說：<走吧。>',
            '甲說：<你好。>乙說：<他告訴我：‘這是"自由"，那是"面子"。’>大家笑了。',
            '花子は<彼は‘あれは"自由"、これは"面子"。’と言った。>と答えた。太郎は<行こう。>と言った。',
            '"<五月三日——>雨が降った。\n\n<ええ。>',
        )

    def test_a_quoted_term_can_hold_latin_letters_a_comma_or_a_stop(self):
        self.assert_speeches(
            '<他寫了"OK"，我寫了"No"，誰對呢？>她問。<我也不知道。>小李說。',
            '<這是"A計劃"，那是"New York"，懂嗎？>她問。',
            '<有人說"你好，世界"，有人說"再見，朋友"，懂嗎？>她問。',
            '<他說"走吧！"，我說"好。"，誰走了呢？>她問。',
            '<這叫"天地玄黃宇宙洪荒日月盈昃辰宿"，那叫"面子"，懂嗎？>她問。',
            '<彼は"やあ、君"、私は"OK"、と書いたのだ。>と彼女は言った。',
            # A comma, or a stop with no sign behind the mark, ends a tag.
            '<走吧>他说，<天晚了>她说。',
            # Between two short speeches stands a tag, not a term.
            '<走吧>他說<天晚了>她說<我知道>他笑<快點>。',
            '<不，>老王喊道。<我本来要>他说。<\n我看见12个人。>',
        )

    def test_many_quoted_terms_do_not_swap_the_roles_of_a_page(self):
        """What a term costs must not add up until swapping the whole page is cheaper."""
        lines = (
            '　　<先是"规矩"，后来又是"面子"，现在怎么办，>她说。他们沿着河走了很远。',
            '　　她小声说：<你写的是"自由"，我写的是"面子"，谁对呢。>老人坐在火边。<不，>她说。',
            '　　<先是"OK"，后来又是"老朋友"，现在怎么办。>',
            '　　钟敲了九下。谁也没有动。',
            '　　老人坐在火边。<你写的是"A计划"，我写的是"规矩"，谁对呢，>他问。',
        )
        for count in (5, 20, 60):
            page = [lines[index % len(lines)] for index in range(count)]
            self.assert_speeches("\n".join(page), "\n".join(line.strip("　") for line in page))
        self.assert_speeches(
            '<先是"新世界"，后来是"面子"，现在又是"OK"，我不懂！\n>\n<先是"面子"，后来是"规矩"，现在又是"A计划"，我不懂！\n>\n'
            '谁也没有动。老人坐在火边。\n<先是"规矩"，后来是"新世界"，现在又是"OK"，我不懂！\n>',
            # A term that ends its line does not end the speech.
            '<先係"規矩"，後來係"OK"，而家又係"A餐"\n，我唔明>。',
        )

    def test_a_slip_stays_in_its_own_chinese_or_japanese_line(self):
        below = ("老人坐在火边。<好。>他说。\n<天黑以前，我们得走。>她关上门。<好。>\n"
                 "她把灯放在桌上。<你在这里等我。>老人说。<好。>")
        self.assert_speeches(
            '她笑了。<不，>他说。"我在门口看见他了。\n' + below,
            '她笑了。<不，>他说。我在"门口看见他了。\n' + below,
            # The first line can be read in two ways.
            '她笑了。"不，<他说。我在门口看见他了。>\n' + below,
        )

    def test_lines_of_no_fixed_width_keep_the_roles_of_a_page(self):
        """A speech may end in a line in which another one begins, over and over."""
        for paragraphs in (
            ('船长看着他说，<这条路我走了三十年。\n哪里有坑我都知道，>他停了一下，<你跟着我，\n不会摔着。>船长笑了。',
             '<天快黑了，\n我们走吧，>孩子说，<家里还有人\n等我们回去。>没有人回答他。海风吹得窗子响个不停。'),
            ('<潮は夜中に引く。\n先に船をつないで>と言い、<霧が晴れたら\n出よう>と笑った。船長は帽子をかけた。',
             '花は聞いた。<誰が\n電報を打ったの>と言い、<私は\n知らない>と首を振った。窓がずっと鳴っていた。'),
        ):
            for count in (1, 2, 3, 20):
                page = [paragraphs[index % 2] for index in range(count)]
                self.assert_speeches("\n".join(page), "\n\n".join(page))
        # A slip still stays in its own line.
        below = "老人说，<好，>他点了头，<走吧。>她笑了。\n" * 4
        self.assert_speeches('她笑了。"我在门口，他说。\n' + below, '她笑了。我在门口，"他说。\n' + below)

    def test_a_chinese_word_does_not_change_the_english_lines_of_a_page(self):
        english = 'She whispered, <My mother always said,\n"Come back at once," but I never\nlistened!>'
        for word in ("家", "OK"):
            self.assert_speeches(f"He wrote <{word}> on the wall.\n" + "\n".join([english] * 3))

    def test_any_mark_of_a_line_can_show_that_it_is_chinese_or_japanese(self):
        self.assert_speeches(
            # Only the first mark of a line has a Chinese sign behind it.
            '船长指着海面说，\n<灯塔上的人昨晚没有点灯，\n>修女轻声回答。\n大家叫它<好人>，\n也有人叫它<月亮湾>。',
            # The last line of a text counts too.
            '守塔人问，<那封电报是谁拍的，\n>阿梅问。\n牌子上写着<老地方>和<七号码头>。',
        )

    def test_a_reply_that_holds_only_signs_is_a_speech(self):
        for signs in ("？", "！？", "？？？", "?!", "？……"):
            self.assert_speeches(
                f'他喊：<{signs}>她笑了。\n她喊：<{signs}>\n<好。>他说。',
                f'他喊：<{signs}>她喊：<{signs}>他们都笑了。\n<好。>他说。',
                f'<行こう>と彼は言った。<{signs}>\n彼女は笑った。<はい>',
            )

    def test_a_speech_of_several_chinese_or_japanese_paragraphs_runs_on(self):
        self.assert_speeches(
            # Each paragraph opens with a mark of its own, behind an ideographic space.
            '　　<好。你在这里等我。\n　　"不要开门。天黑了。\n　　"我马上回来。>\n　　老人坐在火边。<好，>他说。',
            '　　<はい。戸を閉めなさい。\n　　"私はすぐ戻る。>\n　　老人は火のそばに座っていた。<はい。>',
            # Marks stand only at both ends.
            '<好。你在这里等我。\n不要开门。天黑了。\n我马上回来。>\n老人坐在火边。<好，>他说。',
            '　　<はい。戸を閉めなさい。\n　　私はすぐ戻る。>\n　　老人は火のそばに座っていた。<はい。>',
            # The closing mark has a line of its own.
            '　　<你在这里等我，不要开门。信的事。\n　　"信的事。信的事。\n　　"走吧。\n>',
        )
        # In a language with word spaces a line with two marks says nothing.
        self.assert_speeches('She whispered, <My mother always said,\n"Come back at once," but I never\nlistened!>')

    def test_a_line_that_keeps_a_stop_off_a_line_start_has_the_fixed_width(self):
        """Such a line runs up to two signs over, or up to two signs short."""
        self.assert_speeches(
            '　　<先是"规\n矩"，后来是"面\n子"，我不懂。>\n　　他们沿着河走了\n很远，天快黑了，街\n上没有人。',
            '　　<先是"规矩"，后来是"面子\n"，我不懂。><先是"规矩"，后来是"面子"，我不懂。>\n　　<先是"规矩"，后来是"面\n子"，我不懂。>\n'
            '　　<先是"规矩"，后来是"\n面子"，我不懂。>谁也没有动。\n　　她笑了。<不。>',
        )

    def test_a_line_of_fixed_columns_breaks_anywhere(self):
        """A straight mark or a Latin letter fills one column, a Chinese sign two."""
        page = ("他们沿着河边走了很久，天快黑了，街上一个人也没有。老人关上门点了灯，坐在窗前等孩子们回来。"
                "风起来了，河水慢慢地涨上来，把小船推到了石桥的另一边。那天晚上谁也没有睡着，大家都在听外面的雨声。\n"
                "　　<好。><走吧！><OK！>Tom说。<好。><谁拿了我的外衣？>她关上门。<Tom！><好。>他说：<走吧。>\n"
                "　　<好。><没有人受伤。><走吧。>老人低声说。<好。><走吧！><我们再也没有见过他，我们再也没有见过他。>")
        for columns in range(19, 81):
            lines = []
            for line in page.split("\n"):
                cut, used = "", 0
                for char in line:
                    wide = 1 if char.isascii() else 2
                    if used + wide > columns:
                        cut, used = cut + "\n", 0
                    cut, used = cut + char, used + wide
                lines.append(cut)
            self.assert_speeches("\n".join(lines))

    def test_only_a_break_at_the_fixed_width_says_nothing(self):
        self.assert_speeches(
            # Paragraphs of one length, alone or below one line or a list that ends on a letter.
            '<下了整整一个星期的雨，我们再也没有见过他。\n"船已经准备好了，没有人受伤，我们该走了。\n'
            '"谁拿了我的外衣？那天晚上他们都没有回家。>',
            '天快黑了，街上一个人也没有，他坐在窗前等她\n<下了整整一个星期的雨，我们再也没有见过他。\n'
            '"船已经准备好了，没有人受伤，我们该走了。>',
            "第一回　老人独坐河边等船归　孩子夜半听风声\n第二回　小城一夜风雨满街巷　故人千里寄书来\n"
            '<下了整整一个星期的雨，我们再也没有见过他。\n"船已经准备好了，没有人受伤，我们该走了。\n'
            '"谁拿了我的外衣？那天晚上他们都没有回家。\n"我们沿着河边走了很久，街上一个人也没有。\n'
            '"天快黑了，还有面包吗？没有人回答他的话。\n"走吧，天快黑了，我们明天早上再去看看他。\n'
            '"我们沿着河边走了很久，街上一个人也没有。>',
            # Two lines of verse.
            '河水流过石桥\n明月照着小船\n<我们该走了。\n"走吧。>',
            # The short last line of a paragraph; a full last line before an indented or an
            # empty line, or with a footnote mark.
            "他们沿着河边走了很久，街上一个人也没有，天\n快黑了。<下了整整一个星期的雨，我们再也没有\n"
            '见过他。\n"我们该走了。>他说。',
            "    <下了整整一个星期的雨我们再也没\n有见过他！><好，没有人受伤，我们该走了。\n"
            '    "船已经准备好了。>他们沿着河边走\n了很久。',
            "第一回　老人独坐河边等船归　孩子夜半听风声雨\n\n第二回　小城一夜风雨满街巷　故人千里寄书来到家\n\n"
            '<我们该走了？\n\n"走吧，他低声问李雷要不要一起去河边看船，好，>[4]她关上门，点了灯。',
            "<下了整整一个星期的雨，那天晚上谁也没有\n睡着！>她低声说：<我们该走了，船已经准备\n"
            "好了，没有人受伤，谁拿了我的外衣呢？>12\n<走吧，我们该走了！><好，走吧。>",
        )
        # A book in other marks is read as it stands.
        text = ("　她低声说：「好，谁拿了我的外衣，」「\n船已经准备好了，船已经准备好了，下了整整\n"
                "一个星期的雨她低声说我们该走了船已经准\n备，\n　「好，没有人受伤。」天快黑了，街上一个人\n也没有。")
        self.assertEqual(["好，谁拿了我的外衣，", text[text.index("船"):text.index("」天")]],
                         [text[a:b].strip() for a, b in spoken_spans(text, "paired_quotes")])

    def test_a_stray_mark_does_not_take_the_next_line(self):
        self.assert_speeches(
            'She read "! by the fire. The wind moved.\n<We should leave now.>',
            '<"Is there any bread?" said Tom. We must go.>Nobody spoke.\n'
            "Nobody spoke. Nobody moved.\n<I never saw him,> he whispered.",
            '<How odd.> Tom sat.\n"<Bring it.> Ann rose.\nNobody spoke.\n<"Who?" asked Tom. The boat is ready.>',
        )


class CjkKoreanStraightCloserTests(unittest.TestCase):
    """#3052: clean CJK/Korean straight closers after sentence punctuation."""

    def test_cjk_and_korean_glued_straight_closers_certify_in_auto(self):
        from three_pass_generate import quote_regions_decision

        nfd_ko = unicodedata.normalize("NFD", '"지금 출발해야 해."라고 민수가 말했다.')
        for src, close_pos, expected_spoken in (
            ('王明说:"快走吧。"林芳应了一声:"好。"', 9, ["快走吧。", "好。"]),
            ('"지금 출발해야 해."라고 민수가 말했다.', 11, ["지금 출발해야 해."]),
            ('王明说："快走吧！"林芳应了一声："好！"', 9, ["快走吧！", "好！"]),
            ('王明问："你去吗？"林芳答："去。"', 9, ["你去吗？", "去。"]),
            ('王明说:"快走吧!"林芳说:"好?"', 9, ["快走吧!", "好?"]),
            ('王明说:"快走吧。"㐀点了点头。', 9, ["快走吧。"]),
            ('王明说:"快走吧。"𠀀点了点头。', 9, ["快走吧。"]),
            ('王明说:"快走吧。"𰀀点了点头。', 9, ["快走吧。"]),
            ('王明说:"快走吧。"豈点了点头。', 9, ["快走吧。"]),
            ('"すぐ行こう！"と花子が言った。', 7, ["すぐ行こう！"]),
            ('太郎は言った:"すぐ行こう。"花子が答えた:"うん。"', 14, ["すぐ行こう。", "うん。"]),
            ('"行こう？"ケントがうなずいた。', 5, ["行こう？"]),
            ('"行こう。"ㇰと言った。', 5, ["行こう。"]),
            ('"行こう。"ｶﾅが答えた。', 5, ["行こう。"]),
            ('"조심해!"라고 철수가 외쳤다.', 5, ["조심해!"]),
            ('"어디 가?"라고 영희가 물었다.', 6, ["어디 가?"]),
            ('"지금 출발해야 해..."라고 민수가 말했다.', 13, ["지금 출발해야 해..."]),
            (nfd_ko, nfd_ko.index('"', 1), [unicodedata.normalize("NFD", "지금 출발해야 해.")]),
            ('"진짜?"ㅋ 민수가 웃었다.', 4, ["진짜?"]),
            ('他走了。"快走吧。"林芳说。', 9, ["快走吧。"]),
        ):
            with self.subTest(src=src):
                self.assertEqual('"', src[close_pos])
                self.assertTrue(dialogue_spans.is_glued_cjk_closer(src, close_pos))
                self.assertFalse(dialogue_spans._is_closer_shaped(src, close_pos))
                qa = analyze_outer_quote_regions(src, auto_quote_roles=True, earlier_reading=False)
                self.assertFalse(qa.get("auto_quote_unverified"))
                mode, reason = quote_regions_decision("auto", src, qa, with_reason=True)[1:]
                self.assertEqual("quote_presegmented", mode, reason)
                self.assertEqual(expected_spoken, [r["text"] for r in qa["regions"] if r["type"] == "SPOKEN"])
                self.assertEqual(expected_spoken, [src[a:b] for a, b in spoken_spans(src, "paired_quotes")])
                earlier_qa = analyze_outer_quote_regions(src, auto_quote_roles=True, earlier_reading=True)
                self.assertEqual((None, "auto_quote_unverified"),
                                 quote_regions_decision("auto", src, earlier_qa, with_reason=True)[1:])

        # Full-width straight quote also counts.
        self.assertTrue(dialogue_spans.is_glued_cjk_closer('王明说：＂快走吧。＂林芳说。', 9))

        # Only marks of the current paragraph count, and marks after numbers are excluded.
        for src, pos, closes in (
            ('"你好。\n\n"快走吧。"林芳说。', 11, True),
            ('"快走吧。"林芳说。\n\n"你好。', 5, True),
            ('他说。"\n\n他走了。"快走吧。"林芳说:"好。', 15, False),
            ('木板宽6"左右。"快走吧。"林芳说。', 13, True),
            ('王明说:"快走吧。"', 9, False),
        ):
            with self.subTest(paragraph=src):
                self.assertEqual('"', src[pos])
                self.assertIs(closes, dialogue_spans.is_glued_cjk_closer(src, pos))
        self.assertFalse(dialogue_spans.is_glued_cjk_closer('"', 1))

        # Opposite cases stay False: non-CJK scripts, digits, Hangul fillers, deferred Hangul
        # extensions (Halfwidth Hangul, Jamo Extended-A), terms without sentence punctuation,
        # commas, colons, U+2026 ellipsis, spaces, inch marks, contractions, non-straight marks,
        # glued openers, unpaired paragraphs, and position 0.
        for src, pos in (
            ('"Wait."said Jim.', 6),
            ('"Stop!"shouted Jim.', 6),
            ('"Why?"asked Jim.', 5),
            ('"Attends."dit-il.', 9),
            ('"Warte."sagte er.', 7),
            ('"Стой."сказал он.', 6),
            ('"Στάσου."είπε.', 8),
            ('"חכה."אמר.', 5),
            ('"انتظر."قال.', 7),
            ('"रुको."कहा।', 6),
            ('"รอ."เขาพูด', 4),
            ('"Wait."2 said Jim.', 6),
            ('王明说:"快走吧。"2林芳说。', 9),
            ('王明说:"快走吧。"２林芳说。', 9),
            ('王明说:"快走吧。"Tom说。', 9),
            ('王明说:"快走吧。"Ａ林芳说。', 9),
            ('"你好。"\u3164他说', 4),
            ('"你好。"\u115f他说', 4),
            ('"你好。"\u1160他说', 4),
            ('"你好。"\uffa0他说', 4),
            ('"你好。"\uffa1他说', 4),
            ('"你好。"\ua960他说', 4),
            ('"猫"が好きだ。', 2),
            ('他写下了"风"字。', 6),
            ('"사과"라고 적혀 있었다.', 3),
            ('"快走吧，"林芳说。', 5),
            ('他走了。"快走吧。"林芳说。', 4),
            ('"快走吧…"林芳说。', 5),
            ('"快走吧。 "林芳说。', 6),
            ('木板宽6"左右。', 4),
            ("I don't know.", 5),
            ('»你好。»林芳说。', 4),
            ('王明说:"快走吧。"林芳应了一声:"好。', 9),
            ('王明说:快走吧。"林芳说。', 8),
            ('지금 출발해야 해."라고 민수가 말했다.', 10),
            ('"林', 0),
            ('"你好。', 0),
            ('"...你好。"', 0),
        ):
            with self.subTest(negative=src, pos=pos):
                self.assertIn(src[pos], ('"', "'", "»"))
                self.assertFalse(dialogue_spans.is_glued_cjk_closer(src, pos))

        # Glued openers after sentence punctuation must not break carried inner terms,
        # verse reopen, or 3-mark curly-title spans.
        from pass_quality import _get_carried_paragraph_reading
        for term_src in ('"사과" ."안녕?"', '"猫"。"犬"と言った。', '"사과" 그가 말했다."안녕?"'):
            with self.subTest(carried=term_src):
                ana = {"unverified_carried_ranges": [(0, 0)], "initial_outer_opener": '"'}
                self.assertTrue(_get_carried_paragraph_reading(term_src, ana).get("regions"))
        for verse_src, expected in (
            ('"first\n"second\n"third\nhe said."안녕?"', ['second\n"third\nhe said."안녕?']),
            ('"first\n"second\n"third\nhe said."안녕?" "x', ['second\n"third\nhe said."안녕?']),
            ('"first\n"second\n"third".', ['first\n"second\n"third']),
        ):
            with self.subTest(verse=verse_src):
                self.assertEqual(expected, [verse_src[a:b] for a, b in spoken_spans(verse_src, "paired_quotes")])
        for title_src, kept_spoken in (
            ('他说:"“书名”他说。"好"她。', ["书名", "好"]),
            ('그가 말했다:"“제목”그가 말했다."좋아"그녀.', ["제목", "좋아"]),
        ):
            with self.subTest(curly_title=title_src):
                qa = analyze_outer_quote_regions(title_src, auto_quote_roles=True, earlier_reading=False)
                self.assertTrue(qa.get("auto_quote_unverified"))
                self.assertEqual(kept_spoken, [r["text"] for r in qa["regions"] if r["type"] == "SPOKEN"])

        for damaged in (
            '"Wait."said Jim.',
            '"你好。"\u3164他说',
            '"你好。"\u115f他说',
            '"你好。"\u1160他说',
            '"你好。"\uffa0他说',
            '"猫"が好きだ。',
            '"사과"라고 적혀 있었다.',
            '王明说:"快走吧。"2林芳说。',
            '王明说:"快走吧。"林芳应了一声:"好。',
            '王明说:快走吧。"林芳说。',
            '지금 출발해야 해."라고 민수가 말했다.',
        ):
            with self.subTest(damaged=damaged):
                qa = analyze_outer_quote_regions(damaged, auto_quote_roles=True, earlier_reading=False)
                self.assertEqual((None, "auto_quote_unverified"),
                                 quote_regions_decision("auto", damaged, qa, with_reason=True)[1:])

        # Clean spaced inch mark, plural apostrophe, and English straight quote stay unchanged.
        self.assertTrue(dialogue_spans._is_closer_shaped('The board is 6" wide.', 14))
        self.assertTrue(dialogue_spans._is_closer_shaped("The dogs' bowls were empty.", 8))
        self.assertEqual([], spoken_spans('The board is 6" wide.', "paired_quotes"))
        en_qa = analyze_outer_quote_regions('"Wait," said Jim.', auto_quote_roles=True, earlier_reading=False)
        self.assertEqual("quote_presegmented", quote_regions_decision("auto", '"Wait," said Jim.', en_qa)[1])

    def test_uses_shared_hypothesis_profile(self):
        # The nightly runner loads its own profile before importing this module.
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        name = "CjkKoreanStraightCloserTests.test_cjk_korean_glued_closer_property"
        self.assertIs(hypothesis_settings.default, configured[name])

    @given(
        lead=st.sampled_from(["", "王明说:", "王明说：", "太郎は言った:", "민수가 말했다. "]),
        body=st.sampled_from(["快走吧", "すぐ行こう", "지금 출발해야 해", "好"]),
        stop=st.sampled_from([".", "!", "?", "。", "！", "？"]),
        cjk_follow=st.sampled_from(["林", "と", "ケ", "라", "㐀", "𠀀", "𰀀", "豈", "ｶ", "\u1105", "ㅋ"]),
        non_cjk_follow=st.sampled_from(["s", "T", "d", "с", "ε", "א", "ق", "क", "เ", "2", "２", "Ａ",
                                        "\u3164", "\u115f", "\u1160", "\uffa0", "\uffa1", "\ua960"]),
        non_stop=st.sampled_from(["", ",", "，", ":", "：", "—", "…", " "]),
    )
    @example(lead="王明说:", body="快走吧", stop="。", cjk_follow="林", non_cjk_follow="s", non_stop="，")
    @example(lead="", body="지금 출발해야 해", stop=".", cjk_follow="라", non_cjk_follow="s", non_stop="")
    def test_cjk_korean_glued_closer_property(self, lead, body, stop, cjk_follow, non_cjk_follow, non_stop):
        from three_pass_generate import quote_regions_decision

        clean = f'{lead}"{body}{stop}"{cjk_follow}点了点头。'
        close_pos = len(lead) + 1 + len(body) + len(stop)
        self.assertTrue(dialogue_spans.is_glued_cjk_closer(clean, close_pos))
        qa = analyze_outer_quote_regions(clean, auto_quote_roles=True, earlier_reading=False)
        self.assertFalse(qa.get("auto_quote_unverified"))
        self.assertEqual("quote_presegmented", quote_regions_decision("auto", clean, qa)[1])
        earlier = analyze_outer_quote_regions(clean, auto_quote_roles=True, earlier_reading=True)
        self.assertEqual((None, "auto_quote_unverified"),
                         quote_regions_decision("auto", clean, earlier, with_reason=True)[1:])

        bad_follow = f'{lead}"{body}{stop}"{non_cjk_follow}点了点头。'
        self.assertFalse(dialogue_spans.is_glued_cjk_closer(bad_follow, close_pos))
        qa_bad = analyze_outer_quote_regions(bad_follow, auto_quote_roles=True, earlier_reading=False)
        self.assertEqual((None, "auto_quote_unverified"),
                         quote_regions_decision("auto", bad_follow, qa_bad, with_reason=True)[1:])

        bad_stop = f'{lead}"{body}{non_stop}"{cjk_follow}点了点头。'
        bad_stop_pos = len(lead) + 1 + len(body) + len(non_stop)
        self.assertFalse(dialogue_spans.is_glued_cjk_closer(bad_stop, bad_stop_pos))
        qa_no_stop = analyze_outer_quote_regions(bad_stop, auto_quote_roles=True, earlier_reading=False)
        self.assertIsNone(quote_regions_decision("auto", bad_stop, qa_no_stop)[1])

    def test_saved_books_keep_the_earlier_reading_and_worker_certifies_later_reading(self):
        """Half-finished books keep their earlier reading and cuts; fresh Step 1 certifies (#3052)."""
        from pass_quality import iter_chunk_quote_analyses
        from tests.test_issue_3250_3098_step1_recovery import (
            _exact_regions, _refusal_fields, _Step1CancelHarness, script,
        )
        from three_pass_generate import quote_regions_decision

        def drop_comma(chunk):
            rows = _exact_regions(chunk)
            rows[0]["text"] = rows[0]["text"].replace("，", "", 1)
            return rows

        def get_digests(harness):
            script.start_script_generation(script.BackgroundTasks(), str(harness.source), None)
            command = harness.scheduled[-1][4]
            return script.run_spec_receipt.load_receipt_file(
                command[command.index("--run-spec-receipt") + 1])["spec"]["chunk_digests"]

        paragraph = ("王明站在旧木门前，看着灯笼在晚风里摇晃，海面上的雾气慢慢漫过石头台阶。"
                     '"你把钥匙放在哪里了？"林芳轻声问道，一边把旧地图折好放进口袋。'
                     '"在地窖门旁边。"王明回答她，然后提起灯笼沿着港口旁边的小路往前走。')
        text = "\n\n".join([paragraph] * 12)
        import contextlib
        import three_pass_generate as tp

        @contextlib.contextmanager
        def before():
            with (patch_family(PASS_QUALITY_FAMILY, "_is_glued_cjk_closer", return_value=False),
                  patch.object(tp, "get_step1_reading_version", return_value=None)):
                yield
        saved = _Step1CancelHarness(text, chunk_size=500)
        self.addCleanup(saved.close)
        with before():
            _, checkpoint, _ = saved.run_and_cancel(drop_comma, cancel_after_chunks=1)
        self.assertEqual(["clean"], checkpoint["resolutions"])
        self.assertEqual([], _refusal_fields(saved, checkpoint))

        small = _Step1CancelHarness(text * 3, chunk_size=6000)
        self.addCleanup(small.close)
        small.config["llm"].update(context_length=3000, max_output_tokens=1500)
        script.atomic_json_write(small.config, small.root / "config.json")
        with before():
            earlier = get_digests(small)
        self.assertEqual(earlier, get_digests(small))

        # Fresh Step 1 worker later-reading path certifies zh/ko/ja glued straight quotes.
        for chunk in (
            '王明说:"快走吧。"林芳应了一声:"好。"',
            '"지금 출발해야 해."라고 민수가 말했다.',
            '"すぐ行こう！"と花子が言った。',
        ):
            with self.subTest(worker_chunk=chunk):
                now, = iter_chunk_quote_analyses([chunk], auto_quote_roles=True, earlier_reading=False)
                prev, = iter_chunk_quote_analyses([chunk], auto_quote_roles=True, earlier_reading=True)
                self.assertEqual("quote_presegmented", quote_regions_decision("auto", chunk, now)[1])
                self.assertEqual((None, "auto_quote_unverified"),
                                 quote_regions_decision("auto", chunk, prev, with_reason=True)[1:])
