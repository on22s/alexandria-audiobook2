# HypoFuzz runs over the property tests

`run.sh` runs Hypothesis's coverage-guided fuzzer (`hypothesis fuzz`) over every
`app/tests/test_*.py` module that imports `hypothesis`, then replays what it found
so each failure prints shrunk and reproducible.

This is an occasional, local run. It is not part of CI and changes nothing in the
repository's test settings: the unit suite keeps `tests/hypothesis_profile.py`
(derandomized, no example database). It stays local because its report checks
each failure under this machine's `app/env`, and a 30-minute fuzz is not a
check to run on every push. (A hosted runner could install Python 3.11 with
`setup-python`, so Python is not the reason.)

## Run it

```bash
tools/hyp_fuzz/run.sh fuzz                       # 30 minutes, 2 fuzz processes, HEAD
tools/hyp_fuzz/run.sh fuzz --budget 10m --ref origin/main
tools/hyp_fuzz/run.sh fuzz -- tests/test_property_dialogue_spans.py   # one module
tools/hyp_fuzz/run.sh replay /var/tmp/aa2-hypfuzz-results/<run>       # no new fuzzing
tools/hyp_fuzz/run.sh selftest                   # planted bug, about 4 minutes
```

What a run does:

1. Builds (once) a Python 3.11 venv under `/var/tmp/aa2-hypfuzz-venv/` from
   `app/requirements-hypfuzz.txt`. HypoFuzz needs Hypothesis 6.171 or later, and
   those releases need Python 3.11, so it cannot use `app/env` (Python 3.10,
   Hypothesis 6.168.5). Never install it into `app/env`.
2. Copies the tracked files of the chosen commit (`git archive`, without
   `ab_test_runtime/`) into a scratch tree and adds `conftest_fuzz.py` there as
   `app/conftest.py`. That file registers the `fuzz` profile (example database,
   not derandomized) and the `replay` profile. Uncommitted changes are not fuzzed.
3. Runs `hypothesis fuzz` at nice 19 for the budget, then stops it.
4. Replays the saved database with pytest under the `replay` profile (explicit,
   reuse and shrink phases only), records each failing example, and calls the
   same example under `app/env` (`appenv_check.py`).
5. Writes `report.md`: each failing test, its shrunk example, the error, and
   whether the example also fails under `app/env`.

Exit status: 0 when the run is complete (with or without failures; read
`report.md`), 2 for a usage or setup error (this includes too little available
memory at the start and a failed pack of the database), 3 when the run fuzzed or replayed
nothing: a mistyped module, no Hypothesis test collected, no test that ran a
single example, or a replay whose pytest did not run (exit other than 0 or 1).
Then `report.md` opens with **Run incomplete** and the reason.

The scratch tree is removed on exit and on SIGINT, SIGTERM and SIGHUP. A run
stopped by a signal still packs its example database into `db.tar.gz` and
records the interruption in `meta.json`. A second signal, or one that arrives
while the cleanup is already running, does not cut the cleanup short. The
archive is written under a temporary name and renamed into place, so neither a
signal nor a tar error leaves a partial `db.tar.gz`. A signal that arrives after
it is in place leaves it and the run's own stop reason untouched. If tar fails
(a full disk, an unreadable file), the run exits 2, keeps `db/` unpacked,
removes the partial archive and records `pack: failed` in `meta.json` when
space permits (`meta.json` is updated through a temp file and rename, so a
failed write never truncates it).
`--out` must not already hold a database (`db.tar.gz` or `db/`). Results
stay in `/var/tmp/aa2-hypfuzz-results/<UTC time>-<commit>/`: `meta.json`,
`fuzz.log`, `db.tar.gz` (the example database, packed: unpacked, a 30-minute
run's database is about 200,000 files and 800 MB on btrfs) and one
`replay-<UTC time>/` folder per replay (`report.md`, `replay.log`, `examples/`, `appenv/`).

Limits: `--procs N` starts N + 2 Python processes (the HypoFuzz parent, its
multiprocessing Manager and N workers), so the maximum, `--procs 2`
(`AA2_HYPFUZZ_MAX_PROCS`), keeps a run at 4. The run checks available memory
every second (the self-test fails any interval over 2 s) and stops the fuzz
group within about a second when it drops
below 14 GB (`AA2_HYPFUZZ_MIN_AVAIL_GB`). `AA2_HYPFUZZ_MEMINFO` (default
`/proc/meminfo`) is a test-only override read by both `run.sh` and
`selftest.sh`; when set to another path, `run.sh` records it as `meminfo` in
`meta.json`. GPU variables are emptied for everything it starts.

The self-test exits 0 when every check passes, 1 when one fails, 2 when
refused because SIGINT was ignored, and 4 when
nothing failed but a case was INVALID: this machine refused or stopped its run
(for example, less than 14 GB available). An INVALID case tested nothing; it
prints run.sh's reason, and the self-test needs a rerun. Exit 4 again while
`free -g` shows 14 GB or more available is a failure; report it. A failing case
prints run.sh's output.

To stop a run, send SIGTERM (or press Ctrl-C in a terminal). A run started with
`&` from a non-interactive script inherits SIGINT as ignored, so SIGINT does
nothing there (an ignored signal stays ignored across `exec`); use SIGTERM.

## Read the report

"Fails under app/env" means the same arguments fail the test body under CI's
Python and Hypothesis. It does not say whether CI's own derandomized examples
reach that input.

Each failure is either a product bug or a test that is too strict. Decide which
before filing:

- **Product bug:** the code does something wrong that reaches users. Example:
  #3413. Voice entries whose names differ only by case or accent (`Jose` and
  `JOSE`) are one person (owner, 2026-12-17). With the same voice that is fine.
  With different voices the app must refuse with an error that names both
  entries; instead it silently picks one. The same failure also showed a test
  defect: the test's rule that such a shared fold stays unresolved is too strict.
- **Test defect:** the code is right and the test's oracle leaves something out.
  Example: #3414, where the test said a speaker got no voice, but
  `tts.get_resolved_speaker` resolves it at render time.

Check the example against the real production path, not only the test's helper,
and file either kind as an issue with the shrunk example.
