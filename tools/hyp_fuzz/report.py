"""Write report.md for one tools/hyp_fuzz/run.sh replay.

Usage: python report.py <run-dir> <replay-dir>

Reads ``<run-dir>/meta.json`` (written by run.sh), the replay's outcomes,
the recorded failing examples and the app/env verdicts, and writes
``<replay-dir>/report.md``. Every test the replay marked failed or errored is
listed, including ones with no recorded example (collection or setup errors).
"""
import json
import sys
from pathlib import Path


def _outcomes(path):
    """-> (counts, [(nodeid, kind, message)]) from the conftest's outcomes.jsonl."""
    counts = {"passed": 0, "failed": 0, "skipped": 0}
    failures = []
    if not path.exists():
        return counts, failures
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        counts[row["outcome"]] = counts.get(row["outcome"], 0) + 1
        if row["outcome"] == "failed":
            kind = "failed" if row["when"] == "call" else f"error during {row['when']}"
            failures.append((row["nodeid"], kind, row["message"]))
    return counts, failures


def _load_records(record_dir):
    records = {}
    for path in sorted(Path(record_dir).glob("*.json")):
        entry = json.loads(path.read_text(encoding="utf-8"))
        entry["file"] = path.name
        records.setdefault(entry["nodeid"], []).append(entry)
    return records


def _load_appenv(appenv_dir):
    verdicts = {}
    for path in sorted(Path(appenv_dir).glob("*.json")):
        verdicts[path.name] = json.loads(path.read_text(encoding="utf-8"))
    return verdicts


def _fence(text):
    return "```\n" + text.rstrip().replace("```", "'''") + "\n```"


def build(run_dir, replay_dir):
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    replay_meta = json.loads((replay_dir / "replay.json").read_text(encoding="utf-8"))
    counts, failures = _outcomes(replay_dir / "examples" / "outcomes.jsonl")
    records = _load_records(replay_dir / "examples")
    appenv = _load_appenv(replay_dir / "appenv")
    lines = [
        "# Hypothesis fuzz report",
        "",
        f"- Commit: `{meta['commit']}` ({meta['ref']})",
        f"- Fuzz: Hypothesis {meta.get('hypothesis', '?')} on Python {meta.get('python', '?')}, "
        f"{meta.get('procs', '?')} processes, budget {meta.get('budget_s', '?')} s, "
        f"{meta.get('fuzz_start', '?')} to {meta.get('fuzz_end', '?')} ({meta.get('fuzz_stop', '?')})",
        f"- HypoFuzz collected: {meta.get('fuzz_collected', 'not reported')}",
        f"- Replay: {replay_meta['start']} to {replay_meta['end']}, pytest exit {replay_meta['rc']}; "
        f"{counts['passed']} passed, {counts['failed']} failed or errored, "
        f"{counts['skipped']} skipped (no saved failure to replay)",
        f"- app/env check: {replay_meta.get('appenv_python', 'not run')}",
        "",
    ]
    if not failures:
        lines.append("No failures replayed from the example database.")
    for number, (nodeid, kind, message) in enumerate(failures, 1):
        lines += [f"## {number}. `{nodeid}`", "", f"Replay result: {kind}.", ""]
        entries = records.get(nodeid, [])
        if not entries:
            lines += ["No example was recorded (the test failed outside a Hypothesis example, "
                      "for example at import or setup). Replay message:", "",
                      _fence(message[:2000]), ""]
            continue
        for entry in entries:
            lines += ["Shrunk example:", "", _fence(entry["example_repr"]), "",
                      f"Error under the fuzz venv: {entry['error_type']}", "",
                      _fence(entry["error"][:2000]), ""]
            verdict = appenv.get(entry["file"])
            if verdict is None:
                lines += ["Under app/env: not checked (no result).", ""]
            else:
                lines += [f"Under app/env (Python {verdict.get('python')}, Hypothesis "
                          f"{verdict.get('hypothesis')}): **{verdict['verdict']}**", ""]
                if verdict.get("detail"):
                    lines += [_fence(verdict["detail"][:2000]), ""]
    report = replay_dir / "report.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report, len(failures)


def main(argv):
    if len(argv) != 3:
        sys.stderr.write(__doc__)
        return 2
    report, count = build(Path(argv[1]), Path(argv[2]))
    print(f"{count} failing test(s); report: {report}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
