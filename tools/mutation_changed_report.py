"""Write the report for tools/mutation_changed.sh from fermut's JSON and Cosmic Ray's session.

Stdlib only: it runs under the mutation tool venv, not app/env.

Counts are over EXECUTED mutants only. fermut lists every mutant it generated
in app/ (about 1.3 million) as skipped unless it is on a changed line and
covered; Cosmic Ray's git filter marks every off-diff mutant SKIPPED. A survival
rate over all generated mutants would be meaningless.

Each tool has a status from the wrapper: ``ran``, ``skipped: <why>``,
``failed: <why>`` or ``incomplete: <why>``. Anything but ``ran`` is a WARNING,
and so is every wrapper note passed with ``--warn``. The exit code is 3 when
the report has a WARNING (the counts are incomplete), else 0.

The wrapper reruns some first-pass kills one at a time (every kill of a
parallel run, every timeout of a serial one) and saves their first-pass output
in ``--cosmic-ray-first-kills``. The report lists every mutant that survived
that recheck, with the test that failed it on the first pass.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sqlite3
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import TextIO

# fermut statuses that mean the mutant ran (or was proven equivalent).
FERMUT_EXECUTED = ("killed", "survived", "timed_out", "errored")


class _JSONStream:
    """Keep just the unfinished value across reads, even for single-line reports."""

    def __init__(self, source: TextIO):
        self.source = source
        self.decoder = json.JSONDecoder()
        self.text = ""
        self.pos = 0

    def _refill(self) -> bool:
        # Grow geometrically for a single long value to avoid rescanning it quadratically.
        rest = self.text[self.pos:]
        block = self.source.read(max(64 * 1024, len(rest)))
        if not block:
            return False
        self.text = rest + block
        self.pos = 0
        return True

    def peek(self) -> str:
        while True:
            while self.pos < len(self.text) and self.text[self.pos] in " \t\r\n":
                self.pos += 1
            if self.pos < len(self.text):
                return self.text[self.pos]
            if not self._refill():
                return ""

    def expect(self, char: str) -> None:
        if self.peek() != char:
            raise json.JSONDecodeError(f"Expected {char!r}", self.text, self.pos)
        self.pos += 1

    def read_value(self):
        self.peek()
        while True:
            try:
                value, end = self.decoder.raw_decode(self.text, self.pos)
            except json.JSONDecodeError as exc:
                # A split string reports its opening quote. Other partial tokens
                # (literals, escapes, exponents) fail within the last few characters.
                # Don't read the rest of a huge report on a definite syntax error.
                if not exc.msg.startswith("Unterminated string") and len(self.text) - exc.pos > len("-Infinity"):
                    raise
                if not self._refill():
                    raise
                continue
            # raw_decode can accept a numeric prefix even with a partial exponent
            # ("e-") still in the buffer. Read past it before committing the value.
            if end + 2 >= len(self.text) and self.text[self.pos] in "-0123456789":
                if self._refill():
                    continue
            self.pos = end
            return value


def _iter_members(reader: _JSONStream):
    """Yield each property name of the next object. The caller reads the value before the next name."""
    reader.expect("{")
    first = True
    while reader.peek() != "}":
        if not first:
            reader.expect(",")
        first = False
        if reader.peek() != '"':
            raise json.JSONDecodeError("Expected a property name", reader.text, reader.pos)
        name = reader.read_value()
        reader.expect(":")
        yield name
    reader.expect("}")


def _expect_end(reader: _JSONStream) -> None:
    if reader.peek():
        raise json.JSONDecodeError("Extra data", reader.text, reader.pos)


def iter_json_array_items(text: str | TextIO, key: str):
    """Stream a top-level array, checking its separators and the rest of the document."""
    reader = _JSONStream(io.StringIO(text) if isinstance(text, str) else text)
    found = False
    for name in _iter_members(reader):
        if name != key:
            reader.read_value()
            continue
        if found:
            raise json.JSONDecodeError(f"Duplicate {key!r}", reader.text, reader.pos)
        found = True
        reader.expect("[")
        if reader.peek() != "]":
            yield reader.read_value()
            while reader.peek() == ",":
                reader.expect(",")
                yield reader.read_value()
        reader.expect("]")
    _expect_end(reader)


def _repo_rel(module: str, repo_relative: bool = False) -> str:
    rel = Path(module).as_posix()
    if repo_relative or rel.startswith(("app/", "tools/")):
        return rel
    return f"app/{rel}"


def read_fermut(path: Path, repo: Path, modules: list[str], *, repo_relative: bool = False) -> dict:
    wanted = {_repo_rel(m, repo_relative) for m in modules}
    # Most of the million skipped outcomes repeat the same small set of paths.
    relative = lru_cache(maxsize=256)(_relative)
    counts: dict[str, int] = defaultdict(int)
    skipped_on_modules: dict[str, int] = defaultdict(int)
    survivors = []
    with path.open(encoding="utf-8") as stream:
        for item in iter_json_array_items(stream, "outcomes"):
            status = item.get("status", "")
            mutant = item.get("mutant") or {}
            rel = relative(mutant.get("file", ""), repo)
            if status == "skipped":
                if rel in wanted:
                    skipped_on_modules[str(item.get("filter") or item.get("reason") or "unknown")] += 1
                continue
            counts[status] += 1
            if status == "survived":
                survivors.append(
                    {
                        "file": rel,
                        "line": int(mutant.get("line") or 0),
                        "operator": mutant.get("operator", ""),
                        "original": mutant.get("original", ""),
                        "replacement": mutant.get("replacement", ""),
                        "range": mutant.get("range") or [0, 0],
                    }
                )
    for s in survivors:
        s["diff"], s["end_line"] = _fermut_diff(repo / str(s["file"]), s)
    survivors.sort(key=lambda s: (s["file"], s["line"], s["operator"]))
    executed = sum(counts[s] for s in FERMUT_EXECUTED)
    return {
        "executed": executed,
        "killed": counts["killed"],
        "survived": counts["survived"],
        "timed_out": counts["timed_out"],
        "errored": counts["errored"],
        "equivalent": counts["equivalent"],
        "other": {k: v for k, v in counts.items() if k not in FERMUT_EXECUTED + ("equivalent",)},
        "skipped_on_named_modules": dict(skipped_on_modules),
        "survivors": survivors,
    }


def _relative(path: str, repo: Path) -> str:
    try:
        return Path(path).resolve().relative_to(repo.resolve()).as_posix()
    except ValueError:
        return path


def _fermut_diff(path: Path, s: dict) -> tuple[str, int]:
    """Return the mutated line(s) as -/+ lines, and the last line the mutant touches.

    fermut's range is a byte span of the file, and its line is where the span
    starts: dropping a dict item starts at the comma ending the line BEFORE the
    item, so the end line is what names the dropped item.
    """
    fallback = (f"  {s['original']!r} -> {s['replacement']!r}", s["line"])
    try:
        data = path.read_bytes()
    except OSError:
        return fallback
    start, end = int(s["range"][0]), int(s["range"][1])
    if not (0 <= start <= end <= len(data)):
        return fallback
    # A first-item drop's span runs on through the newline and indent before
    # the next item; that tail is not part of the dropped item.
    end_line = s["line"] + data[start:end].rstrip(b" \t\r\n").count(b"\n")
    line_start = data.rfind(b"\n", 0, start) + 1
    line_end = data.find(b"\n", end)
    line_end = len(data) if line_end < 0 else line_end
    old = data[line_start:line_end].decode("utf-8", "replace")
    new = (data[line_start:start] + s["replacement"].encode("utf-8") + data[end:line_end]).decode(
        "utf-8", "replace"
    )
    old_lines = "\n".join(f"  - {ln}" for ln in old.splitlines() or [""])
    new_lines = "\n".join(f"  + {ln}" for ln in new.splitlines() or [""])
    return f"{old_lines}\n{new_lines}", end_line


_UNITTEST_RULE = re.compile(r"^(=|-){20,}$")


def first_failure(output: str) -> str:
    """The first failing unittest test in ``output`` and its error line, or ``timeout``.

    unittest prints ``FAIL: test (module.Class)``, a rule, the traceback, and
    ends the block with the exception line; that last unindented line is the
    error. Output with no such block gives its last line.
    """
    text = output or ""
    if text.strip() == "timeout":
        return "timeout"
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if not line.startswith(("FAIL: ", "ERROR: ")):
            continue
        error = ""
        for body in lines[i + 2:]:
            if _UNITTEST_RULE.match(body):
                break
            if body.strip() and not body[0].isspace() and not body.startswith(
                    ("Traceback (most recent call last)", "During handling", "The above exception")):
                error = body.strip()
        return f"{line.strip()}: {error}"[:300] if error else line.strip()[:300]
    tail = [ln.strip() for ln in lines if ln.strip()]
    return f"no unittest failure in the output; last line: {tail[-1][:200]}" if tail else "no output"


def _iter_cosmic_ray_rows(path: Path):
    """Yield one mutant at a time. A session keeps the full test output of every kill (#4557)."""
    # Not read-only: a run stopped at the cap can leave a hot journal, which
    # only a writable connection rolls back ("attempt to write a readonly
    # database" otherwise). The session is the wrapper's own copy.
    db = sqlite3.connect(path)
    try:
        yield from db.execute(
            "select m.module_path, m.operator_name, m.occurrence, m.start_pos_row, "
            "r.worker_outcome, r.test_outcome, r.output, r.diff, m.job_id "
            "from mutation_specs m left join work_results r using(job_id)"
        )
    finally:
        db.close()


def read_cosmic_ray(path: Path, first_kills: Path | None = None, *, repo_relative: bool = False) -> dict:
    counts: dict[str, int] = defaultdict(int)
    survivors = []
    final: dict[str, tuple[str, int, str, str | None]] = {}
    for module_path, op, occ, line, worker, test, output, diff, job in _iter_cosmic_ray_rows(path):
        # The session stores the enum NAMES (NORMAL, SKIPPED, KILLED, ...).
        worker = worker.lower() if worker else None
        test = test.lower() if test else None
        file = _repo_rel(module_path, repo_relative)
        final[job] = (file, int(line), f"{op} #{occ}", "pending" if worker is None else test or worker)
        if worker is None:
            counts["pending"] += 1
            continue
        if worker == "skipped":
            counts["skipped"] += 1
            continue
        counts["executed"] += 1
        if worker != "normal":
            counts[f"worker_{worker}"] += 1
        if test == "killed":
            counts["killed"] += 1
            if (output or "").strip() == "timeout":
                counts["killed_by_timeout"] += 1
        elif test == "survived":
            counts["survived"] += 1
            survivors.append(
                {
                    "file": file,
                    "line": int(line),
                    "operator": f"{op} #{occ}",
                    "diff": "\n".join(
                        f"  {ln}" for ln in (diff or "").splitlines() if ln.startswith(("-", "+", "@@"))
                    ),
                    "job": job,
                }
            )
        elif test == "incompetent":
            counts["incompetent"] += 1
    survivors.sort(key=lambda s: (s["file"], s["line"], s["operator"]))
    counts["planned"] = counts["executed"] + counts["pending"]
    result: dict = {**counts, "survivors": survivors}
    if first_kills is not None and first_kills.is_file():
        result["recheck"] = _read_recheck(first_kills, final)
    return result


def _read_recheck(path: Path, final: dict) -> dict:
    """Compare the first-pass kills the wrapper saved with their recheck results."""
    scope, rechecked = "?", 0
    flipped, other = [], defaultdict(int)
    with path.open(encoding="utf-8") as stream:
        reader = _JSONStream(stream)
        for name in _iter_members(reader):
            if name != "kills":
                value = reader.read_value()
                scope = value if name == "scope" else scope
                continue
            # One saved output at a time: together they can be as large as the session.
            for job in _iter_members(reader):
                output = reader.read_value()
                rechecked += 1
                file, line, operator, outcome = final.get(job, ("?", 0, "?", "missing"))
                if outcome == "survived":
                    flipped.append({"file": file, "line": line, "operator": operator, "job": job,
                                    "first_run": first_failure(output)})
                else:
                    other[outcome] += 1
        _expect_end(reader)
    flipped.sort(key=lambda s: (s["file"], s["line"], s["operator"], s["job"]))
    return {"scope": scope, "rechecked": rechecked,
            "confirmed": other.pop("killed", 0), "not_rerun": other.pop("pending", 0),
            "other": dict(other), "flipped": flipped}


def _first_code_line(s: dict) -> int:
    """The line of the mutant's first token, skipping a leading separator and line breaks.

    Cosmic Ray reports the line where the mutated node starts, so the merged
    list keys fermut's dict-item-drop (``,\n  "key": value``) on the item's line.
    """
    original = str(s.get("original", ""))
    lead = len(original) - len(original.lstrip(", \t\r\n"))
    return s["line"] + original[:lead].count("\n")


def _span(s: dict) -> str:
    end = s.get("end_line", s["line"])
    return f"{s['line']}-{end}" if end != s["line"] else str(s["line"])


def _rate(survived: int, executed: int) -> str:
    return f"{100.0 * survived / executed:.1f}%" if executed else "n/a"


def warnings(fermut: dict | None, cr: dict | None, statuses: dict[str, str], notes: list[str]) -> list[str]:
    """Results that make the counts incomplete. Printed first, so a scorer cannot miss them."""
    found = list(notes)
    for tool, status in statuses.items():
        if status != "ran":
            found.append(f"{tool} {status}")
    if fermut is not None:
        if fermut["errored"] or fermut["other"]:
            found.append(f"fermut errored on {fermut['errored']} mutants (other statuses {fermut['other'] or 'none'}); "
                         "see fermut.log")
        if fermut["executed"] == 0:
            found.append("fermut executed no mutants: are the changed lines covered by the named tests?")
    if cr is not None:
        abnormal = sum(v for k, v in cr.items() if k.startswith("worker_"))
        if abnormal or cr.get("pending", 0) or cr.get("incompetent", 0):
            found.append(f"Cosmic Ray: {abnormal} abnormal workers, {cr.get('pending', 0)} pending "
                         f"(executed {cr.get('executed', 0)} of {cr.get('planned', 0)} planned), "
                         f"{cr.get('incompetent', 0)} incompetent; see cosmic_ray_exec.log")
        if cr.get("executed", 0) == 0:
            found.append("Cosmic Ray executed no mutants")
        recheck = cr.get("recheck") or {}
        if recheck.get("not_rerun"):
            found.append(f"Cosmic Ray: {recheck['not_rerun']} first-pass kills were not rerun by the recheck; "
                         "they are counted as pending, not as killed")
        if recheck.get("other"):
            found.append(f"Cosmic Ray: kill recheck gave unexpected outcomes {recheck['other']}")
    return found


def _fermut_section(fermut: dict | None, status: str) -> list[str]:
    out = ["", "== fermut (pytest runner, per-test coverage, --diff-only) =="]
    if fermut is None:
        return out + [f"not counted: {status}"]
    out += [
        f"executed {fermut['executed']}  killed {fermut['killed']}  survived {fermut['survived']}  "
        f"timed_out {fermut['timed_out']}  errored {fermut['errored']}  "
        f"survival {_rate(fermut['survived'], fermut['executed'])} of executed",
        f"equivalent (excluded by fermut) {fermut['equivalent']}; "
        f"not run on the named modules, by filter: {fermut['skipped_on_named_modules'] or 'none'}",
    ]
    if fermut["other"]:
        out.append(f"other statuses: {fermut['other']}")
    out.append("")
    for s in fermut["survivors"]:
        out.append(f"SURVIVED {s['file']}:{_span(s)} [{s['operator']}] {s['original']!r} -> {s['replacement']!r}")
        out.append(s["diff"])
    if not fermut["survivors"]:
        out.append("no survivors")
    return out


RECHECK_SCOPES = {
    "parallel": "every kill of the parallel pass",
    "timeouts": "every timeout kill of the serial pass",
}


def _cosmic_ray_section(cr: dict | None, status: str) -> list[str]:
    out = ["", "== Cosmic Ray (unittest runner, cr-filter-git) =="]
    if cr is None:
        return out + [f"not counted: {status}"]
    out += [
        f"executed {cr.get('executed', 0)} of {cr.get('planned', 0)} planned  killed {cr.get('killed', 0)} "
        f"(of which by timeout {cr.get('killed_by_timeout', 0)})  survived {cr.get('survived', 0)}  "
        f"incompetent {cr.get('incompetent', 0)}  "
        f"survival {_rate(cr.get('survived', 0), cr.get('executed', 0))} of executed",
        f"skipped by the git filter {cr.get('skipped', 0)}; pending {cr.get('pending', 0)}; "
        f"abnormal workers {sum(v for k, v in cr.items() if k.startswith('worker_'))}",
    ]
    recheck = cr.get("recheck")
    if recheck:
        out.append(f"kill recheck ({RECHECK_SCOPES.get(recheck['scope'], recheck['scope'])}), one mutant at a time "
                   f"after the first pass: rechecked {recheck['rechecked']}, confirmed {recheck['confirmed']}, "
                   f"flipped to survived {len(recheck['flipped'])} (counted as survivors), "
                   f"not rerun {recheck['not_rerun']}")
        for s in recheck["flipped"]:
            out.append(f"FLIPPED {s['file']}:{s['line']} [{s['operator']}] first run: {s['first_run']}")
    out.append("")
    for s in cr["survivors"]:
        out.append(f"SURVIVED {s['file']}:{s['line']} [{s['operator']}]")
        out.append(s["diff"])
    if not cr["survivors"]:
        out.append("no survivors")
    return out


def build_report(args, fermut: dict | None, cr: dict | None, found: list[str]) -> str:
    out = [
        "Changed-lines mutation report (tools/mutation_changed.sh)",
        f"base ref:   {args.base_ref}",
        f"merge base: {args.merge_base}",
        f"head:       {args.head} (working tree)",
        f"modules:    {' '.join(_repo_rel(m, args.repo_relative) for m in args.modules)}",
        f"tests:      {args.tests}",
        f"tools:      fermut {args.fermut_version}, cosmic-ray {args.cosmic_ray_version}",
        f"times:      {args.times}",
    ]
    out += [f"WARNING: {w}" for w in found]
    out += _fermut_section(fermut, args.fermut_status)
    out += _cosmic_ray_section(cr, args.cosmic_ray_status)
    out += ["", "== Survivors merged by line ==", "line | fermut | cosmic-ray"]
    by_line: dict[tuple[str, int], dict[str, list[str]]] = defaultdict(lambda: {"f": [], "c": []})
    for s in (fermut or {}).get("survivors", []):
        by_line[(s["file"], _first_code_line(s))]["f"].append(f"{s['operator']} {s['original']!r}->{s['replacement']!r}")
    for s in (cr or {}).get("survivors", []):
        by_line[(s["file"], s["line"])]["c"].append(s["operator"])
    both = 0
    for (file, line), tools in sorted(by_line.items()):
        if tools["f"] and tools["c"]:
            both += 1
        out.append(f"{file}:{line} | {'; '.join(tools['f']) or '-'} | {'; '.join(tools['c']) or '-'}")
    if not by_line:
        out.append("none")
    only_f = sum(1 for t in by_line.values() if t["f"] and not t["c"])
    only_c = sum(1 for t in by_line.values() if t["c"] and not t["f"])
    out.append(f"lines with survivors: {len(by_line)} (both tools {both}, fermut only {only_f}, cosmic-ray only {only_c})")
    return "\n".join(out) + "\n"


def _counted(status: str) -> bool:
    """A tool's results are read when it ran, or ran in part (a cap or a crash after some results)."""
    return status == "ran" or status.startswith(("incomplete", "failed"))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--fermut-json", type=Path, required=True)
    p.add_argument("--cosmic-ray-db", type=Path, required=True)
    p.add_argument("--fermut-status", default="ran")
    p.add_argument("--cosmic-ray-status", default="ran")
    p.add_argument("--cosmic-ray-first-kills", type=Path,
                   help="the first-pass kills the wrapper reran: {scope, kills: {job_id: output}}")
    p.add_argument("--warn", action="append", default=[], help="a wrapper note printed as a WARNING")
    p.add_argument("--base-ref", required=True)
    p.add_argument("--merge-base", required=True)
    p.add_argument("--head", required=True)
    p.add_argument("--tests", required=True)
    p.add_argument("--fermut-version", required=True)
    p.add_argument("--cosmic-ray-version", required=True)
    p.add_argument("--times", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--json-out", type=Path, required=True)
    p.add_argument("--repo-relative", action="store_true",
                   help="resolve module arguments and Cosmic Ray paths from the repo root, including bare .py files")
    p.add_argument("modules", nargs="+", help="module paths under app/ or tools/ (bare paths are relative to app/)")
    args = p.parse_args(argv)
    fermut = cr = fermut_error = None
    if _counted(args.fermut_status) and args.fermut_json.is_file():
        try:
            fermut = read_fermut(args.fermut_json, args.repo, args.modules, repo_relative=args.repo_relative)
        except (OSError, ValueError) as exc:  # a final write cut short, or damaged bytes
            fermut_error = exc
    if _counted(args.cosmic_ray_status) and args.cosmic_ray_db.is_file():
        try:
            cr = read_cosmic_ray(args.cosmic_ray_db, args.cosmic_ray_first_kills, repo_relative=args.repo_relative)
        except sqlite3.Error as exc:  # a session cut short before init finished
            args.warn.append(f"Cosmic Ray session unreadable ({exc})")
    if fermut_error is not None:
        if cr is None:  # neither tool left results, so there is no partial report to keep
            raise fermut_error
        args.warn.append(f"fermut report unreadable ({fermut_error})")
    statuses = {"fermut": args.fermut_status, "Cosmic Ray": args.cosmic_ray_status}
    found = warnings(fermut, cr, statuses, args.warn)
    args.out.write_text(build_report(args, fermut, cr, found), encoding="utf-8")
    for w in found:
        print(f"mutation_changed: WARNING: {w}", file=sys.stderr)
    for s in ((cr or {}).get("recheck") or {}).get("flipped", []):
        print(f"mutation_changed: flipped on the kill recheck: {s['file']}:{s['line']} [{s['operator']}] "
              f"first run: {s['first_run']}", file=sys.stderr)
    args.json_out.write_text(
        json.dumps({"fermut": fermut, "cosmic_ray": cr, "statuses": statuses, "warnings": found},
                   indent=1, sort_keys=True),
        encoding="utf-8",
    )
    return 3 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
