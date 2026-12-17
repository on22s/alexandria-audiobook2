"""Write the report for tools/mutation_changed.sh from fermut's JSON and Cosmic Ray's session.

Stdlib only: it runs under the mutation tool venv, not app/env.

Counts are over EXECUTED mutants only. fermut lists every mutant it generated
in app/ (about 1.3 million) as skipped unless it is on a changed line and
covered; Cosmic Ray's git filter marks every off-diff mutant SKIPPED. A survival
rate over all generated mutants would be meaningless.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

# fermut statuses that mean the mutant ran (or was proven equivalent).
FERMUT_EXECUTED = ("killed", "survived", "timed_out", "errored")


def iter_json_array_items(text: str, key: str):
    """Yield the objects of the top-level array ``key`` without building the whole list.

    fermut's report keeps every skipped mutant, so it reaches hundreds of
    megabytes; decoding one object at a time keeps memory near the file size.
    """
    decoder = json.JSONDecoder()
    marker = f'"{key}"'
    pos = text.find(marker)
    if pos < 0:
        return
    pos = text.index("[", pos) + 1
    end = len(text)
    while pos < end:
        while pos < end and text[pos] in " \t\r\n,":
            pos += 1
        if pos >= end or text[pos] == "]":
            return
        obj, pos = decoder.raw_decode(text, pos)
        yield obj


def read_fermut(path: Path, repo: Path, modules: list[str]) -> dict:
    text = path.read_text(encoding="utf-8")
    wanted = {f"app/{m}" for m in modules}
    counts: dict[str, int] = defaultdict(int)
    skipped_on_modules: dict[str, int] = defaultdict(int)
    survivors = []
    for item in iter_json_array_items(text, "outcomes"):
        status = item.get("status", "")
        mutant = item.get("mutant") or {}
        rel = _relative(mutant.get("file", ""), repo)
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
    end_line = s["line"] + data.count(b"\n", start, end)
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


def read_cosmic_ray(path: Path) -> dict:
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        rows = db.execute(
            "select m.module_path, m.operator_name, m.occurrence, m.start_pos_row, "
            "r.worker_outcome, r.test_outcome, r.output, r.diff, m.job_id "
            "from mutation_specs m left join work_results r using(job_id)"
        ).fetchall()
    finally:
        db.close()
    counts: dict[str, int] = defaultdict(int)
    survivors = []
    for module_path, op, occ, line, worker, test, output, diff, job in rows:
        # The session stores the enum NAMES (NORMAL, SKIPPED, KILLED, ...).
        worker = worker.lower() if worker else None
        test = test.lower() if test else None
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
                    "file": "app/" + Path(module_path).as_posix().removeprefix("./"),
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
    return {**counts, "survivors": survivors}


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


def warnings(fermut: dict, cr: dict) -> list[str]:
    """Results that make the counts incomplete. Printed first, so a scorer cannot miss them."""
    found = []
    if fermut["errored"] or fermut["other"]:
        found.append(f"fermut errored on {fermut['errored']} mutants (other statuses {fermut['other'] or 'none'}); "
                     "see fermut.log")
    if fermut["executed"] == 0:
        found.append("fermut executed no mutants: are the changed lines covered by the named tests?")
    abnormal = sum(v for k, v in cr.items() if k.startswith("worker_"))
    if abnormal or cr.get("pending", 0) or cr.get("incompetent", 0):
        found.append(f"Cosmic Ray: {abnormal} abnormal workers, {cr.get('pending', 0)} pending, "
                     f"{cr.get('incompetent', 0)} incompetent; see cosmic_ray_exec.log")
    if cr.get("executed", 0) == 0:
        found.append("Cosmic Ray executed no mutants")
    return found


def build_report(args, fermut: dict, cr: dict) -> str:
    out = [
        "Changed-lines mutation report (tools/mutation_changed.sh)",
        f"base ref:   {args.base_ref}",
        f"merge base: {args.merge_base}",
        f"head:       {args.head} (working tree)",
        f"modules:    {' '.join('app/' + m for m in args.modules)}",
        f"tests:      {args.tests}",
        f"tools:      fermut {args.fermut_version}, cosmic-ray {args.cosmic_ray_version}",
        f"times:      {args.times}",
    ]
    out += [f"WARNING: {w}" for w in warnings(fermut, cr)]
    out += [
        "",
        "== fermut (pytest runner, per-test coverage, --diff-only) ==",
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
    out += [
        "",
        "== Cosmic Ray (unittest runner, cr-filter-git) ==",
        f"executed {cr.get('executed', 0)}  killed {cr.get('killed', 0)} "
        f"(of which by timeout {cr.get('killed_by_timeout', 0)})  survived {cr.get('survived', 0)}  "
        f"incompetent {cr.get('incompetent', 0)}  "
        f"survival {_rate(cr.get('survived', 0), cr.get('executed', 0))} of executed",
        f"skipped by the git filter {cr.get('skipped', 0)}; pending {cr.get('pending', 0)}; "
        f"abnormal workers {sum(v for k, v in cr.items() if k.startswith('worker_'))}",
        "",
    ]
    for s in cr["survivors"]:
        out.append(f"SURVIVED {s['file']}:{s['line']} [{s['operator']}]")
        out.append(s["diff"])
    if not cr["survivors"]:
        out.append("no survivors")
    out += ["", "== Survivors merged by line ==", "line | fermut | cosmic-ray"]
    by_line: dict[tuple[str, int], dict[str, list[str]]] = defaultdict(lambda: {"f": [], "c": []})
    for s in fermut["survivors"]:
        by_line[(s["file"], _first_code_line(s))]["f"].append(f"{s['operator']} {s['original']!r}->{s['replacement']!r}")
    for s in cr["survivors"]:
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


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--fermut-json", type=Path, required=True)
    p.add_argument("--cosmic-ray-db", type=Path, required=True)
    p.add_argument("--base-ref", required=True)
    p.add_argument("--merge-base", required=True)
    p.add_argument("--head", required=True)
    p.add_argument("--tests", required=True)
    p.add_argument("--fermut-version", required=True)
    p.add_argument("--cosmic-ray-version", required=True)
    p.add_argument("--times", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--json-out", type=Path, required=True)
    p.add_argument("modules", nargs="+", help="module paths relative to app/")
    args = p.parse_args(argv)
    fermut = read_fermut(args.fermut_json, args.repo, args.modules)
    cr = read_cosmic_ray(args.cosmic_ray_db)
    args.out.write_text(build_report(args, fermut, cr), encoding="utf-8")
    for w in warnings(fermut, cr):
        print(f"mutation_changed: WARNING: {w}", file=sys.stderr)
    args.json_out.write_text(
        json.dumps({"fermut": fermut, "cosmic_ray": cr}, indent=1, sort_keys=True), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
