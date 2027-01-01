"""Check tracked and untracked, non-ignored .py and .pyi files with Ruff.
Tracked files are checked even if they match an ignore pattern.

The baseline holds one signature per reviewed occurrence. A second copy fails
even in the same file. Fix new findings. To retire an allowance, remove its
signature from ruff_baseline.tsv. Moving code between lines needs no update.
"""
import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

APP = Path(__file__).resolve().parent
ROOT = APP.parent
BASELINE = APP / "ruff_baseline.tsv"
EXCEPTION_RULES = {"BLE001", "S110", "S112"}


def get_targets(root):
    # Include tracked files even under ignored paths, and new local sources
    # before staging. Git excludes local environments and generated files.
    output = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard",
         "--", "*.py", "*.pyi"], cwd=root)
    paths = sorted(set(output.decode("utf-8").split("\0")) - {""})
    if not paths:
        raise ValueError("no Python files found")
    for path in paths:
        if "\n" in path or "\r" in path or not (root / path).is_file():
            raise ValueError(f"cannot scan {path!r}")
    return paths


def run_ruff(root, paths):
    pin, = (line for line in (APP / "requirements-lint.txt").read_text(
        encoding="utf-8").splitlines() if line.startswith("ruff=="))
    # A response file keeps Windows command lines short. Prefix names so
    # even a script called --help.py or @args.py is a literal file.
    with tempfile.TemporaryDirectory() as directory:
        targets = Path(directory) / "targets.txt"
        targets.write_text("".join(f"./{p}\n" for p in paths), encoding="utf-8")
        result = subprocess.run(
            ["ruff", "check", "--config", str(ROOT / "ruff.toml"),
             "--config", f'required-version="{pin.removeprefix("ruff")}"',
             "--ignore-noqa", "--no-cache", "--output-format", "json",
             "@" + str(targets)], cwd=root, capture_output=True, encoding="utf-8")
    # Ruff can warn about an unreadable file and still exit zero.
    if result.stderr or result.returncode not in (0, 1):
        raise RuntimeError(result.stderr or f"Ruff exited {result.returncode}")
    findings = json.loads(result.stdout)
    if not isinstance(findings, list) or bool(findings) != bool(result.returncode):
        raise ValueError("inconsistent Ruff report and exit status")
    return findings


def load_baseline(path):
    counts = Counter()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.startswith("#"):
            continue
        try:
            name, code, signatures, reason = line.split("\t")
        except ValueError:
            raise ValueError(f"{path}:{number}: expected 4 tab-separated columns") from None
        if not reason.strip() or not signatures.split():
            raise ValueError(f"missing signature or reason for {name} {code}")
        counts.update((name, code, sig) for sig in signatures.split())
    return counts


def get_signatures(root, findings):
    """Bind exceptions to their handler bodies, other rules to the source line."""
    lines = {}
    handlers = {}
    for finding in findings:
        path = Path(finding["filename"]).relative_to(root).as_posix()
        code = finding["code"]
        row = finding["location"]["row"]
        if path not in lines:
            lines[path] = (root / path).read_text(encoding="utf-8-sig").split("\n")
        source = lines[path]
        end = row
        if code in EXCEPTION_RULES:
            if path not in handlers:
                tree = ast.parse("\n".join(source), filename=path)
                handlers[path] = {}
                for node in ast.walk(tree):
                    if isinstance(node, ast.ExceptHandler):
                        # BLE001 points at the name, which can be inside a tuple.
                        last = (node.type.end_lineno
                                if node.type and node.type.end_lineno is not None
                                else node.lineno)
                        for line in range(node.lineno, last + 1):
                            handlers[path][line] = (node.lineno, node.end_lineno)
            row, end = handlers[path][row]
        # F811 names the line of the first definition. Drop it, or an edit above
        # both definitions would change the signature.
        message = re.sub(r"\bfrom line \d+", "from line N", finding["message"])
        content = "\n".join([message, *source[row - 1:end]])
        signature = hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]
        yield path, code, signature, finding


def prune_baseline(path, stale):
    """Drop only surplus occurrences. Keep comments and reasons on retained rows."""
    remaining = stale.copy()
    output = []
    for line in path.read_bytes().decode("utf-8").splitlines(keepends=True):
        if line.startswith("#"):
            output.append(line)
            continue
        name, code, signatures, reason = line.split("\t")
        original = signatures.split()
        keep = []
        for sig in original:
            key = name, code, sig
            if remaining[key]:
                remaining[key] -= 1
            else:
                keep.append(sig)
        if keep == original:
            output.append(line)
        elif keep:
            output.append("\t".join((name, code, " ".join(keep), reason)))
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        tmp = Path(directory) / path.name
        tmp.write_bytes("".join(output).encode("utf-8"))
        tmp.replace(path)


def main(root=ROOT, baseline=BASELINE, *, prune=False):
    try:
        paths = get_targets(root)
        findings = run_ruff(root, paths)
        counts = load_baseline(baseline)
        new = 0
        for path, code, sig, finding in get_signatures(root, findings):
            message = finding["message"]
            if counts[path, code, sig]:
                counts[path, code, sig] -= 1
            else:
                loc = finding["location"]
                print(f"{path}:{loc['row']}:{loc['column']}: {code} {message} [{sig}]")
                new += 1
        stale = +counts
        if stale:
            for (path, code, sig), count in sorted(stale.items()):
                print(f"Stale: {path} {code} {sig} (x{count})")
            if prune and any(f["code"] == "invalid-syntax" for f in findings):
                print("Fix syntax errors before pruning the baseline.")
            elif prune:
                prune_baseline(baseline, stale)
                print(f"Removed {sum(stale.values())} stale occurrences from {baseline}.")
            else:
                print(f"Remove these occurrences from {baseline} or run the gate with --prune.")
                if new:
                    print("If you edited this code, move its reason to the new signature above.")
        print(f"Ruff checked {len(paths)} files, {len(findings)} findings, {new} new")
        return 1 if new else 0
    except (OSError, ValueError, RuntimeError, SyntaxError, subprocess.CalledProcessError) as error:
        print(f"Ruff gate failed: {error}", file=sys.stderr)
        # Only a missing or mismatched Ruff needs the install steps.
        if isinstance(error, FileNotFoundError) or "Required version" in str(error):
            try:
                instructions = (APP / "requirements-lint.txt").read_text(encoding="utf-8")
            except OSError:
                print("Check app/requirements-lint.txt.", file=sys.stderr)
            else:
                for line in instructions.splitlines():
                    if line.startswith("# "):
                        print(line[2:], file=sys.stderr)
        return 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prune", action="store_true",
                        help="Remove stale occurrences without adding allowances.")
    sys.exit(main(prune=parser.parse_args().prune))
