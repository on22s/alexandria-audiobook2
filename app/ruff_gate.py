"""Check the repository with Ruff. Install requirements-lint.txt on PATH.

The baseline holds one signature per reviewed occurrence. A second copy fails
even in the same file. Fix new findings. To retire an allowance, remove its
signature from ruff_baseline.tsv. Moving code between lines needs no update.
"""
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import pyflakes_baseline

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


def get_pyflakes_key(path, finding, line):
    """Reuse the existing counts for overlapping app and router findings."""
    code = finding["code"]
    message = finding["message"]
    if code == "F401":
        # Ruff points to the local alias but omits it from the message.
        start = finding["location"]["column"] - 1
        if line[:start].rstrip().endswith(" as"):
            alias = line[start:finding["end_location"]["column"] - 1]
            message = message.replace("` imported", f" as {alias}` imported")
    if code in {"F401", "F811", "F841"}:
        text = pyflakes_baseline.LINE_NUMBER.sub("line N", message.replace("`", "'"))
        text = text[:1].lower() + text[1:]
    elif code == "F541":
        text = "f-string is missing placeholders"
    else:
        return None
    return f"{path}: {text}"


def load_baseline(path):
    counts = Counter()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            continue
        name, code, signatures, reason = line.split("\t")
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
                handlers[path] = {node.lineno: node.end_lineno for node in ast.walk(tree)
                                  if isinstance(node, ast.ExceptHandler)}
            end = handlers[path][row]
        message = pyflakes_baseline.LINE_NUMBER.sub("line N", finding["message"])
        content = "\n".join([message, *source[row - 1:end]])
        signature = hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]
        yield path, code, signature, finding, source[row - 1]


def main(root=ROOT, baseline=BASELINE):
    try:
        paths = get_targets(root)
        findings = run_ruff(root, paths)
        counts = load_baseline(baseline)
        shared = Counter(pyflakes_baseline.load_baseline(pyflakes_baseline.BASELINE_PATH))
        new = 0
        for path, code, sig, finding, line in get_signatures(root, findings):
            message = finding["message"]
            key = get_pyflakes_key(path, finding, line)
            if shared[key]:
                shared[key] -= 1
            elif counts[path, code, sig]:
                counts[path, code, sig] -= 1
            else:
                loc = finding["location"]
                print(f"{path}:{loc['row']}:{loc['column']}: {code} {message} [{sig}]")
                new += 1
        print(f"Ruff checked {len(paths)} files, {len(findings)} findings, {new} new")
        return 1 if new else 0
    except (OSError, ValueError, RuntimeError, SyntaxError, subprocess.CalledProcessError) as error:
        print(f"Ruff gate failed: {error}", file=sys.stderr)
        print("Install app/requirements-lint.txt on PATH.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
