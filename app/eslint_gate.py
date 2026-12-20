"""Check the frontend scripts with ESLint's curly rule (CLAUDE.md Rule 18).

Covers app/static/js/*.js and inline scripts in app/static/index.html via
the parse5 script processor, using the pinned packages in tools/eslint/
and the config in tools/eslint/eslint.config.mjs. There is no baseline: every
violation exits 1 and every parse or tool error exits 2.
"""
import json
from pathlib import Path
import shutil
import subprocess
import sys

APP = Path(__file__).resolve().parent
ROOT = APP.parent
TOOLS = ROOT / "tools" / "eslint"
INSTALL = "npm --prefix tools/eslint ci --ignore-scripts --no-audit --no-fund"


def get_targets(root):
    # Tracked and new local scripts; Git leaves out ignored files.
    output = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard",
         "--", "app/static/js/*.js", "app/static/index.html"], cwd=root)
    paths = sorted(set(output.decode("utf-8").split("\0")) - {""})
    if "app/static/index.html" not in paths or len(paths) < 2:
        raise ValueError("app/static/index.html and app/static/js/*.js not found")
    for path in paths:
        if "\n" in path or "\r" in path or not (root / path).is_file():
            raise ValueError(f"cannot scan {path!r}")
    return paths


def _read_installed_manifest(package, key):
    try:
        return json.loads(package.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise RuntimeError(
            f"Required version check failed: invalid JSON in {package} ({key}): {error}"
        ) from error


def _check_locked_dependencies(packages, lock_path, tools):
    """Follow required edges from the root, verifying lock and installed versions."""
    pending = [""]
    seen = {""}
    while pending:
        parent = pending.pop()
        dependencies = packages[parent].get("dependencies", {})
        if not isinstance(dependencies, dict):
            raise ValueError(f"{lock_path} has invalid dependencies for {parent}")
        for name in dependencies:
            # A scoped name is one package. Ascend by node_modules boundaries.
            prefix = parent
            shadow_candidates = []
            while True:
                key = f"{prefix}/node_modules/{name}" if prefix else f"node_modules/{name}"
                if key in packages:
                    break
                shadow_candidates.append(key)
                if not prefix:
                    raise ValueError(f"{lock_path} is missing {name} required by {parent or 'root'}")
                prefix = prefix.rpartition("/node_modules/")[0]
            for shadowed in shadow_candidates:
                shadow_path = tools / shadowed
                if shadow_path.exists():
                    raise RuntimeError(
                        f"Required version check failed: shadowed install at {shadow_path} "
                        f"overrides locked {key}"
                    )
            if key not in seen:
                entry = packages[key]
                version = entry.get("version") if isinstance(entry, dict) else None
                if not isinstance(version, str) or not version.strip():
                    raise ValueError(f"{lock_path} has no valid version for {key}")
                package = tools / key / "package.json"
                if not package.is_file():
                    raise FileNotFoundError(f"{key} is not installed in {tools}")
                installed_manifest = _read_installed_manifest(package, key)
                installed = installed_manifest.get("version") if isinstance(installed_manifest, dict) else None
                if installed != version:
                    raise RuntimeError(f"Required version: {key} {version}, installed {installed}")
                seen.add(key)
                pending.append(key)


def get_eslint(tools):
    """Return the pinned ESLint entry point, or raise if missing or unpinned."""
    manifest = json.loads((tools / "package.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError(f"{tools / 'package.json'} must contain a JSON object")
    dependencies = manifest.get("dependencies")
    for name in ("eslint", "parse5", "entities"):
        if not isinstance(dependencies, dict) or not isinstance(dependencies.get(name), str) or not dependencies[name]:
            raise ValueError(f"{tools / 'package.json'} must pin {name} in dependencies")
    for name, pin in dependencies.items():
        package = tools / "node_modules" / name / "package.json"
        if not package.is_file():
            raise FileNotFoundError(f"{name} is not installed in {tools}")
        installed_manifest = _read_installed_manifest(package, f"node_modules/{name}")
        installed = installed_manifest.get("version") if isinstance(installed_manifest, dict) else None
        if installed != pin:
            raise RuntimeError(f"Required version: {name} {pin}, installed {installed}")
    entry = tools / "node_modules" / "eslint" / "bin" / "eslint.js"
    if not entry.is_file():
        raise FileNotFoundError(f"ESLint executable is missing in {tools}")
    lock_path = tools / "package-lock.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    packages = lock.get("packages") if isinstance(lock, dict) else None
    if not isinstance(packages, dict):
        raise ValueError(f"{lock_path} must contain a packages object")
    root_entry = packages.get("")
    root_deps = root_entry.get("dependencies") if isinstance(root_entry, dict) else None
    if not isinstance(root_deps, dict):
        raise ValueError(f"{lock_path} must declare root dependencies")
    for name, pin in dependencies.items():
        if root_deps.get(name) != pin:
            raise ValueError(f"{lock_path} root pin for {name} is {root_deps.get(name)}, expected {pin}")
        locked_entry = packages.get(f"node_modules/{name}")
        locked = locked_entry.get("version") if isinstance(locked_entry, dict) else None
        if locked != pin:
            raise ValueError(f"{lock_path} locks {name} {locked}, expected {pin}")
    _check_locked_dependencies(packages, lock_path, tools)
    node = shutil.which("node")
    if not node:
        raise FileNotFoundError("node is not on PATH")
    return [node, str(entry)]


def _finding_code(message):
    if message.get("fatal"):
        return "fatal"
    if message.get("ruleId"):
        return message["ruleId"]
    return "eslint"


def run_eslint(root, paths, tools=TOOLS):
    command = get_eslint(tools) + [
        "--config", str(tools / "eslint.config.mjs"), "--format", "json",
        "--no-cache", "--no-warn-ignored", "--", *paths]
    result = subprocess.run(command, cwd=root, capture_output=True, encoding="utf-8")
    # ESLint exits 2 on a configuration or runtime error.
    if result.returncode not in (0, 1):
        raise RuntimeError(result.stderr.strip() or f"ESLint exited {result.returncode}")
    report = json.loads(result.stdout)
    if not isinstance(report, list):
        raise ValueError("ESLint JSON report must be a list")
    findings = []
    seen = set()
    root_resolved = root.resolve()
    linted = set()
    error_count = 0
    for entry in report:
        file_path = Path(entry["filePath"]).resolve()
        rel_path = file_path.relative_to(root_resolved).as_posix()
        linted.add(file_path)
        for message in entry["messages"]:
            if message.get("fatal") or message.get("severity", 2) >= 2:
                error_count += 1
            key = (
                rel_path,
                message.get("line", 0),
                message.get("column", 0),
                _finding_code(message),
                message["message"],
            )
            if key not in seen:
                seen.add(key)
                findings.append((rel_path, message))
    if bool(error_count) != bool(result.returncode):
        raise ValueError("inconsistent ESLint report and exit status")
    missing = [p for p in paths if (root / p).resolve() not in linted]
    if missing:
        raise ValueError(f"ESLint did not lint {', '.join(missing)}")
    return findings


def main(root=ROOT, *, tools=TOOLS):
    try:
        paths = get_targets(root)
        findings = run_eslint(root, paths, tools)
        has_fatal = False
        for path, message in findings:
            if message.get("fatal"):
                has_fatal = True
            code = _finding_code(message)
            print(f"{path}:{message.get('line', 0)}:{message.get('column', 0)}: "
                  f"{code} {message['message']}")
        print(f"ESLint checked {len(paths)} files, {len(findings)} findings")
        if has_fatal:
            return 2
        return 1 if findings else 0
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.CalledProcessError) as error:
        print(f"ESLint gate failed: {error}", file=sys.stderr)
        if isinstance(error, FileNotFoundError) or "Required version" in str(error):
            print(f"Install Node.js, then run from the repository root: {INSTALL}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
