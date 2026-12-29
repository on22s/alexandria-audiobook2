"""Check the frontend scripts with ESLint: curly (CLAUDE.md Rule 18) and correctness rules.

Covers app/static/js/*.js and inline scripts in app/static/index.html via
the parse5 script processor, using the pinned packages in tools/eslint/
and the config in tools/eslint/eslint.config.mjs. There is no baseline: every
violation exits 1 and every parse or tool error exits 2.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

APP = Path(__file__).resolve().parent
ROOT = APP.parent
TOOLS = ROOT / "tools" / "eslint"
INSTALL = "npm --prefix tools/eslint ci --ignore-scripts --no-audit --no-fund"


class _InstallError(RuntimeError):
    """Raised when tools/eslint/node_modules does not match the lockfile."""


class _RootManifestError(_InstallError):
    """Raised when a tracked root manifest in tools/eslint is missing or invalid."""


def _is_symlink(path, action="inspect"):
    try:
        return path.is_symlink()
    except OSError as error:
        raise _InstallError(f"cannot {action} {path}: {error}") from error


def _reject_json_constant(token):
    raise ValueError(f"Invalid JSON constant: {token}")


def _load_json_file(path, error_type):
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as error:
        raise error_type(f"{path} is not valid UTF-8: {error}") from error
    except OSError as error:
        raise error_type(f"cannot read {path}: {error}") from error
    try:
        return json.loads(text, parse_constant=_reject_json_constant)
    except (ValueError, RecursionError) as error:
        raise error_type(f"{path} is not valid JSON: {error}") from error


def _check_installed_version(package, label, expected_version, tools):
    # Inspect parents from the outside in, before any lookup can follow a broken link.
    directory = tools
    for part in package.parent.relative_to(tools).parts:
        directory = directory / part
        if _is_symlink(directory):
            raise _InstallError(f"unexpected symlinked directory: {directory}")
    if _is_symlink(package, action="read"):
        raise _InstallError(f"unexpected symlinked manifest: {package}")
    try:
        is_file = package.is_file()
        is_dir = False if is_file else package.is_dir()
    except OSError as error:
        raise _InstallError(f"cannot read {package}: {error}") from error
    if is_dir:
        raise _InstallError(f"cannot read {package}: expected a file, found a directory")
    if not is_file:
        raise FileNotFoundError(f"{label} is not installed in {tools} (missing {package})")
    installed_manifest = _load_json_file(package, _InstallError)
    if not isinstance(installed_manifest, dict):
        raise _InstallError(
            f"Required version: {label} {expected_version}, installed None "
            f"({package} must contain a JSON object)"
        )
    installed = installed_manifest.get("version")
    if installed != expected_version:
        raise _InstallError(
            f"Required version: {label} {expected_version}, installed {installed} ({package})"
        )


def _check_node_modules_dir(nm_dir, parent_key, expected_children):
    if _is_symlink(nm_dir):
        raise _InstallError(f"unexpected symlinked node_modules directory: {nm_dir}")
    expected = expected_children.get(parent_key, set())
    ignored = {".bin", ".package-lock.json"} if not parent_key else ({".bin"} if expected else set())
    kind = "package" if not parent_key else "nested package"
    expected_scopes = {
        name.split("/", 1)[0] for name in expected if name.startswith("@") and "/" in name
    }
    try:
        entries = sorted(nm_dir.iterdir(), key=lambda p: p.name)
    except OSError as error:
        raise _InstallError(f"cannot inspect {nm_dir}: {error}") from error
    for entry in entries:
        if entry.name in ignored:
            continue
        if _is_symlink(entry):
            raise _InstallError(f"unexpected symlinked {kind}: {entry}")
        if entry.name.startswith("@"):
            try:
                is_dir = entry.is_dir()
            except OSError as error:
                raise _InstallError(f"cannot inspect {entry}: {error}") from error
            if is_dir:
                try:
                    children = sorted(entry.iterdir(), key=lambda p: p.name)
                except OSError as error:
                    raise _InstallError(f"cannot inspect {entry}: {error}") from error
                for child in children:
                    if _is_symlink(child):
                        raise _InstallError(f"unexpected symlinked {kind}: {child}")
                    if f"{entry.name}/{child.name}" not in expected:
                        raise _InstallError(f"unexpected {kind}: {child}")
                if entry.name not in expected_scopes:
                    raise _InstallError(f"unexpected {kind}: {entry}")
                continue
            raise _InstallError(f"unexpected {kind}: {entry}")
        if entry.name not in expected:
            raise _InstallError(f"unexpected {kind}: {entry}")
    if not expected:
        raise _InstallError(f"unexpected nested node_modules directory: {nm_dir}")


def _check_installed_tree(allowed, tools):
    """Reject unexpected root or nested node_modules entries outside the lock."""
    expected_children = {}
    for key in allowed:
        parent_key, sep, name = key.rpartition("/node_modules/")
        if not sep:
            parent_key = ""
            name = key.removeprefix("node_modules/")
        expected_children.setdefault(parent_key, set()).add(name)
    _check_node_modules_dir(tools / "node_modules", "", expected_children)

    def on_walk_error(error):
        raise _InstallError(f"cannot inspect {error.filename}: {error}") from error

    for key in sorted(allowed):
        pkg_dir = tools / key
        pkg_dir_str = str(pkg_dir)
        for dirpath, dirnames, filenames in os.walk(
            pkg_dir_str, followlinks=False, onerror=on_walk_error
        ):
            if "node_modules" in dirnames:
                nm_path = Path(dirpath) / "node_modules"
                if dirpath == pkg_dir_str:
                    dirnames.remove("node_modules")
                    _check_node_modules_dir(nm_path, key, expected_children)
                else:
                    raise _InstallError(f"unexpected nested node_modules directory: {nm_path}")
            elif "node_modules" in filenames and (Path(dirpath) / "node_modules").is_symlink():
                raise _InstallError(
                    f"unexpected nested node_modules directory: {Path(dirpath) / 'node_modules'}"
                )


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


def _check_locked_dependencies(packages, lock_path, tools, direct):
    """Follow required edges from the root, verifying lock and installed versions."""
    pending = [""]
    seen = {""}
    while pending:
        parent = pending.pop()
        dependencies = packages[parent].get("dependencies", {})
        if not isinstance(dependencies, dict):
            raise _RootManifestError(f"{lock_path} has invalid dependencies for {parent}")
        for name in dependencies:
            # A scoped name is one package. Ascend by node_modules boundaries.
            prefix = parent
            while True:
                key = f"{prefix}/node_modules/{name}" if prefix else f"node_modules/{name}"
                if key in packages:
                    break
                if not prefix:
                    raise _RootManifestError(f"{lock_path} is missing {name} required by {parent or 'root'}")
                prefix = prefix.rpartition("/node_modules/")[0]
            if key not in seen:
                entry = packages[key]
                version = entry.get("version") if isinstance(entry, dict) else None
                if not isinstance(version, str) or not version.strip():
                    raise _RootManifestError(f"{lock_path} has no valid version for {key}")
                # Direct dependencies were checked against the matching root pins.
                if parent or name not in direct:
                    package = tools / key / "package.json"
                    _check_installed_version(package, key, version, tools)
                seen.add(key)
                pending.append(key)
    return seen


def get_eslint(tools):
    """Return the pinned ESLint entry point, or raise if missing or unpinned."""
    manifest_path = tools / "package.json"
    manifest = _load_json_file(manifest_path, _RootManifestError)
    if not isinstance(manifest, dict):
        raise _RootManifestError(f"{manifest_path} must contain a JSON object")
    dependencies = manifest.get("dependencies")
    for name in ("eslint", "parse5", "entities", "acorn"):
        if not isinstance(dependencies, dict) or not isinstance(dependencies.get(name), str) or not dependencies[name]:
            raise _RootManifestError(f"{manifest_path} must pin {name} in dependencies")
    for name, pin in dependencies.items():
        package = tools / "node_modules" / name / "package.json"
        _check_installed_version(package, name, pin, tools)
    entry = tools / "node_modules" / "eslint" / "bin" / "eslint.js"
    if not entry.is_file():
        raise FileNotFoundError(f"ESLint executable is missing in {tools}")
    lock_path = tools / "package-lock.json"
    lock = _load_json_file(lock_path, _RootManifestError)
    packages = lock.get("packages") if isinstance(lock, dict) else None
    if not isinstance(packages, dict):
        raise _RootManifestError(f"{lock_path} must contain a packages object")
    root_entry = packages.get("")
    root_deps = root_entry.get("dependencies") if isinstance(root_entry, dict) else None
    if not isinstance(root_deps, dict):
        raise _RootManifestError(f"{lock_path} must declare root dependencies")
    for name, pin in dependencies.items():
        if root_deps.get(name) != pin:
            raise _RootManifestError(f"{lock_path} root pin for {name} is {root_deps.get(name)}, expected {pin}")
        locked_entry = packages.get(f"node_modules/{name}")
        locked = locked_entry.get("version") if isinstance(locked_entry, dict) else None
        if locked != pin:
            raise _RootManifestError(f"{lock_path} locks {name} {locked}, expected {pin}")
    seen = _check_locked_dependencies(packages, lock_path, tools, dependencies)
    _check_installed_tree(seen - {""}, tools)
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
        if isinstance(error, _RootManifestError):
            print(
                "Restore the tracked manifest file in tools/eslint, then run from the repository root: "
                f"{INSTALL}",
                file=sys.stderr,
            )
        elif isinstance(error, (FileNotFoundError, _InstallError)) or "Required version" in str(error):
            print(f"Install Node.js, then run from the repository root: {INSTALL}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
