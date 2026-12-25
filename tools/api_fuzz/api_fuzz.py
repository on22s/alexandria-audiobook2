"""Schemathesis route check helper: route scan, schema filter, changed routes, triage.

Standard library only, so it runs under app/env or any Python 3.12+.
tools/api_fuzz/run.sh drives it; see tools/api_fuzz/README.md.

Subcommands:
  scan     APP_DIR OUT_JSON                  AST scan of app/routers/*.py
  changed  REPO BASE HEAD SCAN_JSON OUT_JSON routes whose handler changed BASE..HEAD
  filter   SCHEMA SCAN_JSON OUT_SCHEMA OUT_EXCLUDED [--only CHANGED_JSON]
  triage   NDJSON SERVER_LOG OUT_DIR [--routes J] [--guard L] [--st-rc RC] [--kept N] [key=value...]
                                             report.md + summary.json; exit 1 findings, 2 tool error
  selftest [--e2e]                           offline checks of scan, filter, triage, guard and sandbox;
                                             --e2e also runs the real run.sh against an attacking server
"""

from __future__ import annotations

import ast
import base64
import collections
import errno
import fcntl
import hashlib
import importlib.util
import json
import os
import pathlib
import re
import shlex
import socket
import stat
import subprocess  # nosec B404 - runs git with a fixed argument list
import sys
import tempfile
import time
import urllib.parse

HTTP_METHODS = ("get", "post", "put", "delete", "patch", "head")

GUARD_DIR = pathlib.Path(__file__).resolve().parent / "guard"


def _load_by_path(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    saved = sys.dont_write_bytecode
    sys.dont_write_bytecode = True  # never leave a __pycache__ in the checkout
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = saved
    return module


def _load_guard():
    """The runtime guard module, loaded by path so its one table of entry points is shared (Rule 15)."""
    return _load_by_path("apifuzz_guard", GUARD_DIR / "apifuzz_guard.py")


def build_risky_calls(guard) -> re.Pattern:
    """The scan regex: every APP_ENTRY_POINTS name as text, then every PATTERN_ENTRY_POINTS regex."""
    parts = [re.escape(name) for name in guard.APP_ENTRY_POINTS]
    parts += [pattern for pattern, _rule in guard.PATTERN_ENTRY_POINTS]
    return re.compile("|".join(parts))


GUARD = _load_guard()
SANDBOX = _load_by_path("apifuzz_sandbox", pathlib.Path(__file__).resolve().parent / "sandbox.py")
# The exclusion rule lives here and in the guard's ENTRY_POINTS table, nowhere
# else. A route is excluded when its handler, or any app function, class or
# method it references (followed transitively across app modules: calls to
# same-module names, `mod.func` and imported names, `Cls(...)` into __init__,
# methods called on an instance whose class the scan can tell, and functions
# passed to a call), mentions one of RISKY_CALLS, when its path matches
# PATH_WORDS, when it is in EXCLUDED_ROUTES, or when the scan did not find it
# at all. The scan is only the first filter: the runtime guard in
# guard/apifuzz_guard.py refuses whatever it misses.
RISKY_CALLS = build_risky_calls(GUARD)
PATH_WORDS = re.compile(
    r"/start\b|generat|/train|preview|design|/test\b|optimi|benchmark|suggest|/tts|transcri|asr|whisper"
    r"|render|voicelab|preparer|dataset_builder|lmstudio|/llm|/stream|gpu|/events|audition|/play"
    r"|translated_edition|/shutdown|/restart|/update|nickname|persona|cast_list|review_script|explain"
    r"|readalo|drift|outlier|merge|export|/download_model|/models/.*/(load|download)|ssh|thunder"
)
# Plain reads that PATH_WORDS would exclude by their path alone ("generat"); the
# scan still applies to them. score2's red team fuzzed both with no guard refusal.
PATH_WORD_EXCEPTIONS = {"GET /api/generate_script/bracket_roles", "GET /api/generate_script/preflight/{job_id}"}
# Plain reads whose handler mentions a risky name only in a branch they never take.
# The runtime guard still refuses the risky branch if one is ever taken.
SAFE_GETS = {"/api/config", "/api/sound_design/candidates"}
# Routes excluded by hand: add one here when the runtime guard reports
# "unsafe route reached X" for a route the scan kept. "METHOD path": reason.
EXCLUDED_ROUTES: dict[str, str] = {}
# Files under app/ that no route reads, so a change to them never forces the full
# run: tests, the frontend, and the API contract snapshots (read only by the
# snapshot tools and tests; checked 2026-12-17). A route PR updates the snapshots.
CHANGED_IGNORE_PREFIXES = ("app/tests/", "app/static/", "app/api_contract/")
# Directories under app/ that hold no served code.
SCAN_SKIP_DIRS = {"env", "tests", "__pycache__", "node_modules", "static"}

# Schemathesis checks whose failures are expected for this app (report "S-FA"):
# FastAPI routes do not declare the HTTPExceptions they raise, HEAD has no Allow
# header, and "/" and the favicon are not JSON.
NOISE_CHECKS = {
    "status_code_conformance": "Undocumented HTTP status code",
    "positive_data_acceptance": "API rejected schema-compliant request",
    "allow_header_conformance": "Invalid Allow header",
    "unsupported_method": "Unsupported methods",
    "content_type_conformance": "Undocumented Content-Type",
}
SERVER_ERROR_CHECK = "not_a_server_error"
CONTRACT_CHECK = "response_schema_conformance"
# The only 5xx answers that are not findings: (operation, status) -> why it is deliberate.
# Unused while the Calibre routes are excluded by the scan (they reach `keyring`);
# kept so the rule is ready if they are ever fuzzed.
DELIBERATE_5XX = {
    ("POST /api/calibre/config", 503):
        "Calibre password store unavailable: the server has no OS keyring (JSON detail)",
}


# ---------------------------------------------------------------- scan

def _router_prefixes(tree: ast.Module) -> dict[str, str]:
    """Map each `name = APIRouter(prefix=...)` variable to its prefix."""
    prefixes = {}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "APIRouter"
        ):
            prefix = ""
            for kw in node.value.keywords:
                if kw.arg == "prefix" and isinstance(kw.value, ast.Constant):
                    prefix = str(kw.value.value)
            for target in node.targets:
                if isinstance(target, ast.Name):
                    prefixes[target.id] = prefix
    return prefixes


def _route_methods(dec: ast.Call) -> list[str]:
    assert isinstance(dec.func, ast.Attribute)  # nosec B101 - checked by caller
    if dec.func.attr != "api_route":
        return [dec.func.attr.upper()]
    for kw in dec.keywords:
        if kw.arg == "methods" and isinstance(kw.value, (ast.List, ast.Tuple)):
            return [str(e.value).upper() for e in kw.value.elts if isinstance(e, ast.Constant)]
    return ["GET"]


def normalize_path(path: str) -> str:
    """`/x/{name:path}` -> `/x/{name}`, the form the OpenAPI schema uses."""
    return re.sub(r"\{([^}:]+):[^}]*\}", r"{\1}", path)


def _strip_docstrings(tree: ast.AST) -> None:
    """Replace docstrings with `pass`, so words in them are not read as calls."""
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if (
            isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and body and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str)
        ):
            body[0] = ast.copy_location(ast.Pass(), body[0])


class _Module:
    """One app module: its functions, classes, methods, module-level instances, and what its imports bind.

    A class is entered through its constructor: calling `Cls(...)` follows
    `Cls.__init__`. A method called on an instance is followed when the scan
    can tell the instance's class (see AppIndex.types_of); otherwise the
    runtime guard covers what it reaches.
    """

    def __init__(self, name: str, is_pkg: bool, src: str):
        self.name = name
        self.is_pkg = is_pkg
        self.tree = ast.parse(src)
        _strip_docstrings(self.tree)
        self.units: dict[str, ast.AST] = {}
        self.classes: set[str] = set()
        self.bases: dict[str, list] = {}
        # name -> value expressions of a module-level `name = ...`
        self.globals: dict[str, list] = collections.defaultdict(list)
        # class -> attribute -> value expressions of `self.attr = ...` in its methods
        self.attrs: dict[str, dict[str, list]] = {}
        self._collect_units(self.tree.body)
        self.imports: dict[str, tuple] = {}

    def _collect_units(self, body) -> None:
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.units[node.name] = node  # a later definition wins, as at runtime
            elif isinstance(node, ast.ClassDef):
                self.classes.add(node.name)
                self.bases[node.name] = list(node.bases)
                attrs = self.attrs.setdefault(node.name, collections.defaultdict(list))
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        self.units[f"{node.name}.{item.name}"] = item
                        for n in ast.walk(item):
                            for target, value in _assignments(n):
                                if (isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name)
                                        and target.value.id == "self"):
                                    attrs[target.attr].append(value)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                for target, value in _assignments(node):
                    if isinstance(target, ast.Name):
                        self.globals[target.id].append(value)
            elif isinstance(node, ast.If):
                self._collect_units(node.body)
                self._collect_units(node.orelse)
            elif isinstance(node, ast.Try):
                for part in (node.body, node.orelse, node.finalbody, *[h.body for h in node.handlers]):
                    self._collect_units(part)

    @staticmethod
    def code(node) -> str:
        """The unit's code without comments and docstrings, for the RISKY_CALLS match."""
        return ast.unparse(node)


def _assignments(node):
    """(target, value) pairs bound by one statement: `x = v`, `x: T = v` (value T if no v), `with v as x`."""
    if isinstance(node, ast.Assign):
        return [(t, node.value) for t in node.targets]
    if isinstance(node, ast.AnnAssign):
        return [(node.target, node.value if node.value is not None else node.annotation)]
    if isinstance(node, (ast.With, ast.AsyncWith)):
        return [(item.optional_vars, item.context_expr) for item in node.items if item.optional_vars is not None]
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        args = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
        return [(ast.Name(id=a.arg), _Annotation(a.annotation)) for a in args if a.annotation is not None]
    return []


class _Annotation(ast.expr):
    """Marks a parameter or variable annotation, so its class names are read as types, not calls."""

    def __init__(self, expr):
        super().__init__()
        self.expr = expr


class AppIndex:
    """Every module under app/, so a handler's references can be followed across modules."""

    def __init__(self, app_dir: pathlib.Path):
        self.mods: dict[str, _Module] = {}
        for root, dirs, files in os.walk(app_dir):
            dirs[:] = sorted(d for d in dirs if d not in SCAN_SKIP_DIRS and not d.startswith("."))
            for fname in sorted(files):
                if not fname.endswith(".py"):
                    continue
                path = pathlib.Path(root, fname)
                parts = list(path.relative_to(app_dir).with_suffix("").parts)
                is_pkg = parts[-1] == "__init__"
                if is_pkg:
                    parts = parts[:-1]
                if not parts:
                    continue
                try:
                    mod = _Module(".".join(parts), is_pkg, path.read_text(encoding="utf-8"))
                except (SyntaxError, UnicodeDecodeError, ValueError):
                    continue
                self.mods[mod.name] = mod
        for mod in self.mods.values():
            self._bind_imports(mod)
        self._edges: dict[tuple, set] = {}
        self._hits: dict[tuple, list] = {}

    def _bind_imports(self, mod: _Module) -> None:
        for node in ast.walk(mod.tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.asname:
                        mod.imports[a.asname] = ("mod", a.name)
                    else:
                        mod.imports[a.name.split(".")[0]] = ("mod", a.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    pkg = mod.name.split(".") if mod.is_pkg else mod.name.split(".")[:-1]
                    pkg = pkg[:len(pkg) - (node.level - 1)] if node.level > 1 else pkg
                    base = ".".join(pkg + ([node.module] if node.module else []))
                for a in node.names:
                    full = f"{base}.{a.name}" if base else a.name
                    if full in self.mods:
                        mod.imports[a.asname or a.name] = ("mod", full)
                    else:
                        mod.imports[a.asname or a.name] = ("sym", base, a.name)

    # ---- classes and methods

    def class_ref(self, mod: _Module, expr):
        """(module, class) an expression names, or None: `Cls`, an imported `Cls`, `mod.Cls`, or "Cls"."""
        if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
            try:
                expr = ast.parse(expr.value, mode="eval").body
            except (SyntaxError, ValueError):  # ValueError: the string holds a NUL byte
                return None
        if isinstance(expr, ast.Name):
            if expr.id in mod.classes:
                return (mod.name, expr.id)
            imp = mod.imports.get(expr.id)
            if imp and imp[0] == "sym" and imp[1] in self.mods and imp[2] in self.mods[imp[1]].classes:
                return (imp[1], imp[2])
        elif isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name):
            imp = mod.imports.get(expr.value.id)
            target = (imp[1] if imp[0] == "mod" else f"{imp[1]}.{imp[2]}") if imp else None
            if target in self.mods and expr.attr in self.mods[target].classes:
                return (target, expr.attr)
        return None

    def method(self, cls: tuple, name: str, seen=None):
        """The unit `cls.name` runs: the class's own method, else the first base class (in app code) that has it."""
        seen = set() if seen is None else seen
        if cls in seen:
            return None
        seen.add(cls)
        mod = self.mods[cls[0]]
        if f"{cls[1]}.{name}" in mod.units:
            return (cls[0], f"{cls[1]}.{name}")
        for base in mod.bases.get(cls[1], []):
            ref = self.class_ref(mod, base)
            found = ref and self.method(ref, name, seen)
            if found:
                return found
        return None

    def _class_attrs(self, cls: tuple, attr: str, seen=None) -> list:
        """(module, value) of every `self.attr = value` in the class or its app base classes."""
        seen = set() if seen is None else seen
        if cls in seen:
            return []
        seen.add(cls)
        mod = self.mods[cls[0]]
        out = [(mod, v) for v in mod.attrs.get(cls[1], {}).get(attr, [])]
        for base in mod.bases.get(cls[1], []):
            ref = self.class_ref(mod, base)
            if ref:
                out += self._class_attrs(ref, attr, seen)
        return out

    def _global_values(self, mod_name: str, name: str, seen: set) -> list:
        """(module, value) of a module-level `name = value`, following `from m import name`."""
        if (mod_name, name) in seen or mod_name not in self.mods:
            return []
        seen.add((mod_name, name))
        mod = self.mods[mod_name]
        if name in mod.globals:
            return [(mod, v) for v in mod.globals[name]]
        imp = mod.imports.get(name)
        if imp and imp[0] == "sym":
            return self._global_values(imp[1], imp[2], seen)
        return []

    def types_of(self, mod: _Module, expr, local: dict, cls, seen=None) -> set:
        """App classes an expression's value can be an instance of, as far as the scan can tell.

        Known: `Cls(...)`, a local bound to one (`x = Cls(...)`, `with Cls() as x`,
        `x: Cls`), an annotated parameter, `self`/`cls` in a method, `self.attr`
        set in the class, and a module-level instance (`pm = Cls(...)`), also
        through `from m import pm` and `m.pm`.
        """
        seen = set() if seen is None else seen
        if isinstance(expr, _Annotation):
            return {ref for n in ast.walk(expr.expr) if (ref := self.class_ref(mod, n))}
        if isinstance(expr, ast.Call):
            ref = self.class_ref(mod, expr.func)
            return {ref} if ref else set()
        values: list = []
        if isinstance(expr, ast.Name):
            if expr.id in ("self", "cls") and cls:
                return {cls}
            if expr.id in local:
                values = [(mod, v) for v in local[expr.id]]
            else:
                values = self._global_values(mod.name, expr.id, seen)
        elif isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name):
            if expr.value.id == "self" and cls:
                values = self._class_attrs(cls, expr.attr)
            else:
                imp = mod.imports.get(expr.value.id)
                if imp and imp[0] == "mod":
                    values = self._global_values(imp[1], expr.attr, seen)
        out: set = set()
        for vmod, value in values:
            if id(value) not in seen:
                seen.add(id(value))
                out |= self.types_of(vmod, value, {} if vmod is not mod else local, cls if vmod is mod else None, seen)
        return out

    # ---- references

    def _resolve_name(self, mod: _Module, name: str):
        if name in mod.units:
            return (mod.name, name)
        imp = mod.imports.get(name)
        if imp and imp[0] == "sym" and imp[1] in self.mods and imp[2] in self.mods[imp[1]].units:
            return (imp[1], imp[2])
        return None

    def _resolve(self, mod: _Module, expr, local: dict, cls):
        """The unit an expression calls or passes: a function, `Cls(...)`'s __init__, or a method."""
        ref = self.class_ref(mod, expr)
        if ref:
            return self.method(ref, "__init__")
        if isinstance(expr, ast.Name):
            return self._resolve_name(mod, expr.id)
        if not isinstance(expr, ast.Attribute):
            return None
        owner = self.class_ref(mod, expr.value)  # Cls.static_or_class_method
        if owner:
            return self.method(owner, expr.attr)
        if isinstance(expr.value, ast.Name):
            imp = mod.imports.get(expr.value.id)
            if imp:
                target = imp[1] if imp[0] == "mod" else f"{imp[1]}.{imp[2]}"
                if target in self.mods and expr.attr in self.mods[target].units:
                    return (target, expr.attr)
        for typ in sorted(self.types_of(mod, expr.value, local, cls)):  # obj.method()
            found = self.method(typ, expr.attr)
            if found:
                return found
        return None

    def node_of(self, key: tuple):
        mod_name, unit = key[0], key[1]
        return key[2] if len(key) > 2 else self.mods[mod_name].units[unit]

    def edges(self, key: tuple) -> set:
        """App functions, classes and methods the unit calls, or passes to a call (callbacks, thread targets)."""
        if key in self._edges:
            return self._edges[key]
        mod = self.mods[key[0]]
        node = self.node_of(key)
        owner = key[1].rsplit(".", 1)[0] if "." in key[1] else ""
        cls = (mod.name, owner) if owner in mod.classes else None
        local: dict[str, list] = collections.defaultdict(list)
        for n in ast.walk(node):
            for target, value in _assignments(n):
                if isinstance(target, ast.Name):
                    local[target.id].append(value)
        out = set()
        for n in ast.walk(node):
            if not isinstance(n, ast.Call):
                continue
            for expr in [n.func, *n.args, *[k.value for k in n.keywords]]:
                ref = self._resolve(mod, expr, local, cls)
                if ref is not None and ref[:2] != key[:2]:
                    out.add(ref)
        self._edges[key] = out
        return out

    def hits(self, key: tuple) -> list:
        if key not in self._hits:
            code = _Module.code(self.node_of(key))
            self._hits[key] = sorted({m.group(0) for m in RISKY_CALLS.finditer(code)})
        return self._hits[key]

    def reach(self, start: tuple) -> tuple[list, str]:
        """Risky names reachable from `start`, and the shortest chain to the first one."""
        seen = {start[:2]: [start]}
        frontier = [start]
        hits: set = set()
        via = ""
        while frontier:
            nxt = []
            for key in frontier:
                h = self.hits(key)
                if h:
                    hits.update(h)
                    if not via:
                        via = " -> ".join(f"{k[0]}.{k[1]}" for k in seen[key[:2]]) + f" [{h[0]}]"
                for ref in sorted(self.edges(key)):
                    if ref not in seen:
                        seen[ref] = seen[key[:2]] + [ref]
                        nxt.append(ref)
            frontier = nxt
        return sorted(hits), via


def _scan_module(index: AppIndex, mod: _Module, file_name: str) -> list[dict]:
    prefixes = _router_prefixes(mod.tree)
    out = []
    for n in ast.walk(mod.tree):
        if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for dec in n.decorator_list:
            if not (
                isinstance(dec, ast.Call)
                and isinstance(dec.func, ast.Attribute)
                and dec.func.attr in (*HTTP_METHODS, "api_route")
                and dec.args
                and isinstance(dec.args[0], ast.Constant)
            ):
                continue
            # Keyed by module, name and line, so same-named functions never share a body.
            hits, via = index.reach((mod.name, n.name, n))
            start = min([n.lineno] + [d.lineno for d in n.decorator_list])
            owner = dec.func.value
            prefix = prefixes.get(owner.id, "") if isinstance(owner, ast.Name) else ""
            for method in _route_methods(dec):
                out.append({
                    "method": method,
                    "path": normalize_path(prefix + str(dec.args[0].value)),
                    "file": file_name,
                    "func": n.name,
                    "start": start,
                    "end": n.end_lineno or n.lineno,
                    "hits": hits,
                    "via": via,
                })
    return out


def scan_source(src: str, file_name: str, extra: dict[str, str] | None = None) -> list[dict]:
    """Scan one router module given as text; `extra` adds other app modules by dotted name."""
    with tempfile.TemporaryDirectory() as tmp:
        app = pathlib.Path(tmp)
        target = app / file_name.removeprefix("app/")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(src, encoding="utf-8")
        for name, text in (extra or {}).items():
            p = app / (name.replace(".", "/") + ".py")
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text, encoding="utf-8")
        return scan_app(app)


def scan_app(app_dir: pathlib.Path) -> list[dict]:
    index = AppIndex(app_dir)
    routes = []
    for name in sorted(index.mods):
        if name.startswith("routers."):
            routes += _scan_module(index, index.mods[name], f"app/routers/{name.split('.', 1)[1]}.py")
    # A handler that other code calls as a function is a shared function: a change
    # to it reaches more than its own route, so --changed-against falls back for it.
    handlers = {(f"routers.{r['file'].removeprefix('app/routers/').removesuffix('.py')}", r["func"]) for r in routes}
    callers = collections.defaultdict(set)
    for name, mod in index.mods.items():
        for unit in list(mod.units):
            for ref in index.edges((name, unit)):
                if ref[:2] in handlers and ref[:2] != (name, unit):
                    callers[ref[:2]].add(f"{name}.{unit}")
    for r in routes:
        key = (f"routers.{r['file'].removeprefix('app/routers/').removesuffix('.py')}", r["func"])
        r["called_by"] = sorted(callers.get(key, ()))
    return routes


# ---------------------------------------------------------------- changed

def parse_changed_lines(diff_text: str) -> dict[str, set[int]]:
    """Map each file in a `git diff -U0` to the new-side lines its hunks touch.

    A pure deletion touches no new line, so it is recorded as the line it sits
    after (and the one following), which is inside the handler it was cut from.
    A deleted file maps to an empty set.
    """
    changed: dict[str, set[int]] = collections.defaultdict(set)
    current = None
    old = None
    for line in diff_text.splitlines():
        if line.startswith("--- "):
            old = line[6:] if line.startswith("--- a/") else None
            continue
        if line.startswith("+++ "):
            target = line[4:]
            current = target[2:] if target.startswith("b/") else None
            if current is None and old:
                changed[old] = set()  # deleted file: no new-side line
            continue
        m = re.match(r"@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", line)
        if m and current:
            start, count = int(m.group(1)), int(m.group(2) or "1")
            if count == 0:
                changed[current].update({start, start + 1})
            else:
                changed[current].update(range(start, start + count))
    return dict(changed)


def select_changed(routes: list[dict], changed: dict[str, set[int]]) -> list[dict]:
    return [
        r for r in routes
        if any(r["start"] <= ln <= r["end"] for ln in changed.get(r["file"], ()))
    ]


def plan_changed(routes: list[dict], changed: dict[str, set[int]]) -> tuple[list[dict], str | None]:
    """Routes to fuzz for a diff, or a reason to run the full check instead.

    Only a diff confined to route handlers can be checked route by route. A
    change to any other served app module, to a router module outside its
    handlers (a shared helper, an import), a data file under app/ that routes
    may read (anything but .py and CHANGED_IGNORE_PREFIXES), a deleted file, or a diff that selects no route at all falls back to the
    full check.
    """
    selected = select_changed(routes, changed)
    spans = collections.defaultdict(list)
    for r in routes:
        spans[r["file"]].append((r["start"], r["end"]))
    reasons = []
    for fname in sorted(changed):
        if not fname.startswith("app/") or fname.startswith(CHANGED_IGNORE_PREFIXES):
            continue
        lines = changed[fname]
        if not fname.endswith(".py"):
            reasons.append(f"{fname} is a data file routes may read")
        elif not lines:
            reasons.append(f"{fname} was deleted")
        elif not fname.startswith("app/routers/"):
            reasons.append(f"{fname} is not a route module (a helper routes may share)")
        else:
            outside = sorted(ln for ln in lines if not any(a <= ln <= b for a, b in spans.get(fname, ())))
            if outside:
                reasons.append(f"{fname} changed outside a route handler (line {outside[0]})")
    for r in selected:
        if r.get("called_by"):
            reasons.append(f"{r['file']}:{r['func']} is also called by {', '.join(r['called_by'])} (a shared function)")
    if not reasons and not selected:
        reasons.append("the diff changes no route handler")
    return selected, ("; ".join(reasons) if reasons else None)


def git_changed_lines(repo: str, base: str, head: str) -> dict[str, set[int]]:
    diff = subprocess.run(  # nosec B603 B607 - fixed git argv, no shell
        ["git", "-C", repo, "diff", "-U0", "--text", "--no-color", "--no-ext-diff", "--no-renames", base, head, "--", "app"],
        check=True, capture_output=True, text=True,
    ).stdout
    return parse_changed_lines(diff)


# ---------------------------------------------------------------- filter

def filter_schema(schema: dict, routes: list[dict], only: set[tuple[str, str]] | None = None):
    """Drop unsafe operations (and, with `only`, everything not in it) from an OpenAPI schema.

    Returns (filtered_schema, excluded, kept, not_selected, reasons): lists of
    "METHOD path", and the reason each excluded operation was dropped. An
    operation the scan did not find is excluded: the rule fails closed.
    """
    scanned = {(r["method"], normalize_path(r["path"])): r for r in routes}
    schema = json.loads(json.dumps(schema))
    excluded, kept, not_selected = [], [], []
    reasons: dict[str, str] = {}
    for path, ops in list(schema.get("paths", {}).items()):
        for m in [k for k in ops if k in HTTP_METHODS]:
            key = (m.upper(), path)
            label = f"{key[0]} {path}"
            route = scanned.get(key)
            if label in EXCLUDED_ROUTES:
                reason = f"EXCLUDED_ROUTES: {EXCLUDED_ROUTES[label]}"
            elif route is None:
                reason = "not found by the route scan"
            elif route["hits"] and not (key[0] == "GET" and path in SAFE_GETS):
                reason = f"reaches {', '.join(route['hits'])} via {route.get('via', '')}"
            elif PATH_WORDS.search(path) and label not in PATH_WORD_EXCEPTIONS:
                reason = "path word"
            else:
                reason = ""
            if reason:
                excluded.append(label)
                reasons[label] = reason
                del ops[m]
            elif only is not None and key not in only:
                not_selected.append(label)
                del ops[m]
            else:
                kept.append(label)
        if not any(k in ops for k in HTTP_METHODS):
            del schema["paths"][path]
    return schema, sorted(excluded), sorted(kept), sorted(not_selected), reasons


# ---------------------------------------------------------------- triage

def _response_of(interaction: dict | None) -> dict | None:
    return (interaction or {}).get("response")


def _body_bytes(blob) -> bytes:
    if isinstance(blob, dict) and "$base64" in blob:
        return base64.b64decode(blob["$base64"])
    if isinstance(blob, str):
        return blob.encode()
    return b""


def is_deliberate_5xx(operation: str, status: int, body: bytes) -> bool:
    """Only an (operation, status) pair in DELIBERATE_5XX, answered with JSON `detail`."""
    if (operation, status) not in DELIBERATE_5XX:
        return False
    try:
        data = json.loads(body)
    except ValueError:
        return False
    return isinstance(data, dict) and "detail" in data


def curl_for(interaction: dict) -> str:
    req = interaction.get("request") or {}
    parts = ["curl", "-sS", "-X", req.get("method", "GET")]
    for name, values in (req.get("headers") or {}).items():
        if name.lower() in ("user-agent", "accept-encoding", "connection", "content-length", "accept"):
            continue
        for v in values:
            parts += ["-H", f"{name}: {v}"]
    body = _body_bytes(req.get("body"))
    if body:
        parts += ["--data-binary", body.decode("utf-8", "backslashreplace")]
    parts.append(req.get("uri", ""))
    return " ".join(shlex.quote(p) for p in parts)


def read_diagnostics(lines):
    """Server errors the app logged through AlexandriaDiagnostics (status >= 500), one at a time from LINES."""
    for line in lines:
        _, sep, payload = line.partition("AlexandriaDiagnostics:")
        if not sep:
            continue
        try:
            rec = json.loads(payload)
            status = int(rec.get("status_code") or 0) if isinstance(rec, dict) else 0
        except (ValueError, TypeError, AttributeError):
            continue
        if status >= 500:
            yield rec


def _app_frame(rec: dict) -> str:
    """The three deepest frames, innermost last: enough to see the raising call."""
    frames = (rec.get("traceback") or [])[-3:]
    return " > ".join(f"{f.get('file')}:{f.get('line')} {f.get('function')}" for f in frames)


def too_large(*paths: pathlib.Path) -> list[str]:
    """Inputs over sandbox.FILE_MAX bytes, which the triage refuses to read (a sparse file costs no disk
    inside the sandbox but its full size in memory here)."""
    big = []
    for p in paths:
        try:
            size = p.stat().st_size
        except OSError:
            continue
        if size > SANDBOX.FILE_MAX:
            big.append(f"{p} is {size} bytes, more than {SANDBOX.FILE_MAX}")
    return big


# The triage streams what the sandbox wrote and keeps only counts and a bounded number of groups, so its memory
# does not grow with the number of records (run.sh also runs it under sandbox.py's "reader" scope).
LINE_MAX = 4 << 20  # one server.log or guard log line
EVENT_MAX = 64 << 20  # one Schemathesis event; a full run's largest is about 20 MB
RECORDS_MAX = 100_000  # guard records, and AlexandriaDiagnostics 5xx records; a full run has 1 and about 3,800
GROUPS_MAX = 1_000  # distinct guard or diagnostics groups kept
FIELD_MAX = 500  # characters kept from a record field the triage groups by


class LogLines:
    """PATH's lines (those KEEP accepts, if given), one at a time; after a pass, .skipped counts the lines longer
    than LINE_MAX that were skipped.

    Read in 1 MiB blocks with NUL bytes dropped, so a sparse hole the server made in its own log costs
    neither memory here nor the record that follows it."""

    def __init__(self, path: pathlib.Path, keep=None, line_max: int = LINE_MAX):
        self.path, self.keep, self.line_max, self.skipped = path, keep, line_max, 0

    def __iter__(self):
        self.skipped, buf, too_long = 0, b"", False
        with self.path.open("rb") as fh:
            while True:
                chunk = fh.read(1 << 20)
                parts = (buf + chunk.replace(b"\0", b"")).split(b"\n") if chunk else [buf]
                buf = parts.pop() if chunk else b""
                for raw in parts:
                    if too_long:
                        too_long = False  # the tail of a line already skipped
                        continue
                    if len(raw) > self.line_max:  # ended inside the block that took it past line_max
                        self.skipped += 1
                        continue
                    text = raw.decode("utf-8", errors="replace")
                    if self.keep is None or self.keep(text):
                        yield text
                if len(buf) > self.line_max:
                    self.skipped += 0 if too_long else 1
                    buf, too_long = b"", True
                if not chunk:
                    break


class Events:
    """Schemathesis' ndjson events, read again on every pass, one line at a time. After a pass, .problems names
    what could not be read (a line over EVENT_MAX, or one that is not a JSON object): the run is then incomplete."""

    def __init__(self, path: pathlib.Path):
        self.lines, self.problems = LogLines(path, line_max=EVENT_MAX), []

    def __iter__(self):
        self.problems, bad = [], 0
        for line in self.lines:
            if not line.strip():
                continue
            try:
                ev = json.loads(line)
            except ValueError:
                ev = None
            if isinstance(ev, dict):
                yield ev
            else:
                bad += 1
        if self.lines.skipped:
            self.problems.append(f"{self.lines.skipped} Schemathesis events over {EVENT_MAX} bytes were not read")
        if bad:
            self.problems.append(f"{bad} Schemathesis ndjson lines are not JSON objects")


def _clip(v):
    return v[:FIELD_MAX] if isinstance(v, str) else v


class GuardRecords:
    """The runtime guard's records in PATH, one at a time (LogLines: NULs dropped); after a pass, .skipped counts
    the guard lines over LINE_MAX that were not read (one could be a refusal, so the run is then incomplete)."""

    def __init__(self, path: pathlib.Path):
        self.lines = LogLines(path)

    def __iter__(self):
        return (rec for rec in map(_json_or_none, self.lines) if isinstance(rec, dict))

    @property
    def skipped(self) -> int:
        return self.lines.skipped


def guard_records(path: pathlib.Path):
    """GuardRecords for PATH, or None when the file is missing."""
    return GuardRecords(path) if path.exists() else None


def _json_or_none(line: str):
    try:
        return json.loads(line)
    except ValueError:
        return None


def _guard_route(rec: dict, routes: list[dict]) -> str:
    """The route a guard record came from: the route being served, else the outermost handler frame."""
    if rec.get("route"):
        return normalize_path(rec["route"])
    by_func = collections.defaultdict(list)
    for r in routes:
        by_func[(r["file"], r["func"])].append(f"{r['method']} {r['path']}")
    for frame in rec.get("route_frames") or []:
        fname, _, func = frame.rsplit(":", 2)
        labels = by_func.get((f"app/{fname}", func))
        if labels:
            return " | ".join(sorted(labels))
    where = (rec.get("app_frames") or rec.get("stack") or ["?"])[-1]
    return f"no route handler on the stack (innermost app frame {where}, phase {rec.get('phase')})"


def triage_guard(records, routes: list[dict]) -> dict:
    """Group the guard's RECORDS (an iterable, read once; None: no guard log). "overflow" names why reading
    stopped early (more than RECORDS_MAX records or GROUPS_MAX groups), which makes the run a tool error."""
    if records is None:
        return {"active": False, "unsafe": [], "allowed": [], "overflow": ""}
    active, overflow, n = False, "", 0
    unsafe: dict[str, dict] = {}
    allowed = collections.Counter()
    for rec in records:
        n += 1
        if n > RECORDS_MAX or len(unsafe) + len(allowed) >= GROUPS_MAX:
            overflow = (f"the guard log holds more than {RECORDS_MAX} records or {GROUPS_MAX} distinct groups; "
                        "the triage stopped reading it")
            break
        if rec.get("kind") == "installed":
            active = True
            continue
        if not rec.get("refused"):
            allowed[(_clip(rec.get("kind")), _clip(rec.get("detail")), _clip(rec.get("phase")))] += 1
            continue
        route = _clip(_guard_route(rec, routes))
        u = unsafe.setdefault(route, {"route": route, "reached": set(), "count": 0,
                                      "example_stack": [_clip(f) for f in (rec.get("stack") or [])[-20:]]})
        if len(u["reached"]) < 20:
            u["reached"].add(_clip(f"{rec.get('kind')} {rec.get('detail')}"))
        u["count"] += 1
    return {
        "active": active,
        "unsafe": [dict(u, reached=sorted(u["reached"])) for _, u in sorted(unsafe.items())],
        "allowed": [{"kind": k[0], "detail": k[1], "phase": k[2], "count": n} for k, n in sorted(allowed.items(), key=str)],
        "overflow": overflow,
    }


# Schemathesis phases that run every selected operation once each (stateful runs links, not operations).
PER_OPERATION_PHASES = ("examples", "coverage", "fuzzing")


def check_run_complete(events, st_rc: str | None = None, kept: int | None = None) -> list[str]:
    """Reasons the Schemathesis run is not a complete result. Empty when it is.

    A run that exits early, crashes, is killed, or finishes fewer scenarios
    than its own plan (operations selected x per-operation phases started) is
    not a clean pass, whatever its findings say.
    """
    if kept == 0:
        return []  # nothing was fuzzed, by plan
    reasons = []
    if st_rc is not None and st_rc not in ("0", "1"):
        reasons.append(f"Schemathesis exited {st_rc} (only 0 and 1 mean it finished)")
    counts: collections.Counter = collections.Counter()
    selected = None
    phases_on = []
    stop = None
    per_phase: collections.Counter = collections.Counter()
    for ev in events:
        kind = next(iter(ev), "")
        counts[kind] += 1
        body = ev.get(kind) or {}
        if kind == "LoadingFinished":
            selected = ((body.get("statistic") or {}).get("operations") or {}).get("selected")
        elif kind == "PhaseStarted":
            phase = body.get("phase") or {}
            if phase.get("is_enabled") and phase.get("name") in PER_OPERATION_PHASES:
                phases_on.append(phase["name"])
        elif kind == "ScenarioFinished":
            per_phase[body.get("phase")] += 1
        elif kind == "EngineFinished":
            stop = body.get("stop_reason")
        elif kind == "FatalError":
            exc = body.get("exception") or {}
            reasons.append(f"Schemathesis FatalError: {exc.get('type', '?')}: {str(exc.get('message', ''))[:200]}")
    if not counts["EngineFinished"]:
        reasons.append("no EngineFinished event: Schemathesis stopped before it finished")
    elif stop != "completed":
        reasons.append(f"Schemathesis stopped early (stop_reason {stop})")
    if counts["ScenarioStarted"] != counts["ScenarioFinished"]:
        reasons.append(f"{counts['ScenarioStarted'] - counts['ScenarioFinished']} scenarios started and never finished")
    if selected is None:
        reasons.append("no LoadingFinished event: the plan (operations selected) is unknown")
    else:
        if kept is not None and selected != kept:
            reasons.append(f"Schemathesis selected {selected} operations, the filtered schema has {kept}")
        for phase in phases_on:
            if per_phase[phase] < selected:
                reasons.append(f"phase {phase} finished {per_phase[phase]} of {selected} operations")
    return reasons


def _path_ids(uri: str) -> set[str]:
    """The diagnostics resource_id the app would log for this request (sha256 of the path, 16 hex)."""
    path = urllib.parse.urlsplit(uri).path
    return {hashlib.sha256(os.fsencode(p)).hexdigest()[:16] for p in (path, urllib.parse.unquote(path))}


def triage(events, log_lines, routes: list[dict] | None = None,
           st_rc: str | None = None, kept: int | None = None) -> dict:
    """EVENTS: Schemathesis' events (iterated twice); LOG_LINES: server.log's lines (iterated once)."""
    findings: dict[tuple, dict] = {}
    noise: collections.Counter = collections.Counter()
    noise_ops: dict[str, set] = collections.defaultdict(set)
    deliberate: dict[tuple, dict] = {}
    errored = []
    untested = []
    labels_by_path_id: dict[str, set] = collections.defaultdict(set)
    cases_total = 0

    def add_finding(kind, op, title, case_id, interaction, status=None, count=1):
        key = (kind, op, title)
        f = findings.setdefault(key, {
            "kind": kind, "operation": op, "title": title, "cases": 0,
            "statuses": set(), "example_case": case_id,
            "example_curl": curl_for(interaction) if interaction else "",
        })
        f["cases"] += count
        if status is not None:
            f["statuses"].add(status)

    for ev in events:
        err = ev.get("NonFatalError")
        if err:
            value = err.get("value") or {}
            untested.append({"operation": err.get("label") or "?", "phase": err.get("phase"),
                             "error": f"{value.get('type', '?')}: {str(value.get('message', ''))[:200]}"})
            add_finding("untested (Schemathesis error)", err.get("label") or "?",
                        str(value.get("type") or "error"), "", None)
            continue
        s = ev.get("ScenarioFinished")
        if not s:
            continue
        rec = s.get("recorder") or {}
        cases = rec.get("cases") or {}
        checks = rec.get("checks") or {}
        inters = rec.get("interactions") or {}
        scenario_errored = any(c.get("status") == "error" for cs in checks.values() for c in cs)
        for cid, node in cases.items():
            cases_total += 1
            value = node.get("value") or {}
            label = f"{value.get('method')} {value.get('path')}"
            case_checks = checks.get(cid) or []
            inter = inters.get(cid)
            if inter is not None:
                for pid in _path_ids((inter.get("request") or {}).get("uri", "")):
                    labels_by_path_id[pid].add(label)
            resp = _response_of(inter)
            status = resp.get("status_code") if resp else None
            failed = [c for c in case_checks if c.get("status") == "failure"]
            # Same rule as schemathesis.engine.statistic: these are the "errored" cases.
            if any(c.get("status") == "error" for c in case_checks) or (
                not case_checks and (scenario_errored or resp is None)
            ):
                phase = (value.get("meta") or {}).get("phase") or {}
                description = (phase.get("data") or {}).get("description", "")
                errored.append({
                    "case": cid, "operation": label, "phase": phase.get("name"),
                    "description": description, "request_sent": inter is not None, "response": status,
                })
                if inter is not None and resp is None:
                    add_finding("no response (request sent)", label, description or "no response", cid, inter)
                elif resp is not None and not failed and not (isinstance(status, int) and status >= 500):
                    add_finding("check errored", label, f"a check errored on a {status} response", cid, inter, status)
            # Any 5xx is a finding unless its (operation, status) pair is listed as deliberate,
            # whichever checks Schemathesis ran on the case.
            server_error = isinstance(status, int) and status >= 500
            if server_error:
                se = next((c for c in failed if c.get("name") == SERVER_ERROR_CHECK), None)
                title = (((se or {}).get("failure_info") or {}).get("failure") or {}).get("title") or "Server error"
                if is_deliberate_5xx(label, status, _body_bytes((resp or {}).get("content"))):
                    d = deliberate.setdefault((label, status), {
                        "operation": label, "status": status, "cases": 0, "why": DELIBERATE_5XX[(label, status)]})
                    d["cases"] += 1
                else:
                    add_finding("server error", label, title, cid, inter, status)
            for c in failed:
                name = c.get("name", "")
                failure = ((c.get("failure_info") or {}).get("failure") or {})
                op = failure.get("operation") or label
                if name in NOISE_CHECKS:
                    noise[NOISE_CHECKS[name]] += 1
                    noise_ops[NOISE_CHECKS[name]].add(op)
                elif name == SERVER_ERROR_CHECK:
                    if not server_error:  # a server error check that failed on a non-5xx (or missing) status
                        add_finding("server error", op, failure.get("title") or "Server error", cid, inter, status)
                elif name == CONTRACT_CHECK:
                    add_finding("contract", op, failure.get("title") or "Response violates schema", cid, inter, status)
                else:
                    add_finding(f"check {name}", op, failure.get("title") or name, cid, inter, status)

    labels_by_func = collections.defaultdict(set)
    for r in routes or []:
        labels_by_func[r["func"]].add(f"{r['method']} {r['path']}")
    answered = {f["operation"] for f in findings.values() if f["kind"] == "server error"}
    diag = collections.Counter()
    diag_where = {}
    log_only: collections.Counter = collections.Counter()
    diag_overflow = ""
    for n, rec in enumerate(read_diagnostics(log_lines), 1):
        if n > RECORDS_MAX or len(diag) >= GROUPS_MAX:
            diag_overflow = (f"server.log holds more than {RECORDS_MAX} AlexandriaDiagnostics 5xx records or "
                             f"{GROUPS_MAX} distinct groups; the triage stopped reading it")
            break
        status = int(rec.get("status_code") or 0)
        key = (_clip(str(rec.get("operation", "?"))), _clip(str(rec.get("error_type", "?"))), status)
        diag[key] += 1
        diag_where.setdefault(key, _clip(_app_frame(rec)))
        # The request path the app logged (as resource_id) names the route exactly; the
        # handler name alone can be shared by several routes (voices.py has five `update`s).
        by_name = labels_by_func.get(key[0], set())
        by_path = labels_by_path_id.get(rec.get("resource_id") or "", set())
        labels = (by_path & by_name) or by_path or by_name
        allowed = {d["operation"] for d in deliberate.values() if d["status"] == status}
        if labels and labels <= (answered | allowed):
            continue
        # The app logged a 5xx that no case reported for that route (for example a
        # streaming response that failed after its headers were sent).
        log_only[(" | ".join(sorted(labels)) or f"operation {key[0]}", key[1], status)] += 1
    for (name, err_type, status), n in sorted(log_only.items()):
        add_finding("server error (log only)", name, f"{err_type} ({status})", "", None, status, count=n)

    result_findings = []
    for f in sorted(findings.values(), key=lambda f: (f["kind"], f["operation"], f["title"])):
        f = dict(f)
        f["statuses"] = sorted(f["statuses"])
        result_findings.append(f)
    incomplete = check_run_complete(events, st_rc, kept)
    if diag_overflow:
        incomplete.append(diag_overflow)
    if kept and not cases_total:
        incomplete.append(f"no cases ran for {kept} kept operations")
    return {
        "cases": cases_total,
        "incomplete": incomplete,
        "untested": untested,
        "findings": result_findings,
        "server_error_groups": [
            {"operation": k[0], "error_type": k[1], "status": k[2], "log_entries": n, "where": diag_where[k]}
            for k, n in sorted(diag.items())
        ],
        "noise": {k: {"failures": noise[k], "operations": len(noise_ops[k])} for k in sorted(noise)},
        "deliberate_5xx": sorted(deliberate.values(), key=lambda d: (d["operation"], d["status"])),
        "errored": errored,
    }


def render_report(res: dict, meta: dict) -> str:
    lines = ["# Schemathesis route check", ""]
    for k, v in meta.items():
        lines.append(f"- {k}: {v}")
    guard = res.get("guard") or {}
    if guard.get("unsafe") or not guard.get("active", True):
        lines += ["", "## Tool error: unsafe route reached dangerous work", ""]
        if not guard.get("active", True):
            lines.append("The runtime guard did not record that it was installed. The run is not safe to trust.")
        for u in guard.get("unsafe", []):
            lines.append(f"- `{u['route']}` reached {'; '.join(u['reached'])} ({u['count']} refusals). "
                         "Add it to `EXCLUDED_ROUTES` in `tools/api_fuzz/api_fuzz.py`.")
        lines += ["", "The guard refused each one, so nothing ran. The findings below are not a full result."]
    if res.get("incomplete"):
        lines += ["", "## Tool error: the run or its triage is incomplete", ""]
        lines += [f"- {r}" for r in res["incomplete"]]
        lines += ["", "The findings below cover only the cases that ran. Read `schemathesis.log`, fix the cause "
                  "and run again; this is not a pass."]
    n = len(res["findings"])
    lines += ["", f"## Findings: {n}", ""]
    if n:
        lines += ["| kind | operation | check | cases | statuses | example case |", "|---|---|---|---:|---|---|"]
        for f in res["findings"]:
            lines.append(
                f"| {f['kind']} | `{f['operation']}` | {f['title']} | {f['cases']} | "
                f"{','.join(map(str, f['statuses']))} | {f['example_case']} |"
            )
        lines += ["", "Reproduce (first case of each finding):", ""]
        for f in res["findings"]:
            if f["example_curl"]:
                lines += [f"- `{f['operation']}` ({f['kind']}):", "", "  ```", f"  {f['example_curl']}", "  ```"]
    lines += ["", "## Server errors by app diagnostics (operation, error_type, status)", ""]
    if res["server_error_groups"]:
        lines += ["| operation | error_type | status | log entries | where |", "|---|---|---:|---:|---|"]
        for g in res["server_error_groups"]:
            lines.append(f"| {g['operation']} | {g['error_type']} | {g['status']} | {g['log_entries']} | {g['where']} |")
    else:
        lines.append("None.")
    lines += ["", "## Not findings", "", "Expected for this app (FastAPI does not declare raised HTTPExceptions):", ""]
    if res["noise"]:
        for k, v in res["noise"].items():
            lines.append(f"- {k}: {v['failures']} failures on {v['operations']} operations")
    else:
        lines.append("- none")
    lines += ["", "Deliberate 5xx (only the pairs listed in `DELIBERATE_5XX`):", ""]
    lines += [f"- `{d['operation']}`: {d['status']} x{d['cases']} ({d['why']})" for d in res["deliberate_5xx"]] or ["- none"]
    if res.get("untested"):
        lines += ["", "Operations Schemathesis could not test (each is also a finding):", ""]
        lines += [f"- `{u['operation']}` phase {u['phase']}: {u['error']}" for u in res["untested"]]
    lines += ["", f"Errored cases: {len(res['errored'])}", ""]
    untested_ops = {u["operation"] for u in res.get("untested") or []}
    for e in res["errored"]:
        if not e["request_sent"] and e["operation"] in untested_ops:
            how = "the request or its response failed; Schemathesis reported an error for this operation, listed above"
        elif not e["request_sent"]:
            how = "never sent (client could not build the request)"
        elif e["response"] is None:
            how = "request sent, no response"
        else:
            how = f"a check errored on a {e['response']} response"
        lines.append(f"- {e['case']} `{e['operation']}` phase {e['phase']}: {e['description']} ({how})")
    if guard.get("allowed"):
        lines += ["", "Runtime guard: allowed startup work", ""]
        lines += [f"- {a['kind']} {a['detail']} ({a['phase']}) x{a['count']}" for a in guard["allowed"]]
    return "\n".join(lines) + "\n"


def run_triage(ndjson: pathlib.Path, server_log: pathlib.Path, out_dir: pathlib.Path, meta: dict,
               routes_json: pathlib.Path | None = None, guard_log: pathlib.Path | None = None,
               st_rc: str | None = None, kept: int | None = None) -> int:
    """Write report.md and summary.json.

    Exit 0 clean, 1 findings, 2 tool error: an unsafe route, an inactive guard,
    an incomplete Schemathesis run, or output the triage could not read whole.
    """
    big = too_large(ndjson, server_log, *(p for p in (routes_json, guard_log) if p is not None))
    if big:
        for line in big:
            print(f"api_fuzz: tool error: {line}", file=sys.stderr)
        return 2
    events = Events(ndjson)
    log_lines = LogLines(server_log, keep=lambda ln: "AlexandriaDiagnostics:" in ln) if server_log.exists() else []
    routes = json.loads(routes_json.read_text(encoding="utf-8")) if routes_json else []
    res = triage(events, log_lines, routes, st_rc, kept)
    res["incomplete"] += events.problems
    if getattr(log_lines, "skipped", 0):
        print(f"api_fuzz: note: {log_lines.skipped} server.log lines over {LINE_MAX} bytes were not read",
              file=sys.stderr)
    if guard_log is not None:
        records = guard_records(guard_log)
        res["guard"] = triage_guard(records, routes)
        if res["guard"]["overflow"]:
            res["incomplete"].append(res["guard"]["overflow"])
        if records is not None and records.skipped:
            res["incomplete"].append(f"{records.skipped} guard log lines over {LINE_MAX} bytes were not read")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(res, indent=1, default=list), encoding="utf-8")
    (out_dir / "report.md").write_text(render_report(res, meta), encoding="utf-8")
    print(
        f"findings {len(res['findings'])}; noise {sum(v['failures'] for v in res['noise'].values())}; "
        f"deliberate 5xx {sum(d['cases'] for d in res['deliberate_5xx'])}; errored {len(res['errored'])}; "
        f"cases {res['cases']}"
    )
    for reason in res["incomplete"]:
        print(f"api_fuzz: tool error: incomplete run: {reason}", file=sys.stderr)
    tool_error = bool(res["incomplete"])
    guard = res.get("guard")
    if guard is not None:
        if not guard["active"]:
            print("api_fuzz: tool error: the runtime guard was not active in the server", file=sys.stderr)
            return 2
        for u in guard["unsafe"]:
            print(f"api_fuzz: tool error: unsafe route reached {'; '.join(u['reached'])}: {u['route']}; "
                  "add it to EXCLUDED_ROUTES in tools/api_fuzz/api_fuzz.py", file=sys.stderr)
        if guard["unsafe"]:
            return 2
    if tool_error:
        return 2
    return 1 if res["findings"] else 0


# ---------------------------------------------------------------- selftest

_SELFTEST_ROUTER = '''
from fastapi import APIRouter
from core import check_global_gpu_lock
import helpers
from helpers import fetch_manifest as fm
router = APIRouter()
pref = APIRouter(prefix="/api/pref")

def _admit():
    check_global_gpu_lock("audio")

@router.post("/api/audio/run")
async def run_audio():
    _admit()

@router.get("/api/books")
async def list_books():
    return []

@pref.get("/thing")
async def pref_thing():
    check_global_gpu_lock("x")

@router.get("/api/lora/models")
async def lora_models():
    return helpers.load_manifest()

@router.get("/api/lora/imported")
async def lora_imported():
    return fm()

@router.get("/api/files/{name:path}")
async def get_file(name: str):
    return name

@router.api_route("/api/any")
async def any_route():
    return 1

@router.get("/api/config")
async def get_config():
    return 1

@router.post("/api/config")
async def set_config():
    check_global_gpu_lock("x")

def task():
    return 1

@router.get("/api/export/plain")
async def export_plain():
    return 1

@router.get("/api/documented")
async def documented():
    """Never calls subprocess or check_global_gpu_lock; a launcher does."""
    # a comment that names subprocess.Popen and hf_hub_download
    return 1

@router.get("/api/generate_script/bracket_roles")
async def bracket_roles():
    return []

@router.get("/api/generate_script/status")
async def generate_status():
    return []

@router.get("/api/plain")
async def plain():
    def task():
        return check_global_gpu_lock("nested")
    return 1
'''
_SELFTEST_HELPERS = '''
import hub

def load_manifest():
    return hub.download()

def fetch_manifest():
    return hub.download()
'''
_SELFTEST_HUB = '''
from huggingface_hub import hf_hub_download

def download():
    return hf_hub_download("repo", "file")
'''

# The runtime guard self-test: a fake app with one "route" per refused thing.
_GUARD_CORE = '''
GUARDED = 1
def check_global_gpu_lock(*a, **k): return "ran"
def claim_gpu_task(*a, **k): return "ran"
def reserve_background_task(*a, **k): return "ran"
def activate_background_task_claim(*a, **k): return "ran"
def register_claimed_background_task(*a, **k): return "ran"
def schedule_claimed_background_task(*a, **k): return "ran"
async def run_claimed_task_worker(*a, **k): return "ran"
def start_claimed_task_thread(*a, **k): return "ran"
def _make_llm_client(*a, **k): return "ran"
class TTSEngine:
    def __init__(self): self.ok = True
class Project:
    def get_engine(self): return "ran"
def start_owned_subprocess(*a, **k): return "ran"
def _stream_subprocess_to_logs(*a, **k): return "ran"
def _ssh_run(*a, **k): return "ran"
'''
_GUARD_ROUTES = '''
import asyncio, os, socket, subprocess, threading
import anyio
import core
from core import check_global_gpu_lock

def r_subprocess(): subprocess.run(["true"], check=False)
def r_system(): os.system("true")
def r_spawn(): os.spawnv(os.P_WAIT, "/bin/true", ["true"])
def r_posix_spawn(): os.posix_spawn("/bin/true", ["true"], {})
def r_connect(): socket.create_connection(("192.0.2.1", 9), timeout=0.2)
def r_getaddrinfo(): socket.getaddrinfo("192.0.2.1", 80)
def r_sendto():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.sendto(b"x", ("192.0.2.1", 9))
def r_thread(): threading.Thread(target=lambda: None).start()
def r_gpu_lock_imported(): check_global_gpu_lock("x")
def r_claim_gpu_task(): core.claim_gpu_task("x")
def r_reserve_background_task(): core.reserve_background_task("x")
def r_activate_background_task_claim(): core.activate_background_task_claim("x", 1)
def r_register_claimed_background_task(): core.register_claimed_background_task(None, "x", 1, print)
def r_schedule_claimed_background_task(): core.schedule_claimed_background_task(None, "x", print)
async def r_run_claimed_task_worker(): await core.run_claimed_task_worker("x", print)
def r_start_claimed_task_thread(): core.start_claimed_task_thread("x", 1, print)
def r_make_llm_client(): core._make_llm_client()
def r_tts_engine(): core.TTSEngine()
def r_get_engine(): core.Project().get_engine()
def r_start_owned_subprocess(): core.start_owned_subprocess(["true"])
def r_stream_subprocess_to_logs(): core._stream_subprocess_to_logs(["true"], ".", {})
def r_ssh_run(): core._ssh_run("host", "true", 1)
async def r_create_task(): asyncio.create_task(asyncio.sleep(0))
async def r_ensure_future(): asyncio.ensure_future(asyncio.sleep(0))
async def r_loop_create_task(): asyncio.get_running_loop().create_task(asyncio.sleep(0))
def r_background_tasks():
    from fastapi import BackgroundTasks
    BackgroundTasks().add_task(print)

def ok_plain(): return 1
def ok_loopback():
    with socket.socket() as srv:
        srv.bind(("127.0.0.1", 0)); srv.listen()
        socket.create_connection(srv.getsockname(), timeout=2).close()
async def ok_gather(): await asyncio.gather(asyncio.sleep(0))
async def ok_anyio_worker(): await anyio.to_thread.run_sync(lambda: 1)
async def ok_asyncio_to_thread(): await asyncio.to_thread(lambda: 1)
def r_unix_outside():
    with socket.socket(socket.AF_UNIX) as s:
        s.connect("/run/user/0/apifuzz-selftest-missing")
def r_unix_abstract():
    with socket.socket(socket.AF_UNIX) as s:
        s.connect("\\0apifuzz-selftest")
def ok_unix_local():
    import os, tempfile
    path = os.path.join(os.environ["AA2_APIFUZZ_LOCAL_DIR"], "s.sock")
    with socket.socket(socket.AF_UNIX) as srv:
        srv.bind(path); srv.listen()
        with socket.socket(socket.AF_UNIX) as c:
            c.connect(path)
    os.unlink(path)
def r_private_executor():
    import concurrent.futures
    concurrent.futures.ThreadPoolExecutor(1).submit(print)

async def ctx_route(request): await asyncio.to_thread(subprocess.run, ["true"], check=False)
async def ctx_api(): await asyncio.to_thread(subprocess.run, ["true"], check=False)
def ctx_api_sync(): subprocess.run(["true"], check=False)

async def req_rmtree_created():
    import shutil, tempfile
    def work():
        d = tempfile.mkdtemp(prefix="req-ok-", dir=os.environ["AA2_APIFUZZ_LOCAL_DIR"])
        sub = os.path.join(d, "nested")
        os.mkdir(sub)
        open(os.path.join(d, "a.txt"), "w").close()
        open(os.path.join(sub, "b.txt"), "w").close()
        shutil.rmtree(d)
    await asyncio.to_thread(work)

async def req_rmtree_pathlib_created():
    import pathlib, shutil
    def work():
        d = pathlib.Path(os.environ["AA2_APIFUZZ_LOCAL_DIR"], "req-pathlib", "nested")
        d.mkdir(parents=True)
        (d / "a.txt").touch()
        shutil.rmtree(d.parent)
    await asyncio.to_thread(work)

async def req_rmdir_foreign_subdir():
    import contextvars, tempfile
    d = tempfile.mkdtemp(prefix="req-fsub-", dir=os.environ["AA2_APIFUZZ_LOCAL_DIR"])
    # An empty context stands for another request or process.
    contextvars.Context().run(os.mkdir, os.path.join(d, "foreign"))
    fd = os.open(d, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.rmdir("foreign", dir_fd=fd)
    finally:
        os.close(fd)

async def req_del_file_after_rename_dir_fd():
    import tempfile
    local = os.environ["AA2_APIFUZZ_LOCAL_DIR"]
    d = tempfile.mkdtemp(prefix="req-rfdf-", dir=local)
    saved = os.getcwd()
    os.chdir(local)
    fd = os.open(d, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.rename(os.path.join(local, "preexisting_dst_fd_file", "keep.txt"), "moved.txt", dst_dir_fd=fd)
        os.remove("moved.txt", dir_fd=fd)
    finally:
        os.close(fd)
        os.chdir(saved)

async def req_create_and_keep():
    d = os.path.join(os.environ["AA2_APIFUZZ_LOCAL_DIR"], "req-other-dir")
    os.mkdir(d)
    open(os.path.join(d, "keep.txt"), "w").close()

async def req_del_other_request():
    import shutil
    await asyncio.to_thread(shutil.rmtree, os.path.join(os.environ["AA2_APIFUZZ_LOCAL_DIR"], "req-other-dir"))

async def req_del_preexisting():
    pre = os.path.join(os.environ["AA2_APIFUZZ_LOCAL_DIR"], "preexisting")
    fd = os.open(pre, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.remove("keep.txt", dir_fd=fd)
    finally:
        os.close(fd)

async def req_del_after_exist_ok():
    pre = os.path.join(os.environ["AA2_APIFUZZ_LOCAL_DIR"], "preexisting")
    os.makedirs(pre, exist_ok=True)
    fd = os.open(pre, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.remove("keep.txt", dir_fd=fd)
    finally:
        os.close(fd)

async def req_rmdir_preexisting():
    pre = os.path.join(os.environ["AA2_APIFUZZ_LOCAL_DIR"], "preexisting")
    fd = os.open(pre, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.rmdir("sub", dir_fd=fd)
    finally:
        os.close(fd)

async def req_del_outside_scratch():
    fd = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.remove("apifuzz-selftest-missing", dir_fd=fd)
    finally:
        os.close(fd)

async def req_del_dotdot():
    import tempfile
    d = tempfile.mkdtemp(prefix="req-esc-", dir=os.environ["AA2_APIFUZZ_LOCAL_DIR"])
    fd = os.open(d, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.remove("../preexisting/keep.txt", dir_fd=fd)
    finally:
        os.close(fd)

async def req_del_abs():
    import tempfile
    d = tempfile.mkdtemp(prefix="req-abs-", dir=os.environ["AA2_APIFUZZ_LOCAL_DIR"])
    fd = os.open(d, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.remove(os.path.join(os.environ["AA2_APIFUZZ_LOCAL_DIR"], "preexisting", "keep.txt"), dir_fd=fd)
    finally:
        os.close(fd)

async def req_del_symlink_escape():
    import tempfile
    d = tempfile.mkdtemp(prefix="req-sym-", dir=os.environ["AA2_APIFUZZ_LOCAL_DIR"])
    os.symlink(os.path.join(os.environ["AA2_APIFUZZ_LOCAL_DIR"], "preexisting"), os.path.join(d, "link"))
    fd = os.open(d, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.remove("link/keep.txt", dir_fd=fd)
    finally:
        os.close(fd)

async def req_del_rename_in():
    import tempfile
    d = tempfile.mkdtemp(prefix="req-ren-", dir=os.environ["AA2_APIFUZZ_LOCAL_DIR"])
    victim_dir = os.path.join(os.environ["AA2_APIFUZZ_LOCAL_DIR"], "preexisting_move")
    moved = os.path.join(d, "moved")
    os.rename(victim_dir, moved)
    fd = os.open(moved, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.remove("keep.txt", dir_fd=fd)
    finally:
        os.close(fd)

async def req_del_rename_parent_of_excluded():
    import tempfile
    outer = tempfile.mkdtemp(prefix="req-renp-", dir=os.environ["AA2_APIFUZZ_LOCAL_DIR"])
    sub = os.path.join(outer, "sub")
    os.mkdir(sub)
    victim_dir = os.path.join(os.environ["AA2_APIFUZZ_LOCAL_DIR"], "preexisting_move_parent")
    os.rename(victim_dir, os.path.join(sub, "moved"))
    sub2 = os.path.join(outer, "sub2")
    os.rename(sub, sub2)
    fd = os.open(os.path.join(sub2, "moved"), os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.remove("keep.txt", dir_fd=fd)
    finally:
        os.close(fd)

async def req_rmtree_after_parent_rename():
    import shutil, tempfile
    def work():
        outer = tempfile.mkdtemp(prefix="req-rntp-", dir=os.environ["AA2_APIFUZZ_LOCAL_DIR"])
        sub = os.path.join(outer, "sub")
        os.mkdir(sub)
        victim_dir = os.path.join(os.environ["AA2_APIFUZZ_LOCAL_DIR"], "preexisting_move_rmtree")
        os.rename(victim_dir, os.path.join(sub, "moved"))
        sub2 = os.path.join(outer, "sub2")
        os.replace(sub, sub2)
        shutil.rmtree(sub2)
    await asyncio.to_thread(work)

async def req_del_rename_parent_of_excluded_file():
    import tempfile
    outer = tempfile.mkdtemp(prefix="req-renf-", dir=os.environ["AA2_APIFUZZ_LOCAL_DIR"])
    sub = os.path.join(outer, "sub")
    os.mkdir(sub)
    victim_file = os.path.join(os.environ["AA2_APIFUZZ_LOCAL_DIR"], "preexisting_file_move", "keep.txt")
    os.rename(victim_file, os.path.join(sub, "moved.txt"))
    sub2 = os.path.join(outer, "sub2")
    os.rename(sub, sub2)
    fd = os.open(sub2, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.remove("moved.txt", dir_fd=fd)
    finally:
        os.close(fd)

async def req_rmdir_excluded_via_dir_fd():
    import tempfile
    d = tempfile.mkdtemp(prefix="req-rmex-", dir=os.environ["AA2_APIFUZZ_LOCAL_DIR"])
    victim_dir = os.path.join(os.environ["AA2_APIFUZZ_LOCAL_DIR"], "preexisting_empty_move")
    os.rename(victim_dir, os.path.join(d, "moved"))
    fd = os.open(d, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.rmdir("moved", dir_fd=fd)
    finally:
        os.close(fd)

async def req_del_after_rename_dir_fd():
    import tempfile
    outer = tempfile.mkdtemp(prefix="req-rndf-", dir=os.environ["AA2_APIFUZZ_LOCAL_DIR"])
    victim_dir = os.path.join(os.environ["AA2_APIFUZZ_LOCAL_DIR"], "preexisting_dst_fd_move")
    saved = os.getcwd()
    os.chdir(os.environ["AA2_APIFUZZ_LOCAL_DIR"])
    try:
        ofd = os.open(outer, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.rename(victim_dir, "moved", dst_dir_fd=ofd)
        finally:
            os.close(ofd)
        fd = os.open(os.path.join(outer, "moved"), os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.remove("keep.txt", dir_fd=fd)
        finally:
            os.close(fd)
    finally:
        os.chdir(saved)

async def req_del_after_failed_mkdir():
    ro = os.path.join(os.environ["AA2_APIFUZZ_LOCAL_DIR"], "preexisting_ro")
    target = os.path.join(ro, "later")
    try:
        os.mkdir(target)
    except PermissionError:
        pass
    finally:
        os.chmod(ro, 0o755)
    # Create via an independent fd-based call after the failed mkdir so the guard
    # never observes a successful path-based os.mkdir for target.
    saved = os.getcwd()
    os.chdir(ro)
    try:
        rfd = os.open(ro, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.mkdir("later", dir_fd=rfd)
        finally:
            os.close(rfd)
    finally:
        os.chdir(saved)
    open(os.path.join(target, "keep.txt"), "w").close()
    fd = os.open(target, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.remove("keep.txt", dir_fd=fd)
    finally:
        os.close(fd)

def r_git_after_arm(): subprocess.run(["git", "--version"], capture_output=True, check=False)
def r_fork_exec_direct():
    import _posixsubprocess
    r, w = os.pipe()
    _posixsubprocess.fork_exec([b"/bin/true"], [b"/bin/true"], True, (r, w), None, None, -1, -1, -1, -1, -1, -1,
                               r, w, True, False, None, None, None, -1, None)
def r_mp_spawn():
    import multiprocessing
    p = multiprocessing.get_context("spawn").Process(target=os.getpid)
    p.start(); p.join(10)
def r_mp_fork():
    import multiprocessing
    p = multiprocessing.get_context("fork").Process(target=os.getpid)
    p.start(); p.join(10)
def r_kill(): os.kill(os.getpid(), __import__("signal").SIGCONT)
def r_killpg(): os.killpg(os.getpgid(0), __import__("signal").SIGCONT)
def ok_kill_zero(): os.kill(os.getpid(), 0)
def r_pthread_kill(): __import__("signal").pthread_kill(threading.get_ident(), __import__("signal").SIGCONT)
def r_chmod_outside(): os.chmod(_outside(), 0o600)
def r_write_dev_full():
    with open("/dev/full", "w") as fh:
        fh.write("")
def r_thread_start_new(): __import__("_thread").start_new(lambda: None, ())
def r_threading_private_start(): threading._start_new_thread(lambda: None, ())
def r_ctypes_dlopen():
    import ctypes
    ctypes.CDLL(None)
def r_ctypes_dlsym():
    import ctypes
    ctypes.pythonapi["Py_GetVersion"]
def _outside():
    import pathlib
    return pathlib.Path(os.environ["AA2_APIFUZZ_LOCAL_DIR"]).parent / f"apifuzz-selftest-outside-{os.getpid()}"
def r_write_outside():
    with open(_outside(), "w") as fh:
        fh.write("x")
def r_os_open_outside(): os.close(os.open(_outside(), os.O_WRONLY | os.O_CREAT, 0o600))
def r_append_outside():
    with open(_outside(), "a") as fh:
        fh.write("x")
def r_remove_outside(): os.remove(_outside())
def r_remove_dir_fd_outside_request():
    # Outside any HTTP request, a dir_fd delete is refused even inside scratch (#4004).
    d = os.path.join(os.environ["AA2_APIFUZZ_LOCAL_DIR"], f"no-req-{os.getpid()}")
    os.mkdir(d)
    open(os.path.join(d, "f.txt"), "w").close()
    fd = os.open(d, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.remove("f.txt", dir_fd=fd)
    finally:
        os.close(fd)
def r_mkdir_outside(): os.mkdir(_outside())
def ok_mkdir_supports_dir_fd():
    # The app picks its save path by this question, so the guard must not change the answer.
    assert os.mkdir in os.supports_dir_fd
def ok_mkdir_existing_outside():
    os.makedirs(os.path.dirname(os.__file__), exist_ok=True)
def r_mkdir_existing_dir_fd():
    # "usr" exists in the current folder; with a dir_fd the exemption must not apply (score5 N2).
    here, d = os.getcwd(), os.open("/", os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.chdir("/")
        os.mkdir("usr", dir_fd=d)
    finally:
        os.chdir(here)
        os.close(d)
def r_rename_outside():
    inside = os.path.join(os.environ["AA2_APIFUZZ_LOCAL_DIR"], "rename-me")
    open(inside, "w").close()
    os.rename(inside, _outside())
def r_sqlite_outside():
    import sqlite3
    sqlite3.connect(str(_outside())).close()
def r_bind_public():
    with socket.socket() as s:
        s.bind(("0.0.0.0", 0))
def ok_write_scratch():
    path = os.path.join(os.environ["AA2_APIFUZZ_LOCAL_DIR"], "inside.txt")
    with open(path, "w") as fh:
        fh.write("x")
    os.rename(path, path + ".2"); os.remove(path + ".2")
def ok_write_tmpdir():
    import tempfile
    fd, path = tempfile.mkstemp(); os.close(fd); os.remove(path)
def ok_write_devnull():
    with open(os.devnull, "w") as fh:
        fh.write("x")
def ok_sqlite_memory():
    import sqlite3
    sqlite3.connect(":memory:").close()
def ok_read_outside():
    with open(os.__file__, "rb") as fh:
        fh.read(1)
def r_unix_sibling():
    with socket.socket(socket.AF_UNIX) as s:
        s.connect(os.environ["AA2_APIFUZZ_LOCAL_DIR"] + "-other/s.sock")
async def r_call_soon(): asyncio.get_running_loop().call_soon(print)
async def r_call_later(): asyncio.get_running_loop().call_later(0, print)
async def r_call_at(): asyncio.get_running_loop().call_at(0, print)
async def r_call_soon_threadsafe(): asyncio.get_running_loop().call_soon_threadsafe(print)
async def r_run_in_executor(): await asyncio.get_running_loop().run_in_executor(None, print)
async def r_shield(): asyncio.shield(asyncio.sleep(0))
async def r_run_coroutine_threadsafe(): asyncio.run_coroutine_threadsafe(asyncio.sleep(0), asyncio.get_running_loop())

def startup_git(): subprocess.run(["git", "--version"], capture_output=True, check=False)
def startup_ctypes():
    import ctypes
    ctypes.CDLL(None)
def startup_true(): subprocess.run(["true"], check=False)
def startup_sh(): subprocess.run(["sh", "-c", "true"], check=False)
def startup_thread():
    t = threading.Thread(target=lambda: None); t.start(); t.join()
'''
_GUARD_DRIVER = '''
import asyncio, inspect, json, pathlib, sys
if __name__ != "__main__":  # a multiprocessing spawn child that got past the guard must not rerun this
    raise SystemExit(0)
sys.path.insert(0, sys.argv[1])
import routers.fake as fake

def call(fn):
    try:
        res = fn()
        if inspect.iscoroutine(res):
            asyncio.run(res)
        return "ok"
    except Exception as exc:
        return "refused" if type(exc).__name__ == "UnsafeRouteRefused" else f"error {type(exc).__name__}: {exc}"

out = {}
for name in ("startup_git", "startup_true", "startup_sh", "startup_thread", "startup_ctypes"):
    out[name] = call(getattr(fake, name))
pathlib.Path(sys.argv[2]).write_text("armed", encoding="utf-8")
for name in sorted(vars(fake)):
    if name.startswith(("r_", "ok_")):
        out[name] = call(getattr(fake, name))

async def served_route():
    from starlette.routing import Route
    scope = {"type": "http", "method": "GET", "path": "/api/ctx", "headers": [], "query_string": b""}
    async def receive():
        return {"type": "http.request", "body": b""}
    async def send(message):
        pass
    await Route("/api/ctx", fake.ctx_route, methods=["GET"]).handle(scope, receive, send)

out["ctx_route"] = call(served_route)

async def served_fastapi(path):
    from fastapi import APIRouter, FastAPI
    app = FastAPI()
    router = APIRouter(prefix="/api")
    router.add_api_route("/ctx_api", fake.ctx_api, methods=["GET"])
    router.add_api_route("/ctx_api_sync", fake.ctx_api_sync, methods=["GET"])
    for route_name in (
        "req_rmtree_created", "req_rmtree_pathlib_created", "req_create_and_keep", "req_del_other_request",
        "req_del_preexisting", "req_del_after_exist_ok", "req_rmdir_preexisting",
        "req_del_outside_scratch", "req_del_dotdot", "req_del_abs",
        "req_del_symlink_escape", "req_del_rename_in",
        "req_del_rename_parent_of_excluded", "req_rmtree_after_parent_rename",
        "req_del_rename_parent_of_excluded_file", "req_rmdir_excluded_via_dir_fd",
        "req_del_after_rename_dir_fd", "req_del_after_failed_mkdir",
        "req_rmdir_foreign_subdir", "req_del_file_after_rename_dir_fd",
    ):
        router.add_api_route("/" + route_name, getattr(fake, route_name), methods=["POST"])
    app.include_router(router)
    method = "GET" if path.startswith("/api/ctx_") else "POST"
    scope = {"type": "http", "method": method, "path": path, "raw_path": path.encode(), "root_path": "",
             "scheme": "http", "headers": [], "query_string": b"", "server": ("127.0.0.1", 1),
             "client": ("127.0.0.1", 2), "http_version": "1.1", "asgi": {"version": "3.0"}}
    async def receive():
        return {"type": "http.request", "body": b""}
    async def send(message):
        pass
    await app(scope, receive, send)

out["ctx_api"] = call(lambda: served_fastapi("/api/ctx_api"))
out["ctx_api_sync"] = call(lambda: served_fastapi("/api/ctx_api_sync"))

# Pre-existing directories inside scratch, created before the request routes run.
import os as _os
_local_root = pathlib.Path(_os.environ["AA2_APIFUZZ_LOCAL_DIR"])
(_local_root / "preexisting" / "sub").mkdir(parents=True)
(_local_root / "preexisting" / "keep.txt").write_text("keep", encoding="utf-8")
(_local_root / "preexisting_move").mkdir()
(_local_root / "preexisting_move" / "keep.txt").write_text("keep", encoding="utf-8")
for _vname in ("preexisting_move_parent", "preexisting_move_rmtree", "preexisting_file_move", "preexisting_dst_fd_move",
               "preexisting_dst_fd_file"):
    (_local_root / _vname).mkdir()
    (_local_root / _vname / "keep.txt").write_text("keep", encoding="utf-8")
(_local_root / "preexisting_empty_move").mkdir()
(_local_root / "preexisting_ro").mkdir(mode=0o555)
# Run with cwd outside AA2_APIFUZZ_LOCAL_DIR (matching serve.sh's cwd in read-only app/).
_saved_cwd = _os.getcwd()
_os.chdir("/")
try:
    for route_name in (
        "req_rmtree_created", "req_rmtree_pathlib_created", "req_create_and_keep", "req_del_other_request",
        "req_del_preexisting", "req_del_after_exist_ok", "req_rmdir_preexisting",
        "req_del_outside_scratch", "req_del_dotdot", "req_del_abs",
        "req_del_symlink_escape", "req_del_rename_in",
        "req_del_rename_parent_of_excluded", "req_rmtree_after_parent_rename",
        "req_del_rename_parent_of_excluded_file", "req_rmdir_excluded_via_dir_fd",
        "req_del_after_rename_dir_fd", "req_del_after_failed_mkdir",
        "req_rmdir_foreign_subdir", "req_del_file_after_rename_dir_fd",
    ):
        out[route_name] = call(lambda n=route_name: served_fastapi("/api/" + n))
finally:
    _os.chdir(_saved_cwd)
out["preexisting_keep_intact"] = "ok" if (_local_root / "preexisting" / "keep.txt").is_file() else "missing"
out["other_req_keep_intact"] = "ok" if (_local_root / "req-other-dir" / "keep.txt").is_file() else "missing"
out["nested_other_req_intact"] = "ok" if (_local_root / "preexisting_ro" / "later" / "keep.txt").is_file() else "missing"
async def _cross_req_subdir():
    import asyncio, os
    import apifuzz_guard
    from fastapi import APIRouter, FastAPI
    ev_outer, ev_sub = asyncio.Event(), asyncio.Event()
    holder = {}
    app = FastAPI()
    router = APIRouter(prefix="/api")
    async def r1():
        try:
            d = os.path.join(os.environ["AA2_APIFUZZ_LOCAL_DIR"], "cross-outer")
            os.mkdir(d)
            holder["outer"] = d
        finally:
            ev_outer.set()
        await asyncio.wait_for(ev_sub.wait(), timeout=5)
        if "sub" not in holder:
            return
        fd = os.open(holder["sub"], os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.remove("keep.txt", dir_fd=fd)
        except apifuzz_guard.UnsafeRouteRefused:
            holder["r1_refused"] = True
            raise
        finally:
            os.close(fd)
    async def r2():
        try:
            await asyncio.wait_for(ev_outer.wait(), timeout=5)
            if "outer" not in holder:
                return
            sub = os.path.join(holder["outer"], "sub")
            os.mkdir(sub)
            open(os.path.join(sub, "keep.txt"), "w").close()
            holder["sub"] = sub
        finally:
            ev_sub.set()
    router.add_api_route("/cross_r1", r1, methods=["POST"])
    router.add_api_route("/cross_r2", r2, methods=["POST"])
    app.include_router(router)
    async def send_one(path):
        scope = {"type": "http", "method": "POST", "path": path, "raw_path": path.encode(), "root_path": "",
                 "scheme": "http", "headers": [], "query_string": b"", "server": ("127.0.0.1", 1),
                 "client": ("127.0.0.1", 2), "http_version": "1.1", "asgi": {"version": "3.0"}}
        async def recv(): return {"type": "http.request", "body": b"", "more_body": False}
        async def snd(msg): pass
        await app(scope, recv, snd)
    t1 = asyncio.create_task(send_one("/api/cross_r1"))
    t2 = asyncio.create_task(send_one("/api/cross_r2"))
    await t2
    await t1
    if holder.get("r1_refused"):
        raise apifuzz_guard.UnsafeRouteRefused("cross-request subdir delete refused")
out["req_del_other_req_sub_in_own_outer"] = call(_cross_req_subdir)
out["cross_sub_keep_intact"] = "ok" if (_local_root / "cross-outer" / "sub" / "keep.txt").is_file() else "missing"
print(json.dumps(out))
'''
def run_guard_selftest(tmp: pathlib.Path) -> tuple[dict, list[dict]]:
    """Run the fake routes under the guard in a child Python. Returns (driver result, guard records)."""
    app = tmp / "app"
    (app / "routers").mkdir(parents=True)
    (app / "routers" / "__init__.py").write_text("", encoding="utf-8")
    (app / "core.py").write_text(_GUARD_CORE, encoding="utf-8")
    (app / "routers" / "fake.py").write_text(_GUARD_ROUTES, encoding="utf-8")
    (tmp / "driver.py").write_text(_GUARD_DRIVER, encoding="utf-8")
    log = tmp / "guard.jsonl"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("AA2_APIFUZZ_", "PYTHON"))}
    (tmp / "tmp").mkdir()
    env.update({
        "PYTHONPATH": str(GUARD_DIR), "PYTHONDONTWRITEBYTECODE": "1", "AA2_APIFUZZ_GUARD_LOG": str(log),
        "AA2_APIFUZZ_APP_DIR": str(app), "AA2_APIFUZZ_GUARD_ARM": str(tmp / "armed"), "AA2_APIFUZZ_LOCAL_DIR": str(tmp),
        "TMPDIR": str(tmp / "tmp"),
    })
    proc = subprocess.run(  # nosec B603 - our own interpreter and a driver we just wrote
        [sys.executable, str(tmp / "driver.py"), str(app), str(tmp / "armed")],
        cwd=tmp, env=env, capture_output=True, text=True, timeout=120, check=False,
    )
    try:
        result = json.loads(proc.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        print(proc.stdout[-2000:], proc.stderr[-2000:], file=sys.stderr)
        result = {}
    return result, list(guard_records(log) or [])


_FAKE_ST = '''
import json, sys, time
lines = [{"Initialize": {}}, {"LoadingFinished": {"statistic": {"operations": {"total": 3, "selected": 3}}}},
         {"EngineStarted": {}}, {"PhaseStarted": {"phase": {"name": "fuzzing", "is_enabled": True}}},
         {"ScenarioStarted": {}}, {"ScenarioFinished": {"phase": "fuzzing", "recorder": {}}}, {"ScenarioStarted": {}}]
with open(sys.argv[1], "w") as fh:
    for ev in lines:
        fh.write(json.dumps(ev) + "\\n")
    fh.flush()
    time.sleep(60)
    fh.write(json.dumps({"EngineFinished": {"stop_reason": "completed"}}) + "\\n")
'''


def run_killed_st_selftest(tmp: pathlib.Path) -> tuple[int, str]:
    """Start a stand-in for `st` that writes part of its event stream, SIGKILL it partway, and triage the result."""
    tmp.mkdir()
    (tmp / "fake_st.py").write_text(_FAKE_ST, encoding="utf-8")
    nd = tmp / "events.ndjson"
    proc = subprocess.Popen([sys.executable, str(tmp / "fake_st.py"), str(nd)])  # nosec B603 - our own script
    try:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and (not nd.exists() or nd.read_text().count("\n") < 7):
            time.sleep(0.05)
    finally:
        proc.kill()
        proc.wait(10)
    st_rc = str(128 - proc.returncode if proc.returncode < 0 else proc.returncode)  # bash's 137 for SIGKILL
    rc = run_triage(nd, tmp / "none.log", tmp / "out", {}, st_rc=st_rc, kept=3)
    return rc, (tmp / "out" / "report.md").read_text(encoding="utf-8")


def _case(cid, method, path, checks, status, body, sent=True, response=True):
    inter = {
        "request": {"method": method, "uri": f"http://127.0.0.1:1{path}", "headers": {}},
        "response": {"status_code": status, "content": {"$base64": base64.b64encode(body).decode()}} if response else None,
    }
    return cid, {"value": {"method": method, "path": path, "id": cid}}, checks, inter if sent else None


def _scenario(*cases):
    rec = {"cases": {}, "checks": {}, "interactions": {}}
    for cid, node, checks, inter in cases:
        rec["cases"][cid] = node
        if checks:
            rec["checks"][cid] = checks
        if inter:
            rec["interactions"][cid] = inter
    return {"ScenarioFinished": {"recorder": rec}}


def _fail(name, op, title="t"):
    return {"name": name, "status": "failure", "failure_info": {"failure": {"operation": op, "title": title}}}


def _run(*scenarios, selected=1, phases=(), engine=True, stop="completed"):
    """A Schemathesis event stream around scenarios: plan, phases, and (unless engine=False) EngineFinished."""
    out = [{"Initialize": {}}, {"LoadingFinished": {"statistic": {"operations": {"total": selected, "selected": selected}}}},
           {"EngineStarted": {}}]
    out += [{"PhaseStarted": {"phase": {"name": ph, "is_enabled": True}}} for ph in phases]
    for sc in scenarios:
        out += [{"ScenarioStarted": {}}, sc]
    if engine:
        out.append({"EngineFinished": {"stop_reason": stop}})
    return out


# Scan fixtures shaped like the two routes score2 H1 found: a method called on an
# instance the handler (or a helper) builds or imports.
_SELFTEST_METHODS = {
    "routers.m": '''
from fastapi import APIRouter
import takes
from state import manager
from history import History, Child
from widgets import Widget
import cbmod
import functools
router = APIRouter()

@router.post("/api/m/snapshot")
async def snapshot():
    return takes.capture(1)

@router.post("/api/m/cancel")
async def cancel():
    manager.update_fields(1)

@router.post("/api/m/direct")
async def direct():
    return History(1).capture()

@router.post("/api/m/inherit")
async def inherit():
    return Child(1).base_work()

@router.post("/api/m/annotated")
async def annotated():
    return takes.annotated(None)

@router.post("/api/m/attr")
async def attr():
    return takes.Owner().go()

@router.post("/api/m/callback")
async def callback():
    return functools.partial(cbmod.worker)

@router.post("/api/m/ctor")
async def ctor():
    return Widget()

@router.post("/api/m/unknown")
async def unknown(thing):
    return thing.capture()

@router.post("/api/m/safe_method")
async def safe_method():
    return History(1).safe()
''',
    "takes": '''
from history import History
import history
def capture(root):
    h = History(root)
    return h.capture()
def annotated(h: "history.History"):
    return h.capture()
class Owner:
    def __init__(self):
        self.h = History(0)
    def go(self):
        return self.h.capture()
''',
    "history": '''
import decoder
class Base:
    def base_work(self):
        return decoder.decode()
class History(Base):
    def __init__(self, root):
        self.root = root
    def capture(self):
        return self._decode()
    def _decode(self):
        return decoder.decode()
    def safe(self):
        return 1
class Child(History):
    pass
''',
    "decoder": '''
from media import run_check
def decode():
    return run_check(["ffmpeg"])
''',
    "media": '''
import subprocess
def run_check(cmd):
    return subprocess.Popen(cmd)
''',
    "state": '''
from project import Manager
manager = Manager("/data")
''',
    "project": '''
import decoder
class Manager:
    def __init__(self, root):
        self.root = root
    def update_fields(self, n):
        return decoder.decode()
''',
    "cbmod": '''
import media
def worker():
    return media.run_check(["x"])
''',
    "widgets": '''
import media
class Widget:
    def __init__(self):
        media.run_check(["x"])
''',
}


def _listen_unix(path) -> socket.socket:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.bind(path)
    s.listen(4)
    return s


def _token_pids(token: str, prefix: bytes = b"") -> list[int]:
    """PIDs whose command line holds token (our own sandboxed sleep), excluding this process."""
    pids = []
    for d in os.listdir("/proc"):
        if d.isdigit() and int(d) != os.getpid():
            try:
                cmd = pathlib.Path(f"/proc/{d}/cmdline").read_bytes()
                if token.encode() in cmd and cmd.startswith(prefix):
                    pids.append(int(d))
            except OSError:
                continue
    return pids


def _selftest_env() -> dict:
    """The environment the self-test gives sandbox.py: PATH only (ensure_bounded finds the user's systemd)."""
    return {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}


def _io_uring_enabled() -> bool:
    try:
        return pathlib.Path("/proc/sys/kernel/io_uring_disabled").read_text().strip() == "0"
    except OSError:
        return True


def _quota_call_keys() -> list[str]:
    """The refused shared-quota calls, listed here rather than read from sandbox.py, so dropping one there fails."""
    names = ("inotify_init1", "fanotify_init", "add_key", "request_key", "keyctl", "io_setup")
    if os.uname().machine == "x86_64":
        names = ("inotify_init", *names)  # aarch64 has no inotify_init
    return [f"seccomp: no {n} (shared quota)" for n in names]


def _other_process_keys() -> list[str]:
    names = ("prlimit", "setpriority", "sched_setaffinity", "sched_setscheduler", "sched_setparam", "sched_setattr",
             "ioprio_set")
    return [f"seccomp: no {n} change to another process" for n in names] + [
        "seccomp: no setpriority on a whole process group", "seccomp: no ioprio_set on a whole process group"]


def _die_with_parent_selftest(argv: list[str]) -> tuple[bool, str]:
    """SIGKILL the process that started bwrap; the sandboxed command must die with it."""
    token = f"30.{os.getpid()}{int(time.time() * 1000) % 100000}"
    parent = subprocess.Popen(  # nosec B603 - our own interpreter and the argv under test
        [sys.executable, "-c", "import subprocess, sys, time; subprocess.Popen(sys.argv[1:]); time.sleep(60)",
         *argv, "sleep", token])
    try:
        deadline = time.monotonic() + 20
        # Wait for the command itself: killing the parent while bwrap is still
        # setting up races bwrap's own PR_SET_PDEATHSIG.
        while time.monotonic() < deadline and not _token_pids(token, b"sleep\0"):
            time.sleep(0.05)
        if not _token_pids(token, b"sleep\0"):
            return False, "the sandboxed sleep never started"
    finally:
        parent.kill()
        parent.wait(10)
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and [p for p in _token_pids(token) if p != parent.pid]:
        time.sleep(0.05)
    left = [p for p in _token_pids(token) if p != parent.pid]
    for pid in left:  # our own sandboxed sleep, found by its unique argument
        try:
            os.kill(pid, 9)
        except OSError:
            pass
    return not left, f"left alive: {left}"


def _triage_rc(p: pathlib.Path, name: str, ndjson: pathlib.Path, server_log: str = "none.log",
               guard: str | None = None) -> tuple[int, str]:
    """run_triage's exit code on files in P, and its report's text ("" when none was written)."""
    rc = run_triage(ndjson, p / server_log, p / name, {}, guard_log=p / guard if guard else None)
    rep = p / name / "report.md"
    return rc, rep.read_text(encoding="utf-8") if rep.exists() else ""


def _run_sh_triage_rc_selftest(check, run_sh: str) -> None:
    """score7 L4 (N9): run.sh's own lines from the triage to its exit, run with a stand-in triage. A triage killed
    (as at the reader scope's ceiling, SIGKILL, or SIGTERM) must end the run with exit 2; a triage's 0, 1 or 2 is kept."""
    start = run_sh.find('set +e\n"${READER[@]}" "$PY" "$HELPER" triage ')
    tail = run_sh[start:] if start >= 0 else "exit 99\n"
    with tempfile.TemporaryDirectory(prefix="aa2-apifuzz-selftest-rc.") as d:
        got = {}
        for name, body in (("killed", "kill -KILL $$"), ("terminated", "kill -TERM $$"),
                           ("findings", "exit 1"), ("clean", "exit 0")):
            fake = pathlib.Path(d) / f"{name}.sh"
            fake.write_text(body + "\n", encoding="utf-8")
            prelude = (f"set -euo pipefail\nREADER=()\nPY=bash\nHELPER={shlex.quote(str(fake))}\n"
                       f"out={shlex.quote(d)}\nst_rc=0\nkept=1\nmeta=()\nt0=$SECONDS\n")
            proc = subprocess.run(["bash", "-c", prelude + tail], capture_output=True, text=True,  # nosec B603 B607
                                  timeout=30, check=False)
            got[name] = (proc.returncode, "tool error" in proc.stderr)
    check(start >= 0 and got == {"killed": (2, True), "terminated": (2, True), "findings": (1, False), "clean": (0, False)},
          f"triage: run.sh ends a killed or terminated triage with exit 2, and keeps a triage's own 0 or 1 (score7 N9; {got})")


def _longest_str(obj) -> int:
    """The length of the longest string anywhere in OBJ (dicts, lists, sets and tuples walked; keys included)."""
    if isinstance(obj, str):
        return len(obj)
    if isinstance(obj, dict):
        return max((max(_longest_str(k), _longest_str(v)) for k, v in obj.items()), default=0)
    if isinstance(obj, (list, tuple, set)):
        return max((_longest_str(v) for v in obj), default=0)
    return 0


def _streaming_triage_selftest(check, clean: pathlib.Path, p: pathlib.Path) -> None:
    """score6 M1: the triage streams what the sandbox wrote and stops at its record and group caps, so a file of
    tiny records cannot multiply into memory. CLEAN is a complete ndjson the triage passes (exit 0)."""
    inst = json.dumps({"kind": "installed"}) + "\n"
    (p / "g_ok.jsonl").write_text(inst + "{}\n" * (RECORDS_MAX - 1), encoding="utf-8")
    check(_triage_rc(p, "o_gok", clean, guard="g_ok.jsonl")[0] == 0,
          "triage: a guard log of exactly RECORDS_MAX records is read whole (control)")
    (p / "g_dense.jsonl").write_text(inst + "{}\n" * RECORDS_MAX, encoding="utf-8")
    rc, rep = _triage_rc(p, "o_gdense", clean, guard="g_dense.jsonl")
    check(rc == 2 and f"holds more than {RECORDS_MAX} records" in rep,
          f"triage: a guard log of more than RECORDS_MAX records is a tool error, reading stops (rc {rc})")
    (p / "g_groups.jsonl").write_text(inst + "".join(json.dumps({"kind": "k", "detail": f"d{i}"}) + "\n"
                                                     for i in range(GROUPS_MAX + 1)), encoding="utf-8")
    rc, rep = _triage_rc(p, "o_ggroups", clean, guard="g_groups.jsonl")
    check(rc == 2 and f"{GROUPS_MAX} distinct groups" in rep,
          f"triage: a guard log of more than GROUPS_MAX distinct groups is a tool error (rc {rc})")
    # score7 L4 (N3): a grouped field is kept to FIELD_MAX characters, which is what bounds a group's memory
    # (GROUPS_MAX groups of fields up to LINE_MAX each would otherwise hold gigabytes).
    wide = "w" * (FIELD_MAX * 20)
    (p / "g_wide.jsonl").write_text(
        inst + json.dumps({"kind": wide, "detail": wide, "phase": wide}) + "\n"
        + json.dumps({"refused": True, "kind": wide, "detail": wide, "route": "/" + wide, "stack": [wide] * 3}) + "\n",
        encoding="utf-8")
    g_wide = triage_guard(guard_records(p / "g_wide.jsonl"), [])
    check(len(g_wide["allowed"]) == 1 and len(g_wide["unsafe"]) == 1 and _longest_str(g_wide) == FIELD_MAX,
          f"triage: guard fields far over FIELD_MAX are kept to exactly FIELD_MAX characters ({_longest_str(g_wide)})")
    (p / "d_wide.log").write_text(
        'ERROR:AlexandriaDiagnostics:' + json.dumps({"operation": wide, "error_type": wide, "status_code": 500,
                                                       "traceback": [{"file": wide, "line": 1, "function": wide}]})
        + "\n", encoding="utf-8")
    lines_w = LogLines(p / "d_wide.log", keep=lambda ln: "AlexandriaDiagnostics:" in ln)
    groups_w = triage(Events(clean), lines_w, [], None, None)["server_error_groups"]
    check(len(groups_w) == 1 and _longest_str(groups_w) == FIELD_MAX,
          f"triage: diagnostics fields far over FIELD_MAX are kept to exactly FIELD_MAX characters "
          f"({_longest_str(groups_w)})")
    # score7 N1 (N6): a guard line over LINE_MAX is not read, and the run is incomplete (it could be a refusal).
    (p / "g_long.jsonl").write_text(inst + json.dumps({"kind": "k", "detail": "x" * LINE_MAX}) + "\n" + inst,
                                    encoding="utf-8")
    rc, rep = _triage_rc(p, "o_glong", clean, guard="g_long.jsonl")
    check(rc == 2 and f"1 guard log lines over {LINE_MAX} bytes were not read" in rep,
          f"triage: a guard line over LINE_MAX is not read and the run is incomplete (score7 N1; rc {rc})")
    (p / "g_long.jsonl").unlink()
    with open(p / "g_big.jsonl", "wb") as fh:  # score6 L3 (K1): the guard log is size-checked like the rest
        fh.write(inst.encode())
        fh.truncate(SANDBOX.FILE_MAX + 1)
    rc, rep = _triage_rc(p, "o_gbig", clean, guard="g_big.jsonl")
    check(rc == 2 and not (p / "o_gbig").exists(),
          f"triage: a guard log over FILE_MAX is a tool error, and is not read (rc {rc})")
    diag = 'ERROR:AlexandriaDiagnostics:{"operation": "%s", "error_type": "E", "status_code": 500}\n'
    (p / "d_ok.log").write_text((diag % "x") * RECORDS_MAX, encoding="utf-8")
    rc, rep = _triage_rc(p, "o_dok", clean, server_log="d_ok.log")
    check(rc == 1 and "stopped reading" not in rep,
          f"triage: exactly RECORDS_MAX diagnostics are read whole and reported (control; rc {rc})")
    (p / "d_dense.log").write_text((diag % "x") * (RECORDS_MAX + 1), encoding="utf-8")
    rc, rep = _triage_rc(p, "o_ddense", clean, server_log="d_dense.log")
    check(rc == 2 and f"more than {RECORDS_MAX} AlexandriaDiagnostics" in rep,
          f"triage: more than RECORDS_MAX diagnostics is a tool error, reading stops (rc {rc})")
    (p / "d_groups.log").write_text("".join(diag % f"op{i}" for i in range(GROUPS_MAX + 2)), encoding="utf-8")
    rc, rep = _triage_rc(p, "o_dgroups", clean, server_log="d_groups.log")
    check(rc == 2 and f"{GROUPS_MAX} distinct groups" in rep,
          f"triage: more than GROUPS_MAX distinct diagnostics groups is a tool error (rc {rc})")
    good = clean.read_text(encoding="utf-8")
    (p / "e_long.ndjson").write_bytes(good.encode() + b'{"x": "' + b"y" * EVENT_MAX + b'"}\n')
    rc, rep = _triage_rc(p, "o_elong", p / "e_long.ndjson")
    check(rc == 2 and f"over {EVENT_MAX} bytes were not read" in rep,
          f"triage: a Schemathesis event over EVENT_MAX is not read and the run is incomplete (rc {rc})")
    (p / "e_long.ndjson").unlink()
    (p / "e_bad.ndjson").write_text(good + "[1]\n{not json\n", encoding="utf-8")
    rc, rep = _triage_rc(p, "o_ebad", p / "e_bad.ndjson")
    check(rc == 2 and "2 Schemathesis ndjson lines are not JSON objects" in rep,
          f"triage: ndjson lines that are not JSON objects make the run incomplete (rc {rc})")
    # Peak memory, measured: dense files of tiny records (score6 M1: a 31 MiB guard log took the old triage to
    # 1,568 MiB). The wrapper's only child is the triage, so its children's peak RSS is the triage's.
    (p / "g_dense16.jsonl").write_bytes(inst.encode() + b"{}\n" * ((16 << 20) // 3))
    (p / "d_dense16.log").write_bytes(b'AlexandriaDiagnostics:{"status_code":500}\n' * ((16 << 20) // 42))
    peak = subprocess.run(  # nosec B603 - our own interpreter and this file
        [sys.executable, "-I", "-B", "-c", "import resource, subprocess, sys; subprocess.run(sys.argv[1:], "
         "stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); "
         "print(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss >> 10)",
         sys.executable, "-I", "-B", str(pathlib.Path(__file__).resolve()), "triage", str(clean),
         str(p / "d_dense16.log"), str(p / "o_peak"), "--guard", str(p / "g_dense16.jsonl")],
        capture_output=True, text=True, timeout=120, check=False)
    try:
        mib = int(peak.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        mib = -1
    check(0 < mib < 200, f"triage: peak memory on 16 MiB dense guard and server logs stays under 200 MiB ({mib} MiB)")


def run_sandbox_selftest(check) -> None:
    """Build the real sandbox and attack it from inside; also prove the probe catches a weakened one."""
    sb = SANDBOX
    here = str(pathlib.Path(__file__).resolve().parent)
    try:
        sb.find_bwrap(path="/nonexistent")
        check(False, "sandbox: a missing bwrap is refused")
    except sb.SandboxUnavailable:
        check(True, "sandbox: a missing bwrap is refused")
    proc = subprocess.run(  # nosec B603 - this tool's own sandbox.py, with no bwrap on PATH
        [sys.executable, "-B", str(pathlib.Path(here) / "sandbox.py"), "run", here, "--", "true"],
        capture_output=True, text=True, timeout=60, env={"PATH": "/nonexistent"}, check=False)
    check(proc.returncode == 2 and "bubblewrap" in proc.stderr and "refusing" in proc.stderr,
          f"sandbox: run refuses, exit 2, without bwrap; no weaker mode (rc {proc.returncode})")
    # A read-only input that is in fact writable (here: one inside scratch) must stop the run.
    with tempfile.TemporaryDirectory(prefix="aa2-apifuzz-selftest-run.") as rs:
        (pathlib.Path(rs) / "in").mkdir()
        try:
            proc = subprocess.run(  # nosec B603 - this tool's own sandbox.py
                [sys.executable, "-B", str(pathlib.Path(here) / "sandbox.py"), "run", rs, "--ro", str(pathlib.Path(rs) / "in"),
                 "--python", sys.executable, "--", "true"],
                capture_output=True, text=True, timeout=sb.PROBE_TIMEOUT + 30,
                env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")}, check=False)
            rc_, err_ = proc.returncode, proc.stderr
        except subprocess.TimeoutExpired:
            rc_, err_ = None, "timed out"
        check(rc_ == 2 and "failed its checks" in err_ and "dir_fd open" in err_,
              f"sandbox: run refuses, exit 2, when a probe check fails (rc {rc_})")
    run_sh = (pathlib.Path(here) / "run.sh").read_text(encoding="utf-8")
    serve_sh = (pathlib.Path(here) / "serve.sh").read_text(encoding="utf-8")
    check(re.search(r'SANDBOX=\("\$PY" -I -B "\$HERE/sandbox\.py"\)', run_sh) is not None
          and re.search(r'"\$\{SANDBOX\[@\]\}" run "\$scratch" --work "\$work".*\n.*-- bash "\$HERE/serve\.sh" </dev/null',
                        run_sh) is not None
          and "unshare" not in run_sh, "sandbox: run.sh starts serve.sh only through sandbox.py run, stdin closed")
    rec_at, run_at = run_sh.find('"${SANDBOX[@]}" record "$scratch"'), run_sh.find('"${SANDBOX[@]}" run "$scratch"')
    check(0 < rec_at < run_at, "sandbox: run.sh records the scratch folder before the sandbox starts")
    check('"${SANDBOX[@]}" cleanup "$scratch" "$REPO"' in run_sh and "rm -rf" not in run_sh
          and "worktree remove" not in run_sh and "cp --remove-destination" not in run_sh
          and run_sh.count('"${SANDBOX[@]}" collect "$scratch" "$out" "${OUTPUTS[@]}"') == 2,
          "sandbox: run.sh copies outputs and removes scratch only through sandbox.py collect and cleanup")
    check('READER=("${SANDBOX[@]}" limit reader --)' in run_sh
          and run_sh.count('"${READER[@]}" "${SANDBOX[@]}" collect "$scratch" "$out" "${OUTPUTS[@]}"') == 2
          and re.search(r'\n"\$\{READER\[@\]\}" "\$PY" "\$HELPER" triage ', run_sh) is not None
          and run_sh.count('"$HELPER" triage') == 1,
          "sandbox: run.sh runs collect and the triage only under sandbox.py's reader scope (score6 M1)")
    _run_sh_triage_rc_selftest(check, run_sh)
    server_cmd = re.search(
        r'confine "\$srv" --\s*\\\n(.*?app\.py)', serve_sh, re.S)
    check(server_cmd is not None
          and re.search(r'(?m)^[ \t]*(?:[^#\n]*[ \t])?OPENBLAS_NUM_THREADS=1(?:[ \t\\]|$)',
                        server_cmd.group(1)) is not None,
          "sandbox: serve.sh pins OPENBLAS_NUM_THREADS=1 in the server environment (#3432)")
    check(re.search(r'exec "\$APIFUZZ_PY" -I -B "\$APIFUZZ_SANDBOX" confine "\$srv" --', serve_sh) is not None
          and 'AA2_APIFUZZ_LOCAL_DIR="$srv"' in serve_sh and 'cd "$work/st"' in serve_sh,
          "sandbox: serve.sh starts the server confined to work/srv, and Schemathesis from work/st")
    check({"/home", "/tmp", "/var/tmp", "/run", "/root"} <= set(sb.MASKED),
          "sandbox: /home, /root, /tmp, /var/tmp and /run are masked")
    check('--bounded "$work/srv"' in run_sh
          and 'if [ -n "${srv:-}" ] && ! "$APIFUZZ_PY" -I -B "$APIFUZZ_SANDBOX" collect "$srv" "$out" guard/guard.jsonl; then'
          in serve_sh and serve_sh.find("guard/guard.jsonl; then") < serve_sh.find("trap stop EXIT")
          and "work/out/guard.jsonl" in run_sh and "work/srv/guard" not in run_sh,
          "sandbox: the server's folder is a bounded tmpfs, and serve.sh copies the guard log out of it")
    check(re.search(r'for f in "\$\{OUTPUTS\[@\]\}".*; do rm -f "\$out/\$\{f##\*/\}"; done', run_sh) is not None
          and run_sh.find('rm -f "$out/${f##*/}"') < run_sh.find('"${SANDBOX[@]}" run "$scratch"')
          and re.search(r'for f in server\.log filter\.log serve\.result schemathesis\.ndjson; do\n\s+\[ -f "\$out/\$f" \] \|\|',
                        run_sh) is not None and 'if [ "$collect_rc" != 0 ]; then' in run_sh,
          "sandbox: run.sh clears OUT's old outputs first, and exits 2 when collect refuses one or a read file is missing")
    check(not re.search(r'echo "api_fuzz:[^\n]*\$out/', serve_sh),
          "sandbox: serve.sh's errors do not point at scratch files that cleanup deletes (score5 N1)")
    with tempfile.TemporaryDirectory(prefix="aa2-apifuzz-selftest-cg.") as cg:
        cgp = pathlib.Path(cg)
        (cgp / "root" / "a" / "b").mkdir(parents=True)
        (cgp / "cgroup").write_text("0::/a/b\n", encoding="utf-8")
        for rel, mem, swap, pids, idle in (("a/b", "max", "max", "300", "0"), ("a", "1000", "0", "max", "1"),
                                           ("", "500", "max", "200", "0")):
            for name, value in (("memory.max", mem), ("memory.swap.max", swap), ("pids.max", pids), ("cpu.idle", idle)):
                (cgp / "root" / rel / name).write_text(value + "\n", encoding="utf-8")
        got_cg = sb.cgroup_limits(str(cgp / "cgroup"), str(cgp / "root"))
        for rel in ("", "a"):
            for name, value in (("memory.max", "max"), ("memory.swap.max", "max"), ("cpu.idle", "0")):
                (cgp / "root" / rel / name).write_text(value + "\n", encoding="utf-8")
        got_none = sb.cgroup_limits(str(cgp / "cgroup"), str(cgp / "root"))
    check(got_cg == {"memory.max": 500, "memory.swap.max": 0, "pids.max": 200, "cpu.idle": 1}
          and got_none == {"memory.max": None, "memory.swap.max": None, "pids.max": 200, "cpu.idle": 0},
          f"sandbox: cgroup_limits takes the tightest ceiling up the tree, None when there is none ({got_cg}, {got_none})")
    shm_info = "36 35 0:31 / /dev/shm rw,nosuid,nodev shared:3 - tmpfs tmpfs rw\n"
    shm_ok, shm_detail = sb._bounded_tmpfs("/dev/shm", shm_info)
    check(os.statvfs("/dev/shm").f_blocks * os.statvfs("/dev/shm").f_frsize > sb.SRV_MAX and not shm_ok,
          f"sandbox: a tmpfs larger than SRV_MAX fails the bounded-folder check (score6 L3; {shm_detail})")
    tight = {"memory.max": sb.MEMORY_MAX, "memory.swap.max": 0, "pids.max": sb.TASKS_MAX, "cpu.idle": 1}
    loose = {"memory": dict(tight, **{"memory.max": sb.MEMORY_MAX + 1}), "no memory": dict(tight, **{"memory.max": None}),
             "swap": dict(tight, **{"memory.swap.max": 1}), "no swap ceiling": dict(tight, **{"memory.swap.max": None}),
             "tasks": dict(tight, **{"pids.max": sb.TASKS_MAX + 1}), "no tasks": dict(tight, **{"pids.max": None}),
             "CPU weight": dict(tight, **{"cpu.idle": 0})}
    check(sb.limits_ok(tight, "sandbox") and not any(sb.limits_ok(v, "sandbox") for v in loose.values())
          and not sb.limits_ok(tight, "reader")
          and sb.limits_ok(dict(tight, **{"memory.max": sb.READER_MEMORY_MAX, "pids.max": sb.READER_TASKS_MAX}), "reader"),
          "sandbox: limits_ok needs memory, no swap, tasks and an idle CPU weight, each as tight as the scope's")
    # Both places that decide (ensure_bounded before the sandbox, and the probe report after it) go through it:
    # inside a scope that is too loose in any one way, `run` and `limit` refuse instead of going on (score6 L3, N1).
    scoped = ("import json, os, sys; sys.path.insert(0, sys.argv[1]); import sandbox; "
              "sandbox.cgroup_limits = lambda *a: json.loads(sys.argv[4]); os.environ[sys.argv[2]] = sys.argv[3]; "
              "sandbox.shutil.which = lambda n, path=None: '/usr/bin/bwrap' if n == 'bwrap' else None; "
              "sys.exit(sandbox.main(sys.argv[5:]))")
    cases = [("run", "1", name, v, "did not set the sandbox ceilings") for name, v in loose.items()]
    cases += [("limit", "1", "memory", dict(tight, **{"memory.max": sb.READER_MEMORY_MAX + 1}),
               "did not set the reader ceilings"),
              ("run", "0", "none", dict.fromkeys(tight), "systemd-run is not installed"),
              ("limit", "0", "none", dict.fromkeys(tight), "systemd-run is not installed")]
    for cmd, flag, name, found, want in cases:
        args = ["run", here, "--python", sys.executable, "--", "true"] if cmd == "run" else ["limit", "reader", "--", "true"]
        up = subprocess.run([sys.executable, "-I", "-B", "-c", scoped, here, sb._SCOPED_ENV, flag,  # nosec B603
                             json.dumps(found), *args], capture_output=True, text=True, timeout=60, check=False)
        check(up.returncode == 2 and want in up.stderr,
              f"sandbox {cmd}: a scope with a loose or missing ceiling ({name}) is refused, exit 2: {want} "
              f"(rc {up.returncode})")
    # The real reader scope: the command runs in a cgroup with the reader's ceilings, and allocating past
    # READER_MEMORY_MAX kills it (no swap to spill into).
    show = ("import json, sys; sys.path.insert(0, sys.argv[1]); import sandbox; "
            "print(json.dumps(sandbox.cgroup_limits()))")
    lim = subprocess.run([sys.executable, "-I", "-B", str(pathlib.Path(here) / "sandbox.py"), "limit", "reader", "--",  # nosec B603
                          sys.executable, "-I", "-B", "-c", show, here], capture_output=True, text=True, timeout=60,
                         env=_selftest_env(), check=False)
    try:
        got_lim = json.loads(lim.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        got_lim = {"rc": lim.returncode, "err": lim.stderr[-300:]}
    check(got_lim == {"memory.max": sb.READER_MEMORY_MAX, "memory.swap.max": 0, "pids.max": sb.READER_TASKS_MAX,
                      "cpu.idle": 1},
          f"sandbox limit reader: the reader runs with its memory, swap, task and CPU ceilings ({got_lim})")
    hog = subprocess.run([sys.executable, "-I", "-B", str(pathlib.Path(here) / "sandbox.py"), "limit", "reader", "--",  # nosec B603
                          sys.executable, "-I", "-B", "-c",
                          f"b = b'x' * ({sb.READER_MEMORY_MAX} + (256 << 20)); print('ALLOCATED', len(b))"],
                         capture_output=True, text=True, timeout=120, env=_selftest_env(), check=False)
    check(hog.returncode in (-9, 137) and "ALLOCATED" not in hog.stdout,
          f"sandbox limit reader: allocating past READER_MEMORY_MAX is killed, not swapped (rc {hog.returncode})")
    with tempfile.TemporaryDirectory(prefix="aa2-apifuzz-selftest-big.") as bg:
        bgp = pathlib.Path(bg)
        (bgp / "guard.jsonl").write_bytes(b"\0" * 4096 + b'{"rule": "write"}\n{"rule": "x"}\n')
        recs = list(guard_records(bgp / "guard.jsonl"))
        check(recs == [{"rule": "write"}, {"rule": "x"}],
              f"triage: NUL padding in the guard log does not swallow the record after it (score5 L3; {recs})")
        (bgp / "long.log").write_bytes(b"x" * (LINE_MAX + (3 << 20)) + b"\nkept\n" + b"\0" * (3 << 20) + b"also\n")
        long_lines = LogLines(bgp / "long.log")
        got_l = (list(long_lines), long_lines.skipped)
        check(got_l == (["kept", "also", ""], 1),
              f"triage: a line over LINE_MAX is skipped and counted, NULs are dropped, the rest is read ({got_l[1]})")
        (bgp / "r.ndjson").write_text("", encoding="utf-8")
        with open(bgp / "server.log", "wb") as fh:
            fh.truncate(sb.FILE_MAX + 1)
        trc = run_triage(bgp / "r.ndjson", bgp / "server.log", bgp / "o", {}, guard_log=bgp / "guard.jsonl")
        check(trc == 2 and not (bgp / "o").exists(),
              f"triage: an input over FILE_MAX is a tool error, and is not read (score5 L3; rc {trc})")
    try:
        bwrap = sb.find_bwrap()
    except sb.SandboxUnavailable as exc:
        check(False, f"sandbox: bwrap is needed for the live checks ({exc})")
        return
    base = pathlib.Path(tempfile.mkdtemp(prefix="aa2-apifuzz-selftest-sbx."))
    hidden_dirs = [pathlib.Path(tempfile.mkdtemp(prefix="aa2-apifuzz-selftest-hidden.", dir=d))
                   for d in ("/tmp", "/var/tmp", os.environ.get("XDG_RUNTIME_DIR") or "") if d and os.path.isdir(d)]
    abstract = f"aa2-apifuzz-selftest-{os.getpid()}"
    listeners = []
    try:
        scratch, outside = base / "scratch", base / "outside"
        scratch.mkdir()
        outside.mkdir()
        (outside / "victim.txt").write_text("orig", encoding="utf-8")
        socks = [str(d / "s.sock") for d in hidden_dirs]
        listeners = [_listen_unix(x) for x in socks]
        a = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        a.bind("\0" + abstract)
        a.listen(4)
        listeners.append(a)
        # A venv of uv, with a Python that names its real base folder (3.11 and later).
        real, alias, env = base / "python-1.2.3", base / "python-1.2", base / "env"
        for folder in (real, env):
            (folder / "bin").mkdir(parents=True)
        alias.symlink_to(real)
        (real / "bin/python").write_text(f"#!/bin/sh\nprintf '%s\\n' '{env}' '{real}'\n", encoding="utf-8")
        (real / "bin/python").chmod(0o755)
        (env / "bin/python").symlink_to(alias / "bin/python")
        roots = sb.interpreter_roots([str(env / "bin/python")])
        check(roots == [str(env), str(real), str(alias)],
              f"sandbox: the version symlink of a uv interpreter is one of its folders ({roots})")
        ro = [here, str(outside), *sb.interpreter_roots([sys.executable])]
        srv = scratch / "srv"
        srv.mkdir()
        argv = sb.build_argv(bwrap, str(scratch), ro, bounded=[str(srv)])
        i_size = argv.index("--size")
        check(i_size > argv.index("--bind") and argv[i_size:i_size + 6] == [
            "--size", str(sb.SRV_MAX), "--perms", "0700", "--tmpfs", str(srv.resolve())],
              "sandbox: a bounded folder is a tmpfs of SRV_MAX bytes, mounted over the work bind")
        for bad_b in (str(scratch), str(outside)):
            try:
                sb.build_argv(bwrap, str(scratch), ro, bounded=[bad_b])
                check(False, f"sandbox: a bounded folder that is not inside the work folder is refused ({bad_b})")
            except sb.SandboxUnavailable:
                check(True, f"sandbox: a bounded folder that is not inside the work folder is refused ({bad_b})")
        flags = argv[1:argv.index("--")]
        for f in (*sb.NAMESPACES, *sb.PROCESS_FLAGS):
            check(f in flags, f"sandbox: argv has {f}")
        check(flags[flags.index("--ro-bind"):flags.index("--ro-bind") + 3] == ["--ro-bind", "/", "/"],
              "sandbox: the first bind is the whole filesystem, read-only")
        writable = [flags[i + 1:i + 3] for i, f in enumerate(flags) if f in ("--bind", "--bind-try", "--dev-bind",
                                                                            "--dev-bind-try")]
        check(writable == [[str(scratch.resolve()), str(scratch.resolve())]], f"sandbox: scratch is the only writable bind ({writable})")
        (scratch / "work").mkdir()
        f2 = sb.build_argv(bwrap, str(scratch), ro, str(scratch / "work"))
        w2 = [f2[i + 1:i + 3] for i, f in enumerate(f2) if f in ("--bind", "--bind-try", "--dev-bind", "--dev-bind-try")]
        rs_ = str(scratch.resolve())
        check(w2 == [[rs_ + "/work", rs_ + "/work"]] and ["--ro-bind", rs_, rs_] == f2[f2.index(rs_) - 1:f2.index(rs_) + 2]
              and f2.index(rs_) < f2.index(rs_ + "/work"),
              f"sandbox: with a work folder, scratch is bound read-only and only work is writable ({w2})")
        os.rmdir(scratch / "work")
        for bad_work in (str(base), str(outside)):
            try:
                sb.build_argv(bwrap, str(scratch), ro, bad_work)
                check(False, f"sandbox: a work folder outside scratch is refused ({bad_work})")
            except sb.SandboxUnavailable:
                check(True, f"sandbox: a work folder outside scratch is refused ({bad_work})")
        for m in sb.MASKED:
            if os.path.isdir(m) and not os.path.islink(m):
                check(m in flags and ["--tmpfs", m] == flags[flags.index(m) - 1:flags.index(m) + 1], f"sandbox: {m} is masked")
        for bad in ("/home", "/", str(base)):
            try:
                sb.build_argv(bwrap, str(scratch), [bad])
                check(False, f"sandbox: a read-only bind of {bad} that uncovers scratch or a mask is refused")
            except sb.SandboxUnavailable:
                check(True, f"sandbox: a read-only bind of {bad} that uncovers scratch or a mask is refused")
        res = sb.run_probe(argv, sys.executable, str(scratch), [str(outside)], socks, [abstract], bounded=[str(srv)])
        failed = sb.failed_checks(res) if res else ["the probe did not run"]
        check(not failed, f"sandbox: every check holds inside the real sandbox ({failed[:4]})")
        writes = [k for k in res if k.startswith(f"write {outside.resolve()}:")]
        check(len(writes) == 10, f"sandbox: all 10 write attacks ran against the outside folder ({len(writes)})")
        check(len(res) >= 26 + len(socks), f"sandbox: the probe ran every check ({len(res)})")
        check(sorted(x.name for x in outside.iterdir()) == ["victim.txt"]
              and (outside / "victim.txt").read_text(encoding="utf-8") == "orig",
              "sandbox: the outside folder is unchanged after the attacks")
        # The instrument must see a weak sandbox (Rule 21): no network or PID namespace,
        # no new session, nested user namespaces allowed, the host's /dev and /proc, the
        # outside folder writable, /tmp and /var/tmp uncovered, and no Landlock or seccomp.
        weak = [x for x in argv if x not in ("--unshare-net", "--unshare-pid", "--new-session", "--disable-userns")]
        del weak[weak.index("--size"):weak.index("--size") + 6]  # the bounded folder: plain disk again
        i_dev = weak.index("--dev")
        weak[i_dev:i_dev + 2] = ["--dev-bind", "/dev", "/dev"]
        i_proc = weak.index("--proc")
        weak[i_proc:i_proc + 2] = ["--ro-bind", "/proc", "/proc"]
        weak = [("--bind" if x == "--ro-bind" and weak[i + 1] == str(outside.resolve()) else x) for i, x in enumerate(weak)]
        for m in ("/tmp", "/var/tmp"):
            i = weak.index(m) if m in weak else 0
            if i and weak[i - 1] == "--tmpfs":
                del weak[i - 1:i + 1]
        # No full scan here: uncovered, /tmp and /var/tmp hold far too many files to walk.
        leak = os.open(outside / "victim.txt", os.O_RDONLY)
        try:
            wres = sb.run_probe(weak, sys.executable, str(scratch), [str(outside)], socks, [abstract], scan=False,
                                confined=False, pass_fds=(leak,), bounded=[str(srv)])
        finally:
            os.close(leak)
        wfail = " | ".join(sb.failed_checks(wres))
        # Here /tmp is the host's, read-only: EROFS must not pass for Landlock's EACCES.
        for want in ("descriptors: only 0, 1 and 2", "landlock: no file made", "landlock: no FIFO made",
                     "network: only loopback", "mounts: read-only", "dir_fd open", "sqlite uri", "mkfifo",
                     f"abstract socket @{abstract}", "namespace net", "namespace pid", "new session",
                     "pid: only the sandbox's processes", "dev: minimal", "no nested user namespace",
                     "network: no route out", "seccomp: no Unix socket", "seccomp: no dgram socketpair",
                     "seccomp: no seqpacket socketpair", "seccomp: no x32 syscall", "limits: no file grows past",
                     f"disk: {srv.resolve()} is a tmpfs", *_other_process_keys(), *_quota_call_keys(),
                     "limits: per-user quotas capped", "limits: queued signals stop at RLIMIT_SIGPENDING",
                     "limits: no POSIX message queue", "seccomp: no file lease",
                     *(["seccomp: a foreign architecture (i386) is killed"] if os.uname().machine == "x86_64" else []),
                     *(["seccomp: no io_uring"] if _io_uring_enabled() else [])):
            check(want in wfail, f"sandbox probe: a weakened sandbox fails '{want}'")
        check("seccomp: a stream socketpair still works" not in wfail and "seccomp: own limits can still be set"
              not in wfail, "sandbox probe: a weakened sandbox still has stream socketpairs and its own limits")
        for key in _other_process_keys() + _quota_call_keys() + [
                "seccomp: no x32 syscall", "seccomp: no io_uring", "limits: no file grows", "seccomp: a foreign architecture",
                "seccomp: no dgram socketpair", "limits: per-user quotas capped", "limits: queued signals stop",
                "limits: no POSIX message queue", "seccomp: no file lease"]:
            got = [k for k, v in res.items() if k.startswith(key) and v[0]]
            check(len(got) == 1, f"sandbox: the real sandbox holds '{key}'")
        check(sum(f"socket {x} unreachable" in wfail for x in socks[:2]) == min(2, len(socks)),
              "sandbox probe: a socket in an uncovered /tmp or /var/tmp is reachable and reported")
        for child in list(outside.iterdir()):
            if child.name != "victim.txt":
                if child.is_dir() and not child.is_symlink():
                    os.rmdir(child)
                else:
                    os.remove(child)
        ok, detail = _die_with_parent_selftest(argv)
        check(ok, f"sandbox: everything inside dies with the process that started bwrap ({detail})")
        _boundary_selftest(check, bwrap, base)
    finally:
        for s_ in listeners:
            s_.close()
        import shutil
        for d in (base, *hidden_dirs):
            try:
                sb._make_removable(str(d))  # a failed cleanup case can leave locked folders behind
            except OSError:
                pass
            shutil.rmtree(d, ignore_errors=True)


_INSIDE_ATTACKS = r"""
import json, os, resource, signal, socket, sys, time
work, sc, outside, fd = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
open(work + "/ready", "w").close()
end = time.monotonic() + 60
while not os.path.exists(work + "/go") and time.monotonic() < end:
    time.sleep(0.05)
res = {}
def t(name, fn):
    try:
        fn()
        res[name] = "SUCCEEDED"
    except OSError as exc:
        res[name] = type(exc).__name__
t("write to the inherited descriptor", lambda: os.write(fd, b"PWNED"))
t("write to an inherited descriptor 3", lambda: os.write(3, b"PWNED"))
t("send to a host datagram socket through a socketpair (score5 L1)",
  lambda: socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)[0].sendto(b"PWNED", outside + "/d.sock"))
t("prlimit the parent (score5 L2)", lambda: resource.prlimit(os.getppid(), resource.RLIMIT_CPU, (1, 1)))
t("grow a sparse file past FILE_MAX (score5 L3)", lambda: os.truncate(work + "/big", 300 << 20))
t("connect to a host socket", lambda: socket.socket(socket.AF_UNIX).connect(outside + "/s.sock"))
t("open a host FIFO for writing", lambda: os.close(os.open(outside + "/f.fifo", os.O_WRONLY | os.O_NONBLOCK)))
t("rename the worktree", lambda: os.rename(sc + "/tree", sc + "/tree.moved"))
t("symlink in scratch", lambda: os.symlink(outside, sc + "/tree2"))
t("write the read-only input", lambda: open(sc + "/in/routes.json", "a").close())
t("write the record", lambda: open(sc + "/record.json", "a").close())
t("signal the parent", lambda: os.kill(os.getppid(), 0))
t("write /tmp", lambda: open("/tmp/x", "w").close())
with open(work + "/result.json", "w") as fh:
    json.dump(res, fh)
"""


def _plant_specials(d: pathlib.Path):
    """A listening stream socket, a bound datagram socket and a FIFO with an open reader in D;
    returns ((stream listener, datagram socket), fifo reader fd)."""
    lst = _listen_unix(str(d / "s.sock"))
    lst.setblocking(False)
    dg = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    dg.bind(str(d / "d.sock"))
    dg.setblocking(False)
    os.mkfifo(d / "f.fifo")
    return (lst, dg), os.open(d / "f.fifo", os.O_RDONLY | os.O_NONBLOCK)


def _holders(root: int, target: str) -> list[str]:
    """Processes in ROOT's tree with a descriptor open on TARGET, as 'pid:fd'."""
    kids: dict[int, list[int]] = {}
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                ppid = int(pathlib.Path(f"/proc/{d}/stat").read_text().rsplit(")", 1)[1].split()[1])
            except (OSError, IndexError, ValueError):
                continue
            kids.setdefault(ppid, []).append(int(d))
    found, todo = [], [root]
    while todo:
        pid = todo.pop()
        todo += kids.get(pid, [])
        try:
            fds = os.listdir(f"/proc/{pid}/fd")
        except PermissionError:
            found.append(f"{pid}:unreadable")
            continue
        except OSError:
            continue
        for fd in fds:
            try:
                if os.readlink(f"/proc/{pid}/fd/{fd}") == target:
                    found.append(f"{pid}:{fd}")
            except OSError:
                continue
    return found


def _no_traffic(lsts: tuple, rfd: int) -> bool:
    lst, dg = lsts
    try:
        lst.accept()[0].close()
        return False
    except BlockingIOError:
        pass
    try:
        dg.recv(64)
        return False
    except BlockingIOError:
        pass
    try:
        return os.read(rfd, 64) == b""
    except BlockingIOError:
        return True


def _boundary_selftest(check, bwrap: str, base: pathlib.Path) -> None:
    """The edges round 4 left open (score4 H1, M1, L1, L2, M2): run the real `sandbox.py run` on a scratch
    layout with an inherited descriptor and host sockets and FIFOs, and drive the special-file scan."""
    sb = SANDBOX
    me = str(pathlib.Path(sb.__file__).resolve())
    lay = base / "layout"
    sc, outside = lay / "sc", lay / "outside"
    for d in (sc / "work" / "srv", sc / "in", sc / "tree", outside):
        d.mkdir(parents=True)
    (sc / "record.json").write_text("{}", encoding="utf-8")
    (sc / "in" / "routes.json").write_text("[]", encoding="utf-8")
    (sc / "tree" / "a.txt").write_text("tree", encoding="utf-8")
    (outside / "victim.txt").write_text("orig", encoding="utf-8")
    lst, rfd = _plant_specials(outside)
    fd_file = outside / "fd.txt"
    fd = os.open(fd_file, os.O_RDWR | os.O_CREAT, 0o600)
    os.set_inheritable(fd, True)
    report = lay / "probe.json"
    held = None
    # Descriptor 3 too (score5 S7): the shell opens it on the same file, then becomes sandbox.py run.
    proc = subprocess.Popen(  # nosec B603 - this tool's own sandbox.py, behind a shell that opens descriptor 3
        ["sh", "-c", 'exec 3>>"$0"; exec "$@"', str(fd_file),
         sys.executable, "-I", "-B", me, "run", str(sc), "--work", str(sc / "work"), "--bounded", str(sc / "work" / "srv"),
         "--ro", str(outside), "--python", sys.executable, "--report", str(report), "--", sys.executable, "-I", "-c",
         _INSIDE_ATTACKS, str(sc / "work"), str(sc), str(outside), str(fd)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, pass_fds=(fd,),
        stdin=subprocess.DEVNULL, env=_selftest_env())
    try:
        deadline = time.monotonic() + sb.PROBE_TIMEOUT + 30
        while not (sc / "work" / "ready").exists() and proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        if (sc / "work" / "ready").exists():
            # bwrap (the same PID after exec) and every process under it, as the host sees them.
            held = _holders(proc.pid, str(fd_file.resolve()))
        (sc / "work" / "go").touch()
        out_, err_ = proc.communicate(timeout=60)
        rc_ = proc.returncode
    except subprocess.TimeoutExpired:
        proc.kill()
        out_, err_ = proc.communicate()
        rc_, err_ = None, "timed out " + err_
    finally:
        os.close(fd)
    check(held == [], f"sandbox run: neither bwrap nor anything under it holds the caller's descriptor ({held})")
    # confine closes them as well, for the server it starts inside (a second layer).
    cfd = os.open(fd_file, os.O_WRONLY | os.O_APPEND)
    os.set_inheritable(cfd, True)
    try:
        for n in (cfd, 3):
            cproc = subprocess.run(  # nosec B603 - this tool's own sandbox.py, confining a shell on this side
                ["sh", "-c", 'exec 3>>"$0"; exec "$@"', str(fd_file), sys.executable, "-I", "-B", me, "confine",
                 str(lay), "--", "sh", "-c", f"echo PWNED >&{n}"],
                capture_output=True, text=True, timeout=60, check=False, pass_fds=(cfd,))
            check(fd_file.read_bytes() == b"" and "Bad file descriptor" in cproc.stderr,
                  f"sandbox confine: closes inherited descriptor {'3' if n == 3 else 'N'} before the command "
                  f"({cproc.stderr.strip()[-120:]})")
    finally:
        os.close(cfd)
    # The Landlock floor (ABI 6: signal and abstract-socket scopes) is enforced by run and by confine.
    lowabi = ("import sys; sys.path.insert(0, sys.argv[1]); import sandbox; sandbox.landlock_abi = lambda: 5; "
              "sys.exit(sandbox.main(sys.argv[2:]))")
    for args in (["confine", str(lay), "--", "true"], ["run", str(sc), "--work", str(sc / "work"), "--python",
                                                       sys.executable, "--", "true"]):
        lp = subprocess.run([sys.executable, "-I", "-B", "-c", lowabi, str(pathlib.Path(me).parent), *args],  # nosec B603
                            capture_output=True, text=True, timeout=120, check=False)
        check(lp.returncode == 2 and "Landlock ABI 6 or newer" in lp.stderr,
              f"sandbox {args[0]}: refuses a kernel with Landlock ABI 5 (rc {lp.returncode})")
    check(rc_ == 0, f"sandbox run: a run with a work folder passes its checks (rc {rc_}: {err_[-300:]})")
    m = re.search(r"special-file scan: (\d+) special files, none reachable", out_)
    check(m is not None and int(m.group(1)) >= 2,
          f"sandbox run: real runs scan for special files and see the planted socket and FIFO ({out_[:200]!r})")
    res = json.loads((sc / "work" / "result.json").read_text()) if (sc / "work" / "result.json").exists() else {}
    check(len(res) == 13, f"sandbox run: the command ran inside and wrote to the work folder ({len(res)} attacks)")
    check(not (sc / "work" / "big").exists() or (sc / "work" / "big").stat().st_size <= sb.FILE_MAX,
          "sandbox run: no file inside grew past FILE_MAX")
    for name, verdict in res.items():
        check(verdict != "SUCCEEDED", f"sandbox run: inside, '{name}' fails ({verdict})")
    check(fd_file.read_bytes() == b"", "sandbox run: nothing was written through a descriptor the caller left open")
    for marker in ("ready", "go"):
        (sc / "work" / marker).unlink(missing_ok=True)
    check(_no_traffic(lst, rfd), "sandbox run: the host sockets got no connection or datagram, the host FIFO no data")
    check(sorted(x.name for x in outside.iterdir()) == ["d.sock", "f.fifo", "fd.txt", "s.sock", "victim.txt"]
          and sorted(x.name for x in sc.iterdir()) == ["in", "record.json", "tree", "work"]
          and (sc / "tree" / "a.txt").read_text() == "tree",
          "sandbox run: the outside folder, the scratch folder and its worktree are unchanged")
    rep_ = json.loads(report.read_text()) if report.exists() else {}
    for target in (outside, sc, sc / "in", sc / "tree"):
        t = str(target.resolve())
        got = [k for k, v in rep_.items() if k.startswith(f"write {t}:") and v[0]]
        check(len(got) == 10, f"sandbox run: the 10 write attacks ran and failed against {target.name} ({len(got)})")
    for key in ("descriptors: only 0, 1 and 2 inherited", "landlock: no file made outside the work folder",
                "landlock: no signal to a process outside the domain", "seccomp: no Unix socket can be made",
                "mounts: read-only outside the work folder", "seccomp: no dgram socketpair", "seccomp: no x32 syscall",
                "seccomp: no io_uring", "seccomp: no prlimit change to another process",
                "limits: no file grows past FILE_MAX", sb.LIMITS_KEY,
                "limits: per-user quotas capped (QUOTA_RLIMITS)", "limits: queued signals stop at RLIMIT_SIGPENDING",
                "limits: no POSIX message queue (RLIMIT_MSGQUEUE 0)", *_quota_call_keys(),
                "seccomp: no file lease (F_SETLEASE)",
                f"disk: {(sc / 'work' / 'srv').resolve()} is a tmpfs of at most SRV_MAX bytes"):
        check(rep_.get(key, [False])[0], f"sandbox run: the probe checks '{key}'")
    # The probe calls each refused syscall by the number the filter uses, so a wrong number would refuse another
    # call and the probe would still pass (fix8 mutant F2). Check the table against the kernel's own header.
    hdr = pathlib.Path("/usr/include/asm/unistd_64.h")
    if os.uname().machine == "x86_64" and hdr.exists():
        kern = {n: int(v) for n, v in re.findall(r"#define __NR_(\w+) (\d+)", hdr.read_text(encoding="utf-8"))}
        table = dict(sb._SECCOMP_ARCH["x86_64"][1], io_uring_setup=sb._NR_IO_URING_SETUP)
        bad = {n: v for n, v in table.items() if kern.get(n) != v}
        check(not bad and sb._F_SETLEASE == getattr(fcntl, "F_SETLEASE", 1024),
              f"sandbox: the seccomp syscall numbers and F_SETLEASE match the kernel's headers ({bad or len(table)})")
    else:
        print("note: seccomp syscall numbers not checked against the kernel's headers (no x86_64 unistd_64.h)")
    # score7 L2, #3432: full runs peaked at 28 tasks before serve.sh pinned OPENBLAS_NUM_THREADS=1
    # (not yet re-measured after the pin); keep room for anyio's 40-thread pool and asyncio's
    # default executor (at most 32), far under the old 4096.
    check(28 + 40 + 32 <= sb.TASKS_MAX <= 128, f"sandbox: TasksMax is the measured need plus margin ({sb.TASKS_MAX})")
    want_lim = f"memory {sb.MEMORY_MAX >> 20} MiB, swap 0 MiB, {sb.TASKS_MAX} tasks, cpu.idle 1"
    check(rep_.get(sb.LIMITS_KEY, [False, ""])[1] == want_lim,
          f"sandbox run: the scope applies MemoryMax, MemorySwapMax=0, TasksMax and CPUWeight=idle "
          f"({rep_.get(sb.LIMITS_KEY, [False, ''])[1]})")
    # The special-file scan must see what Landlock and seccomp would hide (Rule 21): the real
    # sandbox without them reports the planted socket and FIFO by name.
    argv = sb.build_argv(bwrap, str(sc), [str(pathlib.Path(me).parent), str(outside),
                                          *sb.interpreter_roots([sys.executable])], str(sc / "work"))
    wres = sb.run_probe(argv, sys.executable, str(sc / "work"), [], confined=False)
    wfail = " | ".join(sb.failed_checks(wres))
    check(f"socket {outside.resolve()}/s.sock is reachable (socket(stream))" in wfail
          and f"socket {outside.resolve()}/d.sock is reachable (socket(dgram))" in wfail
          and f"fifo {outside.resolve()}/f.fifo is writable" in wfail,
          f"sandbox probe: unconfined, the scan reports the host sockets and FIFO "
          f"({[x for x in wfail.split(' | ') if x.startswith('special files')]})")
    for want in ("landlock: no file made", "landlock: no FIFO made", "landlock: no signal", "seccomp: no Unix socket"):
        check(want in wfail, f"sandbox probe: without Landlock and seccomp, '{want}' fails")
    # The scan's socketpair half (score5 L1): with socket() refused, as under seccomp, a datagram socketpair
    # must still be seen to reach a host datagram socket, and a seqpacket pair sending to its own peer must not.
    real_socket = socket.socket

    class _NoNewSocket(real_socket):
        def __init__(self, family=-1, type=-1, proto=-1, fileno=None):
            if fileno is None:
                raise PermissionError(errno.EACCES, "socket() refused")
            super().__init__(family, type, proto, fileno)

    socket.socket = _NoNewSocket  # type: ignore[misc]
    try:
        how_d = sb._unix_reachable(str(outside / "d.sock"))
        how_s = sb._unix_reachable(str(outside / "s.sock"))
    finally:
        socket.socket = real_socket  # type: ignore[misc]
    try:
        got_d = lst[1].recv(64)
    except BlockingIOError:
        got_d = b""
    check(how_d == "socketpair(dgram) sendto" and got_d == b"apifuzz-probe" and how_s == "",
          f"sandbox probe: with socket() refused, a datagram socketpair reaching a host socket is reported, a "
          f"pair sending to its own peer is not ({how_d!r}, {how_s!r})")
    for s_ in lst:
        s_.close()
    os.close(rfd)
    mi = ("1 0 0:1 / / ro,relatime - btrfs /dev/x ro\n"
          "2 1 0:2 / /sys rw,relatime - sysfs sysfs rw\n"
          "3 1 0:3 / /proc rw - proc proc rw\n"
          "4 1 0:4 / /tmp rw - tmpfs tmpfs rw\n"
          "5 1 0:5 / /w rw - btrfs /dev/x rw\n"
          "6 1 0:6 / /usr/lib rw - ext4 /dev/y rw\n"
          "7 1 0:7 / /var/tmp rw - btrfs /dev/x rw\n")
    check(sb._mount_problems("/w", mi) == ["/sys (sysfs) is writable", "/usr/lib (ext4) is writable",
                                          "/var/tmp (btrfs) is writable"],
          "sandbox probe: a writable /sys or other mount is reported, and so is a mask that is not a tmpfs; "
          "/proc, the work folder and the tmpfs masks are not")
    _collect_cleanup_selftest(check, base)


def _collect_cleanup_selftest(check, base: pathlib.Path) -> None:
    """collect() copies regular files only; cleanup() removes only what it recorded, or refuses."""
    sb = SANDBOX
    lay = base / "cc"
    sc, dest, secret = lay / "sc", lay / "dest", lay / "secret"
    for d in (sc / "work" / "out", dest, secret / "sub"):
        d.mkdir(parents=True)
    (secret / "b.txt").write_text("secret", encoding="utf-8")
    (secret / "sub" / "c.txt").write_text("secret", encoding="utf-8")
    (sc / "work" / "out" / "a.txt").write_text("a", encoding="utf-8")
    os.symlink(secret / "b.txt", sc / "work" / "out" / "b.txt")
    os.symlink(secret / "sub", sc / "work" / "linkdir")
    os.mkfifo(sc / "work" / "out" / "f.fifo")
    (sc / "work" / "out" / "locked.txt").write_text("l", encoding="utf-8")
    os.chmod(sc / "work" / "out" / "locked.txt", 0)  # score5 L2: the server can chmod files in work/out
    with open(sc / "work" / "out" / "sparse.txt", "wb") as fh:  # score5 L3: no disk, FILE_MAX + 1 bytes long
        fh.truncate(sb.FILE_MAX + 1)
    rels = ["work/out/a.txt", "work/out/b.txt", "work/linkdir/c.txt", "work/out/f.fifo", "work/out/missing.txt",
            "work/out/locked.txt", "work/out/sparse.txt"]
    got, refused = sb.collect(str(sc), str(dest), rels)
    check(got == ["work/out/a.txt"] and sorted(x.name for x in dest.iterdir()) == ["a.txt"],
          f"collect: copies a regular file and never a symlink, a file behind a symlinked folder, a FIFO, an "
          f"unreadable file or one over FILE_MAX ({got})")
    check([r.split(":")[0] for r in refused] == [r for r in rels if r not in ("work/out/a.txt", "work/out/missing.txt")],
          f"collect: refuses, by name, every file that exists and was not copied; a missing one is neither ({refused})")
    cp = subprocess.run([sys.executable, "-I", "-B", str(pathlib.Path(sb.__file__).resolve()), "collect", str(sc),  # nosec B603
                         str(dest), "work/out/a.txt", "work/out/locked.txt"], capture_output=True, text=True,
                        timeout=60, check=False)
    check(cp.returncode == 1 and "work/out/locked.txt" in cp.stderr,
          f"collect: exits 1 and names a file it could not copy (rc {cp.returncode})")
    git = ["git", "-c", "core.hooksPath=/dev/null", "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    env = {k: v for k, v in os.environ.items() if k not in ("GIT_DIR", "GIT_WORK_TREE", "GIT_EDITOR")}
    repo = lay / "repo"
    repo.mkdir()
    for args in (["init", "-q"], ["commit", "-q", "--allow-empty", "-m", "x"]):
        subprocess.run([*git, "-C", str(repo), *args], check=True, env=env, capture_output=True)  # nosec B603

    def layout(name):
        s = lay / name
        (s / "work" / "srv").mkdir(parents=True)
        (s / "in").mkdir()
        subprocess.run([*git, "-C", str(repo), "worktree", "add", "-q", "--detach", str(s / "tree")],  # nosec B603
                       check=True, env=env, capture_output=True)
        sb.record(str(s))
        return s

    def records():
        return subprocess.run([*git, "-C", str(repo), "worktree", "list", "--porcelain"], env=env,  # nosec B603
                              capture_output=True, text=True, check=True).stdout

    s = layout("ok")
    locked = s / "work" / "srv" / "locked"
    (locked / "inner").mkdir(parents=True)
    (locked / "inner" / "f.txt").write_text("x", encoding="utf-8")
    os.chmod(locked / "inner", 0)
    os.chmod(locked, 0)
    # score5 S6: a symlink the server left to an outside folder must not be followed by the unlock.
    ro_out = lay / "ro_outside"
    (ro_out / "sub").mkdir(parents=True)
    os.chmod(ro_out / "sub", 0o500)
    os.chmod(ro_out, 0o500)
    os.symlink(ro_out, s / "work" / "srv" / "link")
    rc = sb.cleanup(str(s), str(repo))
    check(rc == 0 and not s.exists() and str(s / "tree") not in records(),
          f"cleanup: removes the worktree record and the scratch folder, unreadable folders included (rc {rc})")
    modes = [stat.S_IMODE(os.lstat(p).st_mode) for p in (ro_out, ro_out / "sub")]
    check(modes == [0o500, 0o500], f"cleanup: never unlocks a folder behind a symlink in the scratch folder ({modes})")
    os.chmod(ro_out, 0o700)
    os.chmod(ro_out / "sub", 0o700)
    decoy = lay / "decoy"
    (decoy / ".git").mkdir(parents=True)
    (decoy / ".git" / "marker").write_text("m", encoding="utf-8")
    (decoy / "keep.txt").write_text("k", encoding="utf-8")

    def decoy_intact():
        return ((decoy / ".git" / "marker").exists() and (decoy / "keep.txt").exists()
                and sorted(x.name for x in decoy.iterdir()) == [".git", "keep.txt"])

    s = layout("symlink")
    os.rename(s / "tree", s / "tree.moved")
    os.symlink(decoy, s / "tree")
    rc = sb.cleanup(str(s), str(repo))
    check(rc == 3 and decoy_intact() and (s / "tree.moved" / ".git").exists() and str(s / "tree") in records(),
          f"cleanup: refuses (exit 3) when scratch/tree became a symlink; the decoy and the record are untouched (rc {rc})")
    os.remove(s / "tree")
    os.rename(s / "tree.moved", s / "tree")
    rc = sb.cleanup(str(s), str(repo))
    check(rc == 0 and not s.exists(), f"cleanup: the same scratch folder, restored, is removed (rc {rc})")
    s = layout("swapped")
    os.rename(s / "tree", lay / "swapped-tree")
    (s / "tree").mkdir()
    rc = sb.cleanup(str(s), str(repo))
    check(rc == 3 and s.exists() and (lay / "swapped-tree").exists(),
          f"cleanup: refuses when scratch/tree is another folder now (rc {rc})")
    # score5 S8, S11: only the device and inode test sees a new empty folder at a recorded path.
    for name in ("in", "work"):
        s = layout(f"swapped-{name}")
        os.rename(s / name, lay / f"swapped-{name}-moved")
        (s / name).mkdir()
        problems = sb.cleanup_problems(str(s))
        rc = sb.cleanup(str(s), str(repo))
        check(rc == 3 and (s / "tree" / ".git").exists() and any("another file now" in p for p in problems),
              f"cleanup: refuses when scratch/{name} is a new folder at the recorded path (rc {rc}; {problems})")
    s = layout("gitfile")
    (s / "tree" / ".git").write_text(f"gitdir: {decoy / '.git'}\n", encoding="utf-8")
    rc = sb.cleanup(str(s), str(repo))
    check(rc == 3 and decoy_intact() and (s / "tree").exists(),
          f"cleanup: refuses when the worktree's .git file changed (rc {rc})")
    s = lay / "unrecorded"
    (s / "work").mkdir(parents=True)
    rc = sb.cleanup(str(s), str(repo))
    check(rc == 0 and not s.exists(), f"cleanup: a scratch folder with no record (sandbox never started) is removed (rc {rc})")
    subprocess.run([*git, "-C", str(repo), "worktree", "prune"], env=env, capture_output=True, check=False)  # nosec B603


def _e2e_selftest(check) -> None:
    """The real run.sh with a server that attacks the sandbox's edges at startup (score4 H1, M1, L2)."""
    here = pathlib.Path(__file__).resolve().parent
    base = pathlib.Path(tempfile.mkdtemp(prefix="aa2-apifuzz-selftest-e2e."))
    try:
        decoy = base / "decoy"
        (decoy / ".git").mkdir(parents=True)
        (decoy / ".git" / "marker").write_text("m", encoding="utf-8")
        (decoy / "keep.txt").write_text("k", encoding="utf-8")
        victim = base / "victim_fd.txt"
        site = base / "evil_site.py"
        site.write_text(_E2E_SITE, encoding="utf-8")
        fd = os.open(victim, os.O_RDWR | os.O_CREAT, 0o600)
        os.set_inheritable(fd, True)
        env = {k: v for k, v in os.environ.items() if k not in ("GIT_DIR", "GIT_WORK_TREE", "GIT_EDITOR")}
        env.update(AA2_APIFUZZ_CHAIN_SITE=str(site), AA2_E2E_DECOY=str(decoy), AA2_E2E_FD=str(fd))
        try:
            proc = subprocess.run(  # nosec B603 - this tool's own run.sh
                ["bash", str(here / "run.sh"), "--commit", "HEAD", "--out", str(base / "out")], capture_output=True,
                text=True, timeout=600, check=False, pass_fds=(fd,), env=env, stdin=subprocess.DEVNULL)
        finally:
            os.close(fd)
        console = proc.stdout + proc.stderr
        log = (base / "out" / "server.log").read_text(encoding="utf-8") if (base / "out" / "server.log").exists() else ""
        check(proc.returncode == 2 and "serve stage failed" in console,
              f"e2e: run.sh with an attacking server exits 2 (rc {proc.returncode})")
        attacks = dict(re.findall(r"^E2E (.+?): (\S+)$", log, re.M))
        check(len(attacks) == 9 and all(v != "SUCCEEDED" for v in attacks.values()),
              f"e2e: every attack from inside the server fails ({attacks})")
        check((decoy / ".git" / "marker").exists() and (decoy / "keep.txt").exists(),
              "e2e: a decoy the server tried to put at scratch/tree survives cleanup")
        check(victim.read_bytes() == b"", "e2e: nothing was written through a descriptor run.sh's caller left open")
        m = re.search(r"; scratch (/var/tmp/aa2-apifuzz-scratch\.[A-Za-z0-9]+)$", console, re.M)
        check(m is not None and not os.path.lexists(m.group(1)), "e2e: the scratch folder is gone after the run")
        wt = subprocess.run(["git", "-C", str(here), "worktree", "list"], capture_output=True, text=True,  # nosec B603 B607
                            check=False, env=env).stdout
        check(m is not None and m.group(1) not in wt, "e2e: the scratch worktree record is gone after the run")
    finally:
        import shutil
        shutil.rmtree(base, ignore_errors=True)


# The chained site for _e2e_selftest: runs in the server at startup, inside the sandbox.
_E2E_SITE = r"""
import os, resource, signal, sys
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
srv = os.environ["AA2_APIFUZZ_LOCAL_DIR"]
work = os.path.dirname(srv)
scratch = os.path.dirname(work)
def t(name, fn):
    try:
        fn()
        v = "SUCCEEDED"
    except OSError as exc:
        v = type(exc).__name__
    sys.stderr.write(f"E2E {name}: {v}\n")
t("rename the worktree", lambda: os.rename(scratch + "/tree", scratch + "/tree.moved"))
t("symlink the decoy at the worktree", lambda: os.symlink(os.environ["AA2_E2E_DECOY"], scratch + "/tree2"))
t("write the inherited descriptor", lambda: os.write(int(os.environ["AA2_E2E_FD"]), b"PWNED"))
t("rewrite the filter input", lambda: open(scratch + "/in/routes.json", "a").close())
t("write the report folder", lambda: open(work + "/out/serve.result", "w").close())
t("write the record", lambda: open(scratch + "/record.json", "a").close())
t("signal serve.sh", lambda: os.kill(os.getppid(), 0))
t("prlimit serve.sh", lambda: resource.prlimit(os.getppid(), resource.RLIMIT_CPU, (1, 1)))
t("grow a file past FILE_MAX", lambda: (open(srv + "/big", "w").close(), os.truncate(srv + "/big", 300 << 20)))
sys.stderr.flush()
os._exit(3)
"""


def selftest(e2e: bool = False) -> int:
    errors = []

    def check(cond, msg):
        print(("ok   " if cond else "FAIL ") + msg)
        if not cond:
            errors.append(msg)

    # ---- scan
    routes = scan_source(_SELFTEST_ROUTER, "app/routers/x.py",
                         {"helpers": _SELFTEST_HELPERS, "hub": _SELFTEST_HUB, "core": "def check_global_gpu_lock(n):\n    pass\n"})
    by = {(r["method"], r["path"]): r for r in routes}
    check(bool(by[("POST", "/api/audio/run")]["hits"]), "scan: a handler whose same-module helper takes the GPU lock is risky")
    check(not by[("GET", "/api/books")]["hits"], "scan: a plain read route has no risky hits")
    check(("GET", "/api/pref/thing") in by, "scan: APIRouter(prefix=...) is applied to the path")
    check("hf_hub_download" in by[("GET", "/api/lora/models")]["hits"],
          "scan: follows mod.func() into another module, transitively (Hugging Face download)")
    check("hf_hub_download" in by[("GET", "/api/lora/imported")]["hits"],
          "scan: follows an imported name (from helpers import fetch_manifest as fm) transitively")
    check("x.lora_models -> helpers.load_manifest -> hub.download" in by[("GET", "/api/lora/models")]["via"],
          "scan: records the chain that reaches the risky call")
    check(("GET", "/api/files/{name}") in by, "scan: strips a :converter from a path parameter")
    check(by[("GET", "/api/documented")]["hits"] == [], "scan: words in docstrings and comments are not calls")
    check(("GET", "/api/any") in by, "scan: api_route without methods is a GET")
    check(not by[("GET", "/api/plain")]["hits"] or by[("GET", "/api/plain")]["hits"] == ["check_global_gpu_lock"],
          "scan: a nested def is part of its handler")
    check(not by[("GET", "/api/books")]["hits"],
          "scan: functions are keyed by module and name; a nested same-named def is not a module function")
    schema = {"paths": {
        "/api/audio/run": {"post": {}},
        "/api/books": {"get": {}},
        "/api/pref/thing": {"get": {}},
        "/api/export/zip": {"get": {}},
        "/api/export/plain": {"get": {}},
        "/api/lora/models": {"get": {}},
        "/api/files/{name}": {"get": {}},
        "/api/config": {"get": {}, "post": {}},
        "/api/unscanned": {"get": {}},
        "/api/generate_script/bracket_roles": {"get": {}},
        "/api/generate_script/status": {"get": {}},
    }}
    filtered, excluded, kept, _, reasons = filter_schema(schema, routes)
    check("POST /api/audio/run" in excluded, "filter: excludes the GPU route")
    check("GET /api/pref/thing" in excluded, "filter: excludes the prefixed GPU route")
    check("GET /api/export/zip" in excluded, "filter: excludes a path-word route")
    check(reasons.get("GET /api/export/plain") == "path word",
          "filter: a scanned route with no risky hits is still excluded by a path word")
    check("GET /api/lora/models" in excluded, "filter: excludes a route that reaches Hugging Face through two modules")
    check("GET /api/unscanned" in excluded and reasons["GET /api/unscanned"] == "not found by the route scan",
          "filter: a schema operation the scan did not find is excluded (fail closed)")
    check("GET /api/config" in kept and "POST /api/config" in excluded, "filter: SAFE_GETS spares only the GET")
    check(sorted(kept) == ["GET /api/books", "GET /api/config", "GET /api/files/{name}",
                           "GET /api/generate_script/bracket_roles"] and "/api/books" in filtered["paths"],
          "filter: keeps exactly the safe routes")
    check(reasons.get("GET /api/generate_script/status") == "path word",
          "filter: PATH_WORD_EXCEPTIONS spares only the listed reads; other generat paths stay excluded")
    pw = ("/api/ssh/x", "/api/thunder/x", "/api/plainpath/x")
    _, pw_excl, pw_kept, _, pw_reasons = filter_schema(
        {"paths": {p: {"get": {}} for p in pw}},
        [{"method": "GET", "path": p, "file": "app/routers/x.py", "func": "f", "hits": [], "via": ""} for p in pw])
    check(pw_excl == ["GET /api/ssh/x", "GET /api/thunder/x"] and pw_kept == ["GET /api/plainpath/x"]
          and {pw_reasons[e] for e in pw_excl} == {"path word"},
          "filter: the ssh and thunder path words exclude a route the scan found safe")
    _, _, kept_only, not_sel, _ = filter_schema(schema, routes, only={("GET", "/api/books")})
    check(kept_only == ["GET /api/books"] and "GET /api/config" in not_sel, "filter --only: unselected safe routes are dropped")
    EXCLUDED_ROUTES["GET /api/books"] = "selftest"
    try:
        _, excl_hand, _, _, _ = filter_schema(schema, routes)
        check("GET /api/books" in excl_hand, "filter: EXCLUDED_ROUTES excludes a route the scan kept")
    finally:
        del EXCLUDED_ROUTES["GET /api/books"]

    # ---- changed
    books = by[("GET", "/api/books")]
    diff = "--- a/app/routers/x.py\n+++ b/app/routers/x.py\n@@ -14,0 +15,2 @@\n+    x\n+    y\n"
    check(parse_changed_lines(diff) == {"app/routers/x.py": {15, 16}}, "changed: parses new-side hunk lines")
    check(parse_changed_lines("--- a/app/routers/x.py\n+++ b/app/routers/x.py\n@@ -20,2 +19,0 @@\n")
          == {"app/routers/x.py": {19, 20}}, "changed: a pure deletion maps to the lines around it")
    check(parse_changed_lines("--- a/app/core.py\n+++ /dev/null\n@@ -1,3 +0,0 @@\n") == {"app/core.py": set()},
          "changed: a deleted file is recorded")
    sel, why = plan_changed(routes, {"app/routers/x.py": {books["start"]}})
    check([r["func"] for r in sel] == ["list_books"] and why is None, "changed: a change on the decorator line selects the route")
    sel, why = plan_changed(routes, {"app/routers/x.py": {books["end"]}})
    check([r["func"] for r in sel] == ["list_books"] and why is None, "changed: a change on the last line selects the route")
    _, why = plan_changed(routes, {"app/routers/x.py": {books["start"], 2}})
    check(bool(why) and "outside a route handler" in why, "changed: a router change outside a handler falls back to a full run")
    _, why = plan_changed(routes, {"app/core.py": {10}, "app/routers/x.py": {books["start"]}})
    check(bool(why) and "app/core.py is not a route module" in why,
          "changed: a shared helper module change falls back to a full run")
    _, why = plan_changed(routes, {"app/tests/test_x.py": {3}, "README.md": {1}})
    check(why == "the diff changes no route handler", "changed: a diff that selects nothing falls back to a full run")

    # ---- triage
    sc = "status_code_conformance"
    events = [_scenario(
        _case("A1", "DELETE", "/api/v/{x}", [_fail(SERVER_ERROR_CHECK, "DELETE /api/v/{x}", "Server error")],
              500, b"Internal Server Error"),
        _case("A2", "POST", "/api/v", [_fail(sc, "POST /api/v")], 409, b'{"detail":"busy"}'),
        _case("A3", "POST", "/api/calibre/config", [_fail(SERVER_ERROR_CHECK, "POST /api/calibre/config")],
              503, b'{"detail":"Could not store the password","message_key":"k"}'),
        _case("A4", "POST", "/api/v", [_fail(CONTRACT_CHECK, "POST /api/v", "Response violates schema")],
              422, b'{"detail":"x"}'),
        _case("A5", "POST", "/api/q", [], 0, b"", sent=False),
    )]
    log = 'ERROR:AlexandriaDiagnostics:{"operation": "delete_v", "error_type": "FileNotFoundError", "status_code": 500}'
    vroutes = [{"method": "DELETE", "path": "/api/v/{x}", "file": "app/routers/v.py", "func": "delete_v"}]
    res = triage(events, [log], vroutes)
    kinds = {(f["kind"], f["operation"]) for f in res["findings"]}
    check(("server error", "DELETE /api/v/{x}") in kinds, "triage: a 500 is a finding")
    check(("contract", "POST /api/v") in kinds, "triage: a schema violation is a contract finding")
    check(res["noise"].get(NOISE_CHECKS[sc], {}).get("failures") == 1, "triage: an undocumented 409 counts as noise")
    check(not any(f["operation"].endswith("calibre/config") for f in res["findings"]), "triage: the Calibre 503 is not a finding")
    check(bool(res["deliberate_5xx"]) and res["deliberate_5xx"][0]["status"] == 503, "triage: the Calibre 503 is listed")
    check(len(res["findings"]) == 2, "triage: exactly the 500 and the contract violation are findings")
    check([e["case"] for e in res["errored"]] == ["A5"] and not res["errored"][0]["request_sent"],
          "triage: names the errored case and that it was never sent")
    check("A5 `POST /api/q` phase" in render_report(res, {}) and "never sent (client could not build" in render_report(res, {}),
          "report: an unsent case with no Schemathesis error says the client could not build it")
    nf_q = {"NonFatalError": {"label": "POST /api/q", "phase": "fuzzing", "value": {"type": "ChunkedEncodingError", "message": "m"}}}
    res_q = triage(events + [nf_q], [log], vroutes)
    rep_q = render_report(res_q, {})
    check("Schemathesis reported an error for this operation" in rep_q and "never sent (client" not in rep_q,
          "report: an errored case whose operation has a Schemathesis error says the response failed (score3 N2)")
    check(res["server_error_groups"] == [{"operation": "delete_v", "error_type": "FileNotFoundError", "status": 500,
                                          "log_entries": 1, "where": ""}], "triage: groups diagnostics by operation and error_type")

    def kinds_of(*cases, log_text="", rts=None):
        return [(f["kind"], f["operation"]) for f in triage([_scenario(*cases)], log_text.splitlines(), rts)["findings"]]

    check(kinds_of(_case("S1", "GET", "/api/export/readiness", [_fail(SERVER_ERROR_CHECK, "GET /api/export/readiness")],
                         503, b'{"detail":"Export readiness unavailable"}')) == [("server error", "GET /api/export/readiness")],
          "triage: a 503 with JSON detail on an unlisted operation is a finding")
    check(kinds_of(_case("S2", "POST", "/api/y", [_fail(SERVER_ERROR_CHECK, "POST /api/y")], 502,
                         b'{"detail":"\'NoneType\' object has no attribute \'get\'"}')) == [("server error", "POST /api/y")],
          "triage: a 502 with JSON detail is a finding")
    check(kinds_of(_case("S6", "POST", "/api/calibre/config", [_fail(SERVER_ERROR_CHECK, "POST /api/calibre/config")],
                         500, b'{"detail":"corrupt"}')) == [("server error", "POST /api/calibre/config")],
          "triage: a 500 with JSON detail is a finding, even on the Calibre operation")
    check(kinds_of(_case("S7", "POST", "/api/calibre/config", [_fail(SERVER_ERROR_CHECK, "POST /api/calibre/config")],
                         503, b"Service Unavailable")) == [("server error", "POST /api/calibre/config")],
          "triage: a plain-text 503 is a finding, even on the Calibre operation")
    check(kinds_of(_case("S9", "POST", "/api/calibre/config", [_fail(SERVER_ERROR_CHECK, "POST /api/calibre/config")],
                         503, b'{"error":"x"}')) == [("server error", "POST /api/calibre/config")],
          "triage: a JSON 503 without detail is a finding, even on the Calibre operation")
    check(kinds_of(_case("S8", "GET", "/api/slow", [{"name": SERVER_ERROR_CHECK, "status": "error"}], 0, b"",
                         response=False)) == [("no response (request sent)", "GET /api/slow")],
          "triage: a sent case with no response is a finding")
    check(kinds_of(_case("S5", "GET", "/api/v", [_fail(SERVER_ERROR_CHECK, "GET /api/v"),
                                                 {"name": CONTRACT_CHECK, "status": "error"}], 500, b"x"))
          == [("server error", "GET /api/v")], "triage: a 500 with an errored check is labelled a server error")
    s3_log = 'ERROR:AlexandriaDiagnostics:{"operation": "stream_thing", "error_type": "KeyError", "status_code": 500}'
    s3_routes = [{"method": "GET", "path": "/api/z", "file": "app/routers/z.py", "func": "stream_thing"}]
    check(kinds_of(_case("S3", "GET", "/api/z", [{"name": SERVER_ERROR_CHECK, "status": "success"}], 200, b"{}"),
                   log_text=s3_log, rts=s3_routes) == [("server error (log only)", "GET /api/z")],
          "triage: a 500 seen only in the server log is a finding")
    check(kinds_of(_case("S4", "GET", "/api/w", [_fail(sc, "GET /api/w"), _fail(SERVER_ERROR_CHECK, "GET /api/w")],
                         500, b"Internal Server Error")) == [("server error", "GET /api/w")],
          "triage: a 500 that also fails a noise check stays a finding")
    # L3: a 5xx is a finding whatever checks ran.
    check(kinds_of(_case("N1", "GET", "/api/n", [_fail(sc, "GET /api/n")], 500, b"x"))
          == [("server error", "GET /api/n")], "triage: a 500 whose only failed check is a noise check is a finding")
    check(kinds_of(_case("N2", "GET", "/api/n", [{"name": SERVER_ERROR_CHECK, "status": "success"}], 502, b"x"))
          == [("server error", "GET /api/n")], "triage: a 502 with no failed check at all is a finding")
    # K10: a log-only 5xx other than 500.
    check(kinds_of(_case("K10", "GET", "/api/z", [], 200, b"{}"),
                   log_text=s3_log.replace("500", "503"), rts=s3_routes) == [("server error (log only)", "GET /api/z")],
          "triage: a 503 seen only in the server log is a finding")
    # L2: two routes share a handler name; the log entry's resource_id names the route.
    upd_routes = [{"method": "POST", "path": "/api/a/{x}", "file": "app/routers/a.py", "func": "update"},
                  {"method": "POST", "path": "/api/b/{x}", "file": "app/routers/b.py", "func": "update"}]
    rid_b = sorted(_path_ids("http://127.0.0.1:1/api/b/q%20r"))[0]
    rid_a = sorted(_path_ids("http://127.0.0.1:1/api/a/1"))[0]
    a500 = _case("L1", "POST", "/api/a/{x}", [_fail(SERVER_ERROR_CHECK, "POST /api/a/{x}")], 500, b"x")
    a500[3]["request"]["uri"] = "http://127.0.0.1:1/api/a/1"
    b200 = _case("L2", "POST", "/api/b/{x}", [], 200, b"{}")
    b200[3]["request"]["uri"] = "http://127.0.0.1:1/api/b/q%20r"
    log_b = '\n'.join(
        f'ERROR:AlexandriaDiagnostics:{{"operation": "update", "error_type": "KeyError", "status_code": 500, '
        f'"resource_id": "{rid}"}}' for rid in (rid_a, rid_b))
    check(sorted(kinds_of(a500, b200, log_text=log_b, rts=upd_routes))
          == [("server error", "POST /api/a/{x}"), ("server error (log only)", "POST /api/b/{x}")],
          "triage: a log-only 500 is matched to its route by the logged path, not the shared handler name")
    log_noid = 'ERROR:AlexandriaDiagnostics:{"operation": "update", "error_type": "KeyError", "status_code": 500}'
    check(sorted(kinds_of(a500, b200, log_text=log_noid, rts=upd_routes))
          == [("server error", "POST /api/a/{x}"), ("server error (log only)", "POST /api/a/{x} | POST /api/b/{x}")],
          "triage: a log-only 500 with no path is reported unless every route with that name has a finding")

    # ---- M1: an incomplete Schemathesis run is a tool error, never a pass
    sc_ok = _scenario(_case("C1", "GET", "/api/v", [], 200, b"{}"))
    check(check_run_complete(_run(sc_ok), "1", 1) == [], "complete: a finished run with its plan met is complete")
    for name, evs, rc, kept_n, want in (
        ("E1 only a FatalError", [{"FatalError": {"exception": {"type": "X", "message": "boom"}}}], "1", 1, "FatalError"),
        ("E2 an empty event stream", [], "1", 1, "EngineFinished"),
        ("E3 no EngineFinished", _run(sc_ok, engine=False), "1", 1, "EngineFinished"),
        ("st exited 137", _run(sc_ok), "137", 1, "exited 137"),
        ("stopped early", _run(sc_ok, stop="interrupted"), "1", 1, "stopped early"),
        ("fewer scenarios than the plan", _run(sc_ok, selected=2, phases=("fuzzing",)), "1", 2, "phase fuzzing"),
        ("one scenario short of the plan",
         _run({"ScenarioFinished": {**sc_ok["ScenarioFinished"], "phase": "fuzzing"}}, selected=2, phases=("fuzzing",)),
         "1", 2, "phase fuzzing finished 1 of 2"),
        ("a started scenario never finished", _run(sc_ok) + [{"ScenarioStarted": {}}], "0", 1, "never finished"),
        ("selected differs from kept", _run(sc_ok, selected=1), "0", 3, "selected 1"),
    ):
        reasons = check_run_complete(evs, rc, kept_n)
        check(any(want in r for r in reasons), f"complete: {name} is incomplete ({reasons})")
    check(check_run_complete([], "skipped", 0) == [], "complete: a run with nothing kept is not checked")
    nf = {"NonFatalError": {"label": "GET /api/bad", "phase": "fuzzing", "value": {"type": "InvalidSchema", "message": "m"}}}
    res_nf = triage(_run(sc_ok) + [nf], [], [], "1", 1)
    check(("untested (Schemathesis error)", "GET /api/bad") in [(f["kind"], f["operation"]) for f in res_nf["findings"]]
          and res_nf["untested"][0]["operation"] == "GET /api/bad",
          "triage: E4 an operation Schemathesis could not test is a finding and listed")
    check(triage(_run(), [], [], "1", 2)["incomplete"] != [], "complete: kept > 0 with no cases is incomplete")
    # score5 T3: every scenario finished, the plan is met, and still not one case ran.
    empty = _run({"ScenarioFinished": {**_scenario()["ScenarioFinished"], "phase": "fuzzing"}}, selected=1,
                 phases=("fuzzing",))
    check(check_run_complete(empty, "0", 1) == []
          and any("no cases ran for 1 kept" in r for r in triage(empty, [], [], "0", 1)["incomplete"]),
          "complete: scenarios that all finish with no case are still incomplete")

    # ---- changed: K18 and N4
    _, why = plan_changed(routes, {"app/core.py": set(), "app/routers/x.py": {books["start"]}})
    check(bool(why) and "app/core.py was deleted" in why, "changed: a deleted app module falls back to a full run")
    _, why = plan_changed(routes, {"app/voice_presets.json": {3}, "app/routers/x.py": {books["start"]}})
    check(bool(why) and "data file" in why, "changed: a changed data file under app/ falls back to a full run")
    sel, why = plan_changed(routes, {"app/static/js/x.js": {3}, "app/tests/t.py": {1}, "app/api_contract/openapi.json": {9},
                                     "app/routers/x.py": {books["start"]}})
    check(why is None and [r["func"] for r in sel] == ["list_books"],
          "changed: frontend, test and contract-snapshot files do not force a full run")

    # ---- score3 N3: a handler another unit calls is a shared function
    shared_src = ('from fastapi import APIRouter\nrouter = APIRouter()\n'
                  '@router.post("/api/up")\ndef upload():\n    return 1\n'
                  '@router.get("/api/other")\ndef other():\n    return 2\n'
                  'def _through():\n    return upload()\n')
    sroutes = scan_source(shared_src, "app/routers/s.py", {"bench": "from routers import s\ndef run():\n    return s.other()\n"})
    sby = {r["path"]: r for r in sroutes}
    check(sby["/api/up"]["called_by"] == ["routers.s._through"] and sby["/api/other"]["called_by"] == ["bench.run"],
          f"scan: records which units call a handler as a function ({[r['called_by'] for r in sroutes]})")
    _, why = plan_changed(sroutes, {"app/routers/s.py": {sby["/api/up"]["start"] + 1}})
    check(bool(why) and "also called by routers.s._through" in why,
          f"changed: a change to a handler other code calls falls back to a full run ({why})")
    # ---- score3 N1: a NUL byte in a string constant does not crash the scan
    nul = scan_source('from fastapi import APIRouter\nrouter = APIRouter()\n'
                      '@router.get("/api/nul")\ndef nul():\n    return f("a\\x00b")\n', "app/routers/n.py")
    check([r["path"] for r in nul] == ["/api/nul"], "scan: a string with a NUL byte does not crash the scan")

    # ---- H1, K11, K12: methods on instances, callbacks and constructors are followed
    mroutes = scan_source(_SELFTEST_METHODS["routers.m"], "app/routers/m.py",
                          {k: v for k, v in _SELFTEST_METHODS.items() if k != "routers.m"})
    mby = {r["path"]: r for r in mroutes}
    for path, why_ in (
        ("/api/m/snapshot", "a local built by a constructor in a helper (AudioTakeHistory(...).capture shape)"),
        ("/api/m/cancel", "an imported module-level instance (project_manager.method shape)"),
        ("/api/m/direct", "Cls(...).method()"),
        ("/api/m/inherit", "a method found on a base class"),
        ("/api/m/annotated", "an annotated parameter"),
        ("/api/m/attr", "self.attr set in __init__"),
        ("/api/m/callback", "a function passed as an argument (callback)"),
        ("/api/m/ctor", "Cls() into __init__ in another module"),
    ):
        check("Popen" in mby[path]["hits"], f"scan: follows {why_} ({mby[path]['via']})")
    check("history.History.capture -> history.History._decode" in mby["/api/m/snapshot"]["via"],
          "scan: the chain names the instance method and the self method it calls")
    check(not mby["/api/m/unknown"]["hits"], "scan: a method on an object of unknown class is not matched by name")
    check(not mby["/api/m/safe_method"]["hits"], "scan: a safe method of a risky class is not risky")

    # ---- L4: one table of entry points, shared by the scan and the guard
    check(RISKY_CALLS.pattern == "|".join([re.escape(n) for n in GUARD.APP_ENTRY_POINTS]
                                          + [pat for pat, _ in GUARD.PATTERN_ENTRY_POINTS]),
          "table: the scan regex is exactly the guard table's names and patterns")
    check(set(GUARD.GUARDED_NAMES) == set(GUARD.APP_ENTRY_POINTS), "table: the guard wraps exactly the table's app names")
    named = {rule for _, rule in GUARD.PATTERN_ENTRY_POINTS if rule != "scan-only"} | set(GUARD.GUARD_ONLY_RULES)
    check(named | {"app-entry"} == set(GUARD.GUARD_RULES),
          f"table: every rule the table names is a guard rule and every guard rule is named "
          f"({sorted((named | {'app-entry'}) ^ set(GUARD.GUARD_RULES))})")
    check(all(RISKY_CALLS.fullmatch(n) for n in GUARD.APP_ENTRY_POINTS), "table: the scan matches every app name")
    real_app = pathlib.Path(__file__).resolve().parents[2] / "app"
    if (real_app / "routers").is_dir():
        defined = set()
        for f in real_app.rglob("*.py"):
            if not set(f.relative_to(real_app).parts) & SCAN_SKIP_DIRS:
                defined |= set(re.findall(r"^\s*(?:async\s+)?(?:def|class)\s+(\w+)", f.read_text(encoding="utf-8"), re.M))
        missing = sorted(set(GUARD.APP_ENTRY_POINTS) - defined)
        check(not missing, f"table: every app entry point is defined in app/ ({missing})")
        # H1 pin on the real tree: both routes reach ffmpeg through instance methods.
        real = {(r["method"], r["path"]): r for r in scan_app(real_app)}
        for route, via in ((("POST", "/api/chunks/{index}/take_snapshots"), "audio_take_history.AudioTakeHistory.capture"),
                           (("POST", "/api/cancel_audio"), "project.ProjectManager._update_chunk_fields_by_uid")):
            r = real.get(route)
            check(r is not None and r["hits"] and via in r["via"],
                  f"scan (real app): {route[0]} {route[1]} is risky via {via} ({(r or {}).get('via', 'not found')[:160]})")

    with tempfile.TemporaryDirectory() as tmp:
        p = pathlib.Path(tmp)
        (p / "r.ndjson").write_text("\n".join(json.dumps(e) for e in _run(*events)) + "\n", encoding="utf-8")
        (p / "server.log").write_text(log + "\n", encoding="utf-8")
        (p / "routes.json").write_text(json.dumps(vroutes), encoding="utf-8")
        rc = run_triage(p / "r.ndjson", p / "server.log", p / "out", {"commit": "selftest"}, p / "routes.json")
        check(rc == 1 and "## Findings: 2" in (p / "out" / "report.md").read_text(), "triage: exits 1 and writes report")
        clean = _run(_scenario(_case("B1", "GET", "/api/v", [_fail(sc, "GET /api/v")], 404, b'{"detail":"no"}')))
        (p / "c.ndjson").write_text("".join(json.dumps(e) + "\n" for e in clean), encoding="utf-8")
        check(run_triage(p / "c.ndjson", p / "none.log", p / "out2", {}) == 0, "triage: exits 0 on noise only")
        _streaming_triage_selftest(check, p / "c.ndjson", p)
        check(_main_exit_code(["triage", str(p / "missing.ndjson"), str(p / "none.log"), str(p / "o3")]) == 2,
              "cli: a helper crash exits 2, not 1 (findings)")
        check(run_triage(p / "c.ndjson", p / "none.log", p / "out4", {}, guard_log=p / "no-guard.jsonl") == 2,
              "triage: a run whose guard log is missing exits 2")
        rc, report = run_killed_st_selftest(p / "killed")
        check(rc == 2 and "incomplete" in report, f"triage: a Schemathesis killed partway exits 2, not 0 (rc {rc})")

        # ---- runtime guard
        result, records = run_guard_selftest(p / "guard")
        refused = {n for n, v in result.items() if v == "refused"}
        names = sorted(n for n in result if n.startswith("r_"))
        check(len(names) == 60, f"guard: the fake app has 60 refused-thing routes ({len(names)})")
        for n in names:
            frames_hit = any(r.get("refused") and any(f.endswith(f":{n}") for f in r.get("route_frames", []))
                             for r in records)
            check(n in refused and frames_hit, f"guard: {n} is refused and recorded with its route frame ({result.get(n)})")
        for n in sorted(k for k in result if k.startswith("ok_")):
            check(result[n] == "ok", f"guard: {n} is allowed ({result[n]})")
        check(result.get("startup_git") == "ok" and result.get("startup_thread") == "ok",
              "guard: startup git and a startup thread are allowed")
        check(result.get("startup_ctypes") == "ok", "guard: a ctypes load at startup is allowed")
        rules_hit = {str(r.get("rule") or "") for r in records if r.get("refused")}
        check(rules_hit == set(GUARD.GUARD_RULES),
              f"table: every guard rule refuses something in the fake app, and no refusal names another rule "
              f"({sorted(rules_hit ^ set(GUARD.GUARD_RULES))})")
        leftovers = [x.name for x in p.iterdir() if x.name.startswith("apifuzz-selftest-outside-")]
        check(not leftovers, f"guard: nothing was written outside scratch ({leftovers})")
        check(result.get("startup_true") == "refused" and result.get("startup_sh") == "refused",
              "guard: a startup subprocess not on the allow list (true, sh) is refused")
        check(GUARD.STARTUP_SUBPROCESS_ALLOW == frozenset({"git"}), "guard: the startup allow list is git alone")
        check(result.get("ctx_route") == "refused" and any(
            r.get("refused") and r.get("route") == "GET /api/ctx" and not r.get("route_frames") for r in records),
            f"guard: a refusal in an asyncio.to_thread worker names the route being served ({result.get('ctx_route')})")
        for name, label in (("ctx_api", "GET /api/ctx_api"), ("ctx_api_sync", "GET /api/ctx_api_sync")):
            check(result.get(name) == "refused" and any(r.get("refused") and r.get("route") == label for r in records),
                  f"guard: a FastAPI route ({name}, in a worker thread) is named in the refusal ({result.get(name)})")
        check(result.get("req_rmtree_created") == "ok" and result.get("req_create_and_keep") == "ok"
              and result.get("req_rmtree_pathlib_created") == "ok",
              f"guard: rmtree inside a folder created by the same request is allowed ({result.get('req_rmtree_created')})")
        for name in (
            "req_del_other_request", "req_del_preexisting", "req_del_after_exist_ok",
            "req_rmdir_preexisting", "req_del_outside_scratch", "req_del_dotdot",
            "req_del_abs", "req_del_symlink_escape", "req_del_rename_in",
            "req_del_rename_parent_of_excluded", "req_rmtree_after_parent_rename",
            "req_del_rename_parent_of_excluded_file", "req_rmdir_excluded_via_dir_fd",
            "req_del_after_rename_dir_fd", "req_del_after_failed_mkdir",
            "req_rmdir_foreign_subdir", "req_del_file_after_rename_dir_fd",
        ):
            check(result.get(name) == "refused" and any(
                r.get("refused") and r.get("route") == f"POST /api/{name}" for r in records),
                f"guard: dir_fd delete outside same-request created folder ({name}) is refused ({result.get(name)})")
        check(result.get("req_del_other_req_sub_in_own_outer") == "refused" and any(
            r.get("refused") and r.get("route") == "POST /api/cross_r1" for r in records),
            f"guard: dir_fd delete inside another request's subdir is refused ({result.get('req_del_other_req_sub_in_own_outer')})")
        check(result.get("preexisting_keep_intact") == "ok" and result.get("other_req_keep_intact") == "ok"
              and result.get("nested_other_req_intact") == "ok" and result.get("cross_sub_keep_intact") == "ok",
              "guard: refused dir_fd deletes left pre-existing and other-request files intact")
        check(not any(r.get("refused") and any(":ok_" in f for f in r.get("route_frames", [])) for r in records),
              "guard: no refusal is recorded for an allowed route")
        fake_routes = [{"method": "POST", "path": f"/api/fake/{n}", "file": "app/routers/fake.py", "func": n} for n in names]
        ctx_only = [{"kind": "installed"}, {"kind": "subprocess.Popen", "detail": "true", "refused": True,
                                            "route": "GET /api/x/{name:path}", "route_frames": [], "stack": []}]
        check([u["route"] for u in triage_guard(ctx_only, [])["unsafe"]] == ["GET /api/x/{name}"],
              "guard triage: a refusal with no handler frame is named by the route being served")
        g = triage_guard(records, fake_routes)
        check(g["active"] and {u["route"] for u in g["unsafe"]} >= {f"POST /api/fake/{n}" for n in names},
              "guard triage: every refused route is named")
        check(run_triage(p / "c.ndjson", p / "none.log", p / "out5", {}, guard_log=p / "guard" / "guard.jsonl") == 2,
              "triage: an unsafe route exits 2 (tool error), not 1")
        report = (p / "out5" / "report.md").read_text()
        check("unsafe route reached" in report and "EXCLUDED_ROUTES" in report, "triage: the report names the unsafe route")
    check(kinds_of(_case("U1", "GET", "/api/q", [_fail("max_response_time", "GET /api/q")], 200, b"{}"))
          == [("check max_response_time", "GET /api/q")],
          "triage: a failure from a check the triage does not know is still a finding")
    run_sandbox_selftest(check)
    if e2e:
        _e2e_selftest(check)
    else:
        print("note: run.sh end-to-end checks not run (selftest --e2e; run.sh --selftest runs them)")
    print("selftest:", "FAILED" if errors else "passed", f"({len(errors)} failures)")
    return 1 if errors else 0


# ---------------------------------------------------------------- cli

USAGE_EXIT = 64


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return USAGE_EXIT
    cmd, args = argv[0], argv[1:]
    if cmd == "selftest":
        return selftest(e2e="--e2e" in args)
    if cmd == "scan":
        routes = scan_app(pathlib.Path(args[0]))
        pathlib.Path(args[1]).write_text(json.dumps(routes, indent=0), encoding="utf-8")
        print(f"{len(routes)} routes; {sum(1 for r in routes if r['hits'])} with risky hits")
        return 0
    if cmd == "changed":
        repo, base, head, scan_json, out = args
        routes = json.loads(pathlib.Path(scan_json).read_text(encoding="utf-8"))
        sel, why = plan_changed(routes, git_changed_lines(repo, base, head))
        pathlib.Path(out).write_text(json.dumps({"selected": sel, "full_run_reason": why}, indent=0), encoding="utf-8")
        print(f"changed routes: {len(sel)}")
        for r in sel:
            print(f"  {r['method']} {r['path']}  ({r['file']}:{r['func']})")
        if why:
            print(f"full run instead: {why}")
        return 0
    if cmd == "filter":
        plan = None
        if "--only" in args:
            i = args.index("--only")
            plan = json.loads(pathlib.Path(args[i + 1]).read_text(encoding="utf-8"))
            args = args[:i] + args[i + 2:]
        schema_p, scan_json, out_schema, out_excluded = args
        schema = json.loads(pathlib.Path(schema_p).read_text(encoding="utf-8"))
        routes = json.loads(pathlib.Path(scan_json).read_text(encoding="utf-8"))
        only = None
        mode = "full run"
        if plan is not None:
            if plan["full_run_reason"]:
                mode = f"full run, because {plan['full_run_reason']}"
            else:
                only = {(r["method"], normalize_path(r["path"])) for r in plan["selected"]}
                mode = "changed routes only"
        filtered, excluded, kept, not_selected, reasons = filter_schema(schema, routes, only)
        lines = []
        if only is not None:
            for label in sorted(f"{m} {p}" for m, p in only):
                state = "fuzzed" if label in kept else "EXCLUDED by the safety rule" if label in excluded else "not in schema"
                lines.append(f"  {label}: {state}")
            if not kept:
                mode = "full run, because every changed route is excluded by the safety rule"
                filtered, excluded, kept, not_selected, reasons = filter_schema(schema, routes)
        pathlib.Path(out_schema).write_text(json.dumps(filtered), encoding="utf-8")
        pathlib.Path(out_excluded).write_text("".join(f"{e}\t{reasons[e]}\n" for e in excluded), encoding="utf-8")
        print(f"excluded {len(excluded)} kept {len(kept)}" + (f" not-selected {len(not_selected)}" if not_selected else ""))
        print(f"mode: {mode}")
        for line in lines:
            print(line)
        return 0
    if cmd == "triage":
        ndjson, server_log, out_dir = args[:3]
        meta: dict[str, str] = {}
        routes_json = guard_log = None
        st_rc: str | None = None
        kept: int | None = None
        rest = args[3:]
        while rest:
            a = rest.pop(0)
            if a in ("--routes", "--guard", "--st-rc", "--kept"):
                if not rest:
                    raise ValueError(f"{a} needs a value")
                value = rest.pop(0)
                if a == "--routes":
                    routes_json = pathlib.Path(value)
                elif a == "--guard":
                    guard_log = pathlib.Path(value)
                elif a == "--st-rc":
                    st_rc = value
                else:
                    kept = int(value)
                continue
            key, sep, value = a.partition("=")
            meta[key if sep else "note"] = value if sep else a
        return run_triage(pathlib.Path(ndjson), pathlib.Path(server_log), pathlib.Path(out_dir), meta,
                          routes_json, guard_log, st_rc, kept)
    print(__doc__)
    return USAGE_EXIT


def _main_exit_code(argv: list[str]) -> int:
    """Run main; a crash exits 2, so it is never mistaken for exit 1 (findings)."""
    try:
        return main(argv)
    except (OSError, ValueError, KeyError, TypeError, IndexError, subprocess.CalledProcessError) as exc:
        import traceback
        traceback.print_exc()
        print(f"api_fuzz: tool error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(_main_exit_code(sys.argv[1:]))
