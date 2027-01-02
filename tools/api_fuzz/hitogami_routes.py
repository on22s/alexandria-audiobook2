"""The rule tables, the route scan, the changed-route plan and the schema filter of api_fuzz.py.

RISKY_CALLS and the tables under it decide which routes are safe to fuzz. The
guard and sandbox modules are loaded here once, by path, for every module that
needs them.
"""

from __future__ import annotations

import ast
import collections
import importlib.util
import json
import os
import pathlib
import re
import subprocess  # nosec B404 - runs git with a fixed argument list
import sys
import tempfile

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
PATH_WORD_EXCEPTIONS = {"GET /api/generate_script/bracket_roles", "GET /api/generate_script/pov_sections",
                        "GET /api/generate_script/preflight/{job_id}"}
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

def _get_header_path(name: str) -> str:
    """The path in a `---` or `+++` line, without the quoting that git adds.

    Git ends a name that holds a space with a tab. It quotes a name that holds a
    quotation mark, a backslash, a control character or, by default, any non-ASCII
    character. `git diff -z` still quotes these lines, and core.quotePath=false
    only stops the quoting of non-ASCII names.
    """
    name = name.removesuffix("\t")
    if not name.startswith('"'):
        return name
    return name[1:-1].encode().decode("unicode_escape").encode("latin-1").decode("utf-8", errors="replace")


def parse_changed_lines(diff_text: str) -> dict[str, set[int]]:
    """Map each file in a `git diff -U0` to the new-side lines its hunks touch.

    A pure deletion touches no new line, so it is recorded as the line it sits
    after (and the one following), which is inside the handler it was cut from.
    A deleted file maps to an empty set.
    """
    changed: dict[str, set[int]] = collections.defaultdict(set)
    current = None
    old = None
    body = 0  # lines left in this hunk: file content, which can look like a header (a binary file holds anything)
    for line in diff_text.split("\n"):  # git ends a line only here; splitlines() also breaks at \r and \f
        if body:
            if not line.startswith("\\"):  # git's own "\ No newline at end of file" is not counted
                body -= 1
            continue
        if line.startswith("--- "):
            source = _get_header_path(line[4:])
            old = source[2:] if source.startswith("a/") else None
            continue
        if line.startswith("+++ "):
            target = _get_header_path(line[4:])
            current = target[2:] if target.startswith("b/") else None
            if current is None and old:
                changed[old] = set()  # deleted file: no new-side line
            continue
        m = re.match(r"@@ -\d+(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", line)
        if m:
            start, count = int(m.group(2)), int(m.group(3) or "1")
            body = int(m.group(1) or "1") + count
            if not current:
                continue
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
    """The changed lines of every file under app/ between two commits.

    --text keeps a binary file in the diff, so plan_changed still sees that it
    changed. Its bytes need not be UTF-8, and nothing here reads them.
    """
    diff = subprocess.run(  # nosec B603 B607 - fixed git argv, no shell
        ["git", "-C", repo, "diff", "-U0", "--text", "--no-color", "--no-ext-diff", "--no-renames", base, head, "--", "app"],
        check=True, capture_output=True,
    ).stdout
    return parse_changed_lines(diff.decode("utf-8", errors="replace"))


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
