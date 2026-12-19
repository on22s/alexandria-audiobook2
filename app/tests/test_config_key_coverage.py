"""Every config-section key the app reads must be declared on its model.

#2335: review read `generation.review_batch_size`, but `GenerationConfig` did
not declare it, so every Settings save silently dropped the saved value.

The scan is AST and name based. It reports these reads as a key on a section:

* `<name>.get("key")` and `<name>.get(key="key")` where `<name>` is one of the
  variables the app binds a config section to (`generation_config`, `tts_cfg`,
  an LLM `profile`, ...).
* `<name>["key"]` for those names, except `profile`: it is also the runtime
  wrapper from `llm_provider` carrying `config`/`is_remote`, so it is followed
  only through `.get`. (`profile["config"]` and `profile["is_remote"]` are not
  config keys.)
* A chained section access on a config-like receiver (`config`, `cfg`,
  `*_config`, `*_cfg`, or `load_app_config(...)`):
  `(config.get("generation") or {}).get("key")`, `config["generation"]["key"]`,
  `config.get("generation")["key"]`. Unrelated receivers such as
  `result.get("tts", {}).get("rtf")` are ignored.
* A plain alias in lexical scope: `g = config["generation"]` (or
  `config.get("generation")`), after which `g.get("key")` and `g["key"]` are
  generation reads in that scope and closures inside it, unless shadowed by a
  parameter, comprehension target, or non-section binding (assignment,
  annotated assignment, walrus, loop/with/except target, or `+=`). Class
  attributes do not leak into nested methods, matching Python scoping.

It does NOT follow a section returned by a function call
(`load_section(config).get("key")`), a name not in `NAME_SECTION` and not a
plain alias, a computed key, or any read that is not a `.get`/subscript on one
of those receivers. Because the rule is name based, a tracked name is assumed
to be its section even where a local variable of that name is something else;
the scan cannot prove otherwise for a function parameter. The documented
exceptions keep the reads the scan does see but that are deliberately not
declared settings.
"""
import ast
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import config_settings
from tests.test_support import app_python_files

APP_DIR = Path(__file__).resolve().parent.parent
SKIPPED_DIRECTORIES = {"tests", "__pycache__"}

SECTION_MODEL = {
    "generation": config_settings.GenerationConfig,
    "tts": config_settings.TTSConfig,
    "llm": config_settings.LLMConfig,
    "llm_local": config_settings.LLMConfig,
    "llm_remote": config_settings.LLMConfig,
}

# Variables the app binds a config section to. Limited to names actually used
# for the section: a key read through some other name is out of scope unless it
# is bound by a plain alias (below). A name can be overloaded (`profile` is also
# the runtime wrapper); that is the cost of a name-based rule.
NAME_SECTION = {
    "generation": "generation", "generation_config": "generation",
    "generation_cfg": "generation", "gen": "generation", "gen_config": "generation",
    "tts": "tts", "tts_config": "tts", "tts_cfg": "tts", "tts_settings": "tts",
    "llm": "llm", "llm_config": "llm", "llm_cfg": "llm", "llm_profile": "llm",
    "profile": "llm", "llm_local": "llm_local", "llm_remote": "llm_remote",
    "local_llm": "llm", "remote_llm": "llm",
}

# `profile` is also a runtime wrapper (`profile["config"]`, `profile["is_remote"]`)
# and a listener dict in one experiment (`profile["leads"]`), so a subscript on
# it is not a config key read. Its `.get` reads are still followed.
SUBSCRIPT_NAME_SECTION = {
    name: section for name, section in NAME_SECTION.items() if name != "profile"}

# (section, key) -> why it is read but deliberately not a declared setting.
DOCUMENTED_EXCEPTIONS = {
    ("generation", "n_ctx"):
        "llama-server /props reply: props['default_generation_settings'], not app config",
    ("generation", "params"):
        "llama-server /props reply: props['default_generation_settings'], not app config",
    ("llm", "concurrency"):
        "benchmark cache stored beside the profile (BENCHMARK_CACHE_KEYS, llm_bench.py)",
    ("llm", "concurrency_for"):
        "benchmark cache stored beside the profile (BENCHMARK_CACHE_KEYS, llm_bench.py)",
    ("llm", "concurrency_environment"):
        "benchmark cache stored beside the profile (BENCHMARK_CACHE_KEYS, llm_bench.py)",
    ("llm", "provider_extra_body_json"):
        "Setup editor helper field, stripped by AppConfig.restore_exact_provider_body",
    ("llm", "provider_extra_body_raw"):
        "Setup editor helper field, stripped by AppConfig.restore_exact_provider_body",
    ("llm", "max_spend_usd"):
        "experiment-only spend cap (audio_judge_probe.py); a Settings save still "
        "drops it, but declaring it would add an app setting - out of scope for #2335",
}


def _constant_string(node):
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _section_string(value):
    return value if value in SECTION_MODEL else None


def _get_key(node):
    """The literal key of a `.get("key")` / `.get(key="key")` call, else None."""
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get"):
        return None
    if node.args:
        return _constant_string(node.args[0])
    for keyword in node.keywords:
        if keyword.arg == "key":
            return _constant_string(keyword.value)
    return None


def _is_config_receiver(node):
    """True when `node` names a root app config dict, not an arbitrary result."""
    if isinstance(node, ast.Name):
        return (node.id in {"config", "cfg"}
                or (node.id.endswith(("_config", "_cfg"))
                    and node.id not in NAME_SECTION))
    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Name):
            return func.id == "load_app_config"
        if isinstance(func, ast.Attribute):
            return func.attr == "load_app_config"
    if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.Or, ast.And)):
        return any(_is_config_receiver(value) for value in node.values)
    return False


def get_receiver_sections(node, aliases, names=NAME_SECTION):
    """Sections the receiver expression denotes, from its own shape only.

    Deliberately does not descend into a call's arguments:
    `use(config.get("generation")).get("x")` reads `x` from whatever `use`
    returned, not from the generation section. Chained `.get(section)` and
    `[section]` lookups only match when the outer receiver is config-like.
    """
    if isinstance(node, ast.Name):
        if node.id in names:
            return {names[node.id]}
        return {aliases[node.id]} if node.id in aliases else set()
    key = _get_key(node)
    if key is not None:
        section = _section_string(key)
        if section and _is_config_receiver(node.func.value):
            return {section}
        return set()
    if isinstance(node, ast.Subscript):
        section = _section_string(_constant_string(node.slice))
        if section:
            return {section} if _is_config_receiver(node.value) else set()
        return get_receiver_sections(node.value, aliases, names)
    if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.Or, ast.And)):
        sections = set()
        for value in node.values:
            sections |= get_receiver_sections(value, aliases, names)
        return sections
    return set()


def _target_names(target):
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, ast.Starred):
        return _target_names(target.value)
    if isinstance(target, (ast.Tuple, ast.List)):
        return [name for element in target.elts for name in _target_names(element)]
    return []


def _param_names(args):
    names = [arg.arg for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs)]
    if args.vararg is not None:
        names.append(args.vararg.arg)
    if args.kwarg is not None:
        names.append(args.kwarg.arg)
    return names


def _is_empty_dict(node):
    return (
        (isinstance(node, ast.Dict) and not node.keys)
        or (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "dict"
            and not node.args
            and not node.keywords
        )
    )


def _single_section(node):
    """The one section a value expression denotes, if it is exactly one."""
    if isinstance(node, ast.Subscript):
        if not _is_config_receiver(node.value):
            return None
        return _section_string(_constant_string(node.slice))
    key = _get_key(node)
    if key is not None:
        if not _is_config_receiver(node.func.value):
            return None
        return _section_string(key)
    if isinstance(node, ast.Name) and node.id in NAME_SECTION:
        return NAME_SECTION[node.id]
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
        sections = set()
        for value in node.values:
            if _is_empty_dict(value):
                continue
            section = _single_section(value)
            if section is None:
                return None
            sections.add(section)
        return next(iter(sections)) if len(sections) == 1 else None
    return None


_COMP_TYPES = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
_FUNC_TYPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
_SCOPE_TYPES = _FUNC_TYPES + (ast.ClassDef,) + _COMP_TYPES


def _header_nodes(node):
    """Expressions on a nested definition evaluated in the enclosing scope."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        items = [*node.decorator_list, *node.args.defaults]
        items.extend(default for default in node.args.kw_defaults if default is not None)
        for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
            if arg.annotation is not None:
                items.append(arg.annotation)
        for arg in (node.args.vararg, node.args.kwarg):
            if arg is not None and arg.annotation is not None:
                items.append(arg.annotation)
        if node.returns is not None:
            items.append(node.returns)
        return items
    if isinstance(node, ast.Lambda):
        items = list(node.args.defaults)
        items.extend(default for default in node.args.kw_defaults if default is not None)
        return items
    if isinstance(node, ast.ClassDef):
        return [*node.decorator_list, *node.bases, *(kw.value for kw in node.keywords)]
    return []


def _iter_comp_walrus_nodes(comp):
    """Yield NamedExpr nodes inside `comp` (and nested comprehensions only)."""
    stack = list(ast.iter_child_nodes(comp))
    while stack:
        node = stack.pop()
        if isinstance(node, ast.NamedExpr):
            yield node
        if isinstance(node, (_FUNC_TYPES, ast.ClassDef)):
            stack.extend(_header_nodes(node))
            continue
        stack.extend(ast.iter_child_nodes(node))


def _declared_names(root_nodes, decl_type):
    """Names declared with `nonlocal` or `global` directly in this scope."""
    names = set()
    stack = list(root_nodes)
    while stack:
        node = stack.pop()
        if isinstance(node, _SCOPE_TYPES):
            continue
        if isinstance(node, decl_type):
            names.update(node.names)
        stack.extend(ast.iter_child_nodes(node))
    return names


def _collect_nonlocal_rebindings(root_nodes):
    """Names declared `nonlocal` and rebound in descendants targeting this scope."""
    rebound = set()
    stack = list(root_nodes)
    while stack:
        node = stack.pop()
        if isinstance(node, _SCOPE_TYPES):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                child_nonlocals = _declared_names(node.body, ast.Nonlocal)
                child_bindings = _collect_scope_bindings(
                    node.body, initial_cancelled=_param_names(node.args))
                rebound.update(child_nonlocals & set(child_bindings))
                nested = _collect_nonlocal_rebindings(node.body)
                bound_locally = set(child_bindings) - child_nonlocals
                rebound.update(nested - bound_locally)
            elif isinstance(node, ast.ClassDef):
                child_nonlocals = _declared_names(node.body, ast.Nonlocal)
                if child_nonlocals:
                    child_bindings = _collect_scope_bindings(node.body)
                    rebound.update(child_nonlocals & set(child_bindings))
                rebound.update(_collect_nonlocal_rebindings(node.body))
            continue
        stack.extend(ast.iter_child_nodes(node))
    return rebound


def _collect_global_rebindings(root_nodes):
    """Names declared `global` and rebound in any nested scope under `root_nodes`."""
    rebound = set()
    stack = list(root_nodes)
    while stack:
        node = stack.pop()
        if isinstance(node, _SCOPE_TYPES):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                child_globals = _declared_names(node.body, ast.Global)
                if child_globals:
                    child_bindings = _collect_scope_bindings(node.body)
                    rebound.update(child_globals & set(child_bindings))
                stack.extend(node.body)
            continue
        stack.extend(ast.iter_child_nodes(node))
    return rebound


def _collect_scope_bindings(root_nodes, initial_cancelled=(), *, include_comp_walrus=True):
    """Collect alias bindings for one lexical scope without leaking child scopes."""
    bindings = {}

    def bind(names, section):
        for name in names:
            bindings.setdefault(name, set()).add(section)

    bind(initial_cancelled, None)
    stack = list(root_nodes)
    while stack:
        node = stack.pop()
        if isinstance(node, _SCOPE_TYPES):
            if isinstance(node, _COMP_TYPES):
                if include_comp_walrus:
                    for walrus in _iter_comp_walrus_nodes(node):
                        bind(_target_names(walrus.target), _single_section(walrus.value))
            else:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    bind([node.name], None)
                stack.extend(_header_nodes(node))
            continue
        if isinstance(node, ast.Assign):
            section = _single_section(node.value)
            for target in node.targets:
                target_section = section if isinstance(target, ast.Name) else None
                bind(_target_names(target), target_section)
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            bind(_target_names(node.target), _single_section(node.value))
        elif isinstance(node, ast.NamedExpr):
            bind(_target_names(node.target), _single_section(node.value))
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            bind(_target_names(node.target), None)
        elif isinstance(node, ast.withitem):
            if node.optional_vars is not None:
                bind(_target_names(node.optional_vars), None)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bind([node.name], None)
        elif isinstance(node, ast.AugAssign):
            bind(_target_names(node.target), None)
        elif isinstance(node, ast.MatchAs) and node.name:
            bind([node.name], None)
        elif isinstance(node, ast.MatchStar) and node.name:
            bind([node.name], None)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            bind([node.rest], None)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias.name == "*":
                    continue
                bind([alias.asname or alias.name.split(".")[0]], None)
        stack.extend(ast.iter_child_nodes(node))
    return bindings


def _resolve_aliases(outer_aliases, bindings):
    resolved = dict(outer_aliases)
    for name, sections in bindings.items():
        if len(sections) == 1 and None not in sections:
            resolved[name] = next(iter(sections))
        else:
            resolved.pop(name, None)
    return resolved


def collect_aliases(tree):
    """Names bound to one section by a plain assignment in module scope.

    `g = config["generation"]` makes a later `g.get(...)`/`g[...]` a generation
    read in that scope. A name bound any other way in the same scope
    (reassigned to a non-section, a loop/with/except target, an augmented
    assignment) is left unaliased: ambiguity could only produce a false
    positive.
    """
    return _resolve_aliases(
        {},
        _collect_scope_bindings(
            tree.body,
            initial_cancelled=_collect_global_rebindings(tree.body),
        ),
    )


def _scan_scope(root_nodes, outer_aliases, enclosing_aliases, filename,
                violations, seen_exceptions, *, module_aliases=None,
                initial_cancelled=(), is_comprehension=False, is_class=False):
    if module_aliases is None:
        module_aliases = {}
    local_globals = (
        set() if is_comprehension else _declared_names(root_nodes, ast.Global)
    )
    bindings = _collect_scope_bindings(
        root_nodes,
        initial_cancelled=initial_cancelled,
        include_comp_walrus=not is_comprehension,
    )
    # `global` declarations bypass enclosing locals and resolve against module
    # aliases; `module_aliases` already cancels names rebound via `global`.
    aliases = _resolve_aliases(outer_aliases, bindings)
    for name in local_globals:
        if name in module_aliases:
            aliases[name] = module_aliases[name]
        else:
            aliases.pop(name, None)
    # In Python, a function's `global` removes the name from enclosing bindings
    # seen by nested scopes, whereas a class body's bindings/declarations never
    # enter enclosing scope for nested defs/classes/comprehensions.
    next_enclosing = enclosing_aliases if is_class else aliases

    def record(node, active_aliases):
        for section, key in read_sections(node, active_aliases):
            if key in SECTION_MODEL[section].model_fields:
                continue
            if (section, key) in DOCUMENTED_EXCEPTIONS:
                seen_exceptions.add((section, key))
                continue
            violations.add(f"{filename}:{node.lineno}: undeclared {section}.{key}")

    stack = list(root_nodes)
    while stack:
        node = stack.pop()
        if isinstance(node, _SCOPE_TYPES):
            record(node, aliases)
            if isinstance(node, _COMP_TYPES):
                comp_targets = [
                    name for gen in node.generators for name in _target_names(gen.target)
                ]
                first_iter = [node.generators[0].iter]
                _scan_scope(first_iter, aliases, next_enclosing, filename,
                            violations, seen_exceptions,
                            module_aliases=module_aliases,
                            is_comprehension=False, is_class=is_class)
                rest = []
                for idx, gen in enumerate(node.generators):
                    if idx > 0:
                        rest.append(gen.iter)
                    rest.extend(gen.ifs)
                if isinstance(node, ast.DictComp):
                    rest.extend([node.key, node.value])
                else:
                    rest.append(node.elt)
                _scan_scope(rest, next_enclosing, next_enclosing, filename,
                            violations, seen_exceptions,
                            module_aliases=module_aliases,
                            initial_cancelled=comp_targets, is_comprehension=True)
            elif isinstance(node, ast.ClassDef):
                headers = _header_nodes(node)
                if headers:
                    _scan_scope(headers, aliases, next_enclosing, filename,
                                violations, seen_exceptions,
                                module_aliases=module_aliases, is_class=is_class)
                _scan_scope(node.body, next_enclosing, next_enclosing, filename,
                            violations, seen_exceptions,
                            module_aliases=module_aliases, is_class=True)
            else:
                headers = _header_nodes(node)
                if headers:
                    _scan_scope(headers, aliases, next_enclosing, filename,
                                violations, seen_exceptions,
                                module_aliases=module_aliases, is_class=is_class)
                body = [node.body] if isinstance(node, ast.Lambda) else node.body
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    cancelled = [
                        *_param_names(node.args),
                        *_collect_nonlocal_rebindings(node.body),
                    ]
                else:
                    cancelled = _param_names(node.args)
                _scan_scope(body, next_enclosing, next_enclosing, filename,
                            violations, seen_exceptions,
                            module_aliases=module_aliases,
                            initial_cancelled=cancelled)
            continue
        record(node, aliases)
        stack.extend(ast.iter_child_nodes(node))


def read_sections(node, aliases):
    """(section, key) pairs this node reads as config keys."""
    key = _get_key(node)
    if key is not None:
        return {(section, key) for section in
                get_receiver_sections(node.func.value, aliases)}
    if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
        key = _constant_string(node.slice)
        if key is None:
            return set()
        return {(section, key) for section in
                get_receiver_sections(node.value, aliases, SUBSCRIPT_NAME_SECTION)}
    return set()


def scan_source(source, filename="<synthetic>"):
    """Return (undeclared reads, exception keys seen) for one Python source."""
    tree = ast.parse(source, filename=filename)
    violations, seen_exceptions = set(), set()
    global_rebindings = _collect_global_rebindings(tree.body)
    module_aliases = _resolve_aliases(
        {},
        _collect_scope_bindings(tree.body, initial_cancelled=global_rebindings),
    )
    _scan_scope(
        tree.body, {}, {}, filename, violations, seen_exceptions,
        module_aliases=module_aliases,
        initial_cancelled=global_rebindings,
    )
    return sorted(violations), seen_exceptions


def scan_app():
    """Scan every production module under app/ (tests and the venv excluded)."""
    violations, seen_exceptions = [], set()
    for path in app_python_files(APP_DIR):
        parts = path.relative_to(APP_DIR).parts
        if any(part in SKIPPED_DIRECTORIES for part in parts):
            continue
        found, seen = scan_source(path.read_text(encoding="utf-8"), str(path.relative_to(APP_DIR)))
        violations += found
        seen_exceptions |= seen
    return violations, seen_exceptions


class ConfigReadCoverageTests(unittest.TestCase):
    def _violations(self, source):
        return scan_source(source, "synthetic.py")[0]

    def test_scan_detects_an_undeclared_generation_key(self):
        source = (
            "def chunk(generation_config):\n"
            "    return generation_config.get('not_a_declared_setting')\n"
        )
        self.assertEqual(
            ["synthetic.py:2: undeclared generation.not_a_declared_setting"],
            self._violations(source))

    def test_scan_detects_a_subscript_read(self):
        source = (
            "def chunk(generation_config):\n"
            "    return generation_config['not_a_declared_setting']\n"
        )
        self.assertEqual(
            ["synthetic.py:2: undeclared generation.not_a_declared_setting"],
            self._violations(source))

    def test_scan_detects_a_get_keyword_read(self):
        source = (
            "def chunk(generation_config):\n"
            "    return generation_config.get(key='not_a_declared_setting')\n"
        )
        self.assertEqual(
            ["synthetic.py:2: undeclared generation.not_a_declared_setting"],
            self._violations(source))

    def test_scan_follows_a_chained_get_receiver(self):
        source = (
            "def chunk(config):\n"
            "    return (config.get('generation') or {}).get('not_a_declared_setting')\n"
        )
        self.assertEqual(
            ["synthetic.py:2: undeclared generation.not_a_declared_setting"],
            self._violations(source))

    def test_scan_follows_a_chained_subscript_receiver(self):
        source = (
            "def chunk(config):\n"
            "    return config['generation']['not_a_declared_setting']\n"
        )
        self.assertEqual(
            ["synthetic.py:2: undeclared generation.not_a_declared_setting"],
            self._violations(source))

    def test_scan_follows_a_plain_alias(self):
        for expr in ("config['generation']", "config.get('generation', {})"):
            with self.subTest(expr=expr):
                source = (
                    "def chunk(config):\n"
                    f"    g = {expr}\n"
                    "    return (g.get('missing_get'),\n"
                    "            g['missing_sub'])\n"
                )
                self.assertEqual(
                    ["synthetic.py:3: undeclared generation.missing_get",
                     "synthetic.py:4: undeclared generation.missing_sub"],
                    self._violations(source))

    def test_chained_and_subscript_reads_require_a_config_receiver(self):
        for source in (
            "def f(result):\n    return result.get('tts', {}).get('rtf')\n",
            "def f(result):\n    return result['tts']['rtf']\n",
            "def f(result):\n    t = result.get('tts', {})\n    return t.get('rtf')\n",
            "def f(result):\n    t = result['tts']\n    return t['rtf']\n",
        ):
            with self.subTest(source=source):
                self.assertEqual([], self._violations(source))
        for source, expected in (
            ("def f(full_cfg):\n    return full_cfg.get('tts', {}).get('not_a_declared_setting')\n",
             ["synthetic.py:2: undeclared tts.not_a_declared_setting"]),
            ("def f(app_config):\n    return app_config['llm']['not_a_declared_setting']\n",
             ["synthetic.py:2: undeclared llm.not_a_declared_setting"]),
            ("def f(path):\n    return load_app_config(path).get('tts', {}).get('not_a_declared_setting')\n",
             ["synthetic.py:2: undeclared tts.not_a_declared_setting"]),
            ("def f(config):\n    return (config or {}).get('generation', {})['not_a_declared_setting']\n",
             ["synthetic.py:2: undeclared generation.not_a_declared_setting"]),
        ):
            with self.subTest(source=source):
                self.assertEqual(expected, self._violations(source))

    def test_aliases_respect_lexical_scope(self):
        # Sibling function parameter does not inherit another function's alias.
        self.assertEqual([], self._violations(
            "def first(config):\n"
            "    g = config['generation']\n"
            "    return g.get('chunk_size')\n"
            "def second(g):\n"
            "    return g.get('not_a_declared_setting')\n"
        ))
        # Nested function/lambda parameters and comprehension targets shadow aliases.
        for shadow in (
            "def inner(g):\n        return g.get('not_a_declared_setting')\n",
            "fn = lambda g: g.get('not_a_declared_setting')\n",
            "vals = [g.get('not_a_declared_setting') for g in items]\n",
            "vals = {g.get('not_a_declared_setting') for g in items}\n",
            "vals = {k: g.get('not_a_declared_setting') for k, g in items}\n",
            "vals = (g.get('not_a_declared_setting') for g in items)\n",
        ):
            with self.subTest(shadow=shadow):
                self.assertEqual([], self._violations(
                    "def outer(config, items):\n"
                    "    g = config['generation']\n"
                    f"    {shadow}"
                ))
        # Closures, comprehension elements, and the first iterable still see the alias.
        for closure in (
            "    def inner():\n        return g.get('not_a_declared_setting')\n",
            "    return [g.get('not_a_declared_setting') for _ in items]\n",
            "    return [x for x in g.get('not_a_declared_setting')]\n",
        ):
            with self.subTest(closure=closure):
                violations = self._violations(
                    "def outer(config, items):\n"
                    "    g = config['generation']\n"
                    f"{closure}"
                )
                self.assertEqual(1, len(violations), violations)
                self.assertTrue(violations[0].endswith("undeclared generation.not_a_declared_setting"))
        # Reassignment in a sibling function does not cancel the first function's alias.
        self.assertEqual(
            ["synthetic.py:3: undeclared generation.not_a_declared_setting"],
            self._violations(
                "def first(config):\n"
                "    g = config['generation']\n"
                "    return g.get('not_a_declared_setting')\n"
                "def second():\n"
                "    g = {'other': 1}\n"
                "    return g\n"
            ))

    def test_class_body_alias_does_not_leak_into_methods(self):
        self.assertEqual([], self._violations(
            "class Holder:\n"
            "    g = config['generation']\n"
            "    def method(self):\n"
            "        return g.get('not_a_declared_setting')\n"
        ))
        self.assertEqual(
            ["synthetic.py:5: undeclared generation.not_a_declared_setting"],
            self._violations(
                "g = config['generation']\n"
                "class Holder:\n"
                "    g = {'other': 1}\n"
                "    def method(self):\n"
                "        return g.get('not_a_declared_setting')\n"
            ))

    def test_comprehension_and_class_header_scoping(self):
        # Nested lambda inside a comprehension inherits the comprehension target shadow.
        self.assertEqual([], self._violations(
            "def outer(config, items):\n"
            "    g = config['generation']\n"
            "    return [lambda: g.get('not_a_declared_setting') for g in items]\n"
        ))
        # Class attributes do not leak into comprehension bodies or lambdas in headers.
        for source in (
            "class C:\n"
            "    g = config['generation']\n"
            "    vals = [g.get('not_a_declared_setting') for _ in items]\n",
            "class C:\n"
            "    g = config['generation']\n"
            "    def method(self, fn=lambda: g.get('not_a_declared_setting')):\n"
            "        pass\n",
            "class C:\n"
            "    g = config['generation']\n"
            "    vals = [x for x in (lambda: g.get('not_a_declared_setting'))()]\n",
            "class C:\n"
            "    g = config['generation']\n"
            "    class Inner(metaclass=(lambda: g.get('not_a_declared_setting'))):\n"
            "        pass\n",
        ):
            with self.subTest(no_leak=source):
                self.assertEqual([], self._violations(source))
        # Outer module aliases remain visible when a class attribute shadows the name.
        for source, expected in (
            ("g = config['generation']\n"
             "class C:\n"
             "    g = {'other': 1}\n"
             "    vals = [g.get('not_a_declared_setting') for _ in items]\n",
             ["synthetic.py:4: undeclared generation.not_a_declared_setting"]),
            ("g = config['generation']\n"
             "class C:\n"
             "    g = {'other': 1}\n"
             "    def method(self, fn=lambda: g.get('not_a_declared_setting')):\n"
             "        pass\n",
             ["synthetic.py:4: undeclared generation.not_a_declared_setting"]),
            ("g = config['generation']\n"
             "class C:\n"
             "    g = {'other': 1}\n"
             "    vals = [x for x in (lambda: g.get('not_a_declared_setting'))()]\n",
             ["synthetic.py:4: undeclared generation.not_a_declared_setting"]),
            ("class C:\n"
             "    g = config['generation']\n"
             "    vals = [x for x in g.get('not_a_declared_setting')]\n",
             ["synthetic.py:3: undeclared generation.not_a_declared_setting"]),
            ("class C:\n"
             "    g = config['generation']\n"
             "    def method(self, x=g.get('not_a_declared_setting')):\n"
             "        pass\n",
             ["synthetic.py:3: undeclared generation.not_a_declared_setting"]),
        ):
            with self.subTest(visible=source):
                self.assertEqual(expected, self._violations(source))

    def test_starred_targets_tuple_unpacking_and_chained_assign(self):
        for name, source in (
            ("starred_assign",
             "def f(config, items):\n"
             "    g = config['generation']\n"
             "    a, *g = items\n"
             "    return g.get('not_a_declared_setting')\n"),
            ("starred_for",
             "def f(config, rows):\n"
             "    g = config['generation']\n"
             "    for a, *g in rows:\n"
             "        return g.get('not_a_declared_setting')\n"),
            ("starred_comp",
             "def f(config, rows):\n"
             "    g = config['generation']\n"
             "    return [g.get('not_a_declared_setting') for a, *g in rows]\n"),
            ("tuple_unpack",
             "def f(config):\n"
             "    a, b = config['generation']\n"
             "    return a.get('not_a_declared_setting')\n"),
        ):
            with self.subTest(case=name):
                self.assertEqual([], self._violations(source))
        self.assertEqual(
            ["synthetic.py:3: undeclared generation.not_a_declared_setting",
             "synthetic.py:3: undeclared generation.other_missing"],
            self._violations(
                "def f(config):\n"
                "    a = b = config['generation']\n"
                "    return a.get('not_a_declared_setting'), b.get('other_missing')\n"
            ),
        )

    def test_nonlocal_global_match_and_import_rebindings(self):
        cancelled = (
            ("nonlocal",
             "def outer(config):\n"
             "    g = config['generation']\n"
             "    def inner():\n"
             "        nonlocal g\n"
             "        g = {'other': 1}\n"
             "    inner()\n"
             "    return g.get('not_a_declared_setting')\n"),
            ("nonlocal_through_class",
             "def outer(config):\n"
             "    g = config['generation']\n"
             "    class C:\n"
             "        g = config['generation']\n"
             "        def inner(self):\n"
             "            nonlocal g\n"
             "            g = {'other': 1}\n"
             "    return g.get('not_a_declared_setting')\n"),
            ("global",
             "g = config['generation']\n"
             "def reset():\n"
             "    global g\n"
             "    g = {'other': 1}\n"
             "x = g.get('not_a_declared_setting')\n"),
            ("match_as",
             "def f(config, val):\n"
             "    g = config['generation']\n"
             "    match val:\n"
             "        case {'k': g}:\n"
             "            return g.get('not_a_declared_setting')\n"),
            ("match_star",
             "def f(config, val):\n"
             "    g = config['generation']\n"
             "    match val:\n"
             "        case [first, *g]:\n"
             "            return g.get('not_a_declared_setting')\n"),
            ("match_mapping",
             "def f(config, val):\n"
             "    g = config['generation']\n"
             "    match val:\n"
             "        case {'a': 1, **g}:\n"
             "            return g.get('not_a_declared_setting')\n"),
            ("import_as",
             "def f(config):\n"
             "    g = config['generation']\n"
             "    import os as g\n"
             "    return g.get('not_a_declared_setting')\n"),
            ("from_import",
             "def f(config):\n"
             "    g = config['generation']\n"
             "    from os import path as g\n"
             "    return g.get('not_a_declared_setting')\n"),
            ("dotted_import",
             "def f(config):\n"
             "    os = config['generation']\n"
             "    import os.path\n"
             "    return os.get('not_a_declared_setting')\n"),
        )
        for name, source in cancelled:
            with self.subTest(cancel=name):
                self.assertEqual([], self._violations(source))
        kept = (
            ("nonlocal_read_only",
             "def outer(config):\n"
             "    g = config['generation']\n"
             "    def inner():\n"
             "        nonlocal g\n"
             "        return g.get('not_a_declared_setting')\n"
             "    return inner()\n",
             ["synthetic.py:5: undeclared generation.not_a_declared_setting"]),
            ("global_read_only",
             "g = config['generation']\n"
             "def read():\n"
             "    global g\n"
             "    return g.get('not_a_declared_setting')\n",
             ["synthetic.py:4: undeclared generation.not_a_declared_setting"]),
            ("nonlocal_shadowed_by_mid_func",
             "def outer(config):\n"
             "    g = config['generation']\n"
             "    def mid():\n"
             "        g = {'other': 1}\n"
             "        def inner():\n"
             "            nonlocal g\n"
             "            g = {'other': 2}\n"
             "        return inner\n"
             "    return g.get('not_a_declared_setting')\n",
             ["synthetic.py:9: undeclared generation.not_a_declared_setting"]),
        )
        for name, source, expected in kept:
            with self.subTest(kept=name):
                self.assertEqual(expected, self._violations(source))

    def test_alias_cancel_and_bind_branches(self):
        cancelled_cases = (
            ("for", "def f(config, items):\n    g = config['generation']\n    for g in items:\n        pass\n    return g.get('not_a_declared_setting')\n"),
            ("async_for", "async def f(config, items):\n    g = config['generation']\n    async for g in items:\n        pass\n    return g.get('not_a_declared_setting')\n"),
            ("with", "def f(config, ctx):\n    g = config['generation']\n    with ctx() as g:\n        pass\n    return g.get('not_a_declared_setting')\n"),
            ("except", "def f(config):\n    g = config['generation']\n    try:\n        pass\n    except Exception as g:\n        return g.get('not_a_declared_setting')\n"),
            ("augassign", "def f(config, extra):\n    g = config['generation']\n    g += extra\n    return g.get('not_a_declared_setting')\n"),
            ("walrus_cancel", "def f(config, other):\n    g = config['generation']\n    _ = (g := other)\n    return g.get('not_a_declared_setting')\n"),
            ("annassign_cancel", "def f(config, other):\n    g = config['generation']\n    g: dict = other\n    return g.get('not_a_declared_setting')\n"),
        )
        for name, source in cancelled_cases:
            with self.subTest(cancel=name):
                self.assertEqual([], self._violations(source))
        bound_cases = (
            ("walrus_bind",
             "def f(config):\n    _ = (g := config['generation'])\n    return g.get('not_a_declared_setting')\n",
             ["synthetic.py:3: undeclared generation.not_a_declared_setting"]),
            ("annassign_bind",
             "def f(config):\n    g: dict = config['generation']\n    return g.get('not_a_declared_setting')\n",
             ["synthetic.py:3: undeclared generation.not_a_declared_setting"]),
            ("bare_annassign_keeps_alias",
             "def f(config):\n    g: dict\n    g = config['generation']\n    return g.get('not_a_declared_setting')\n",
             ["synthetic.py:4: undeclared generation.not_a_declared_setting"]),
            ("comp_walrus_bind",
             "def f(config, items):\n    _ = [(g := config['generation']) for _ in items]\n    return g.get('not_a_declared_setting')\n",
             ["synthetic.py:3: undeclared generation.not_a_declared_setting"]),
        )
        for name, source, expected in bound_cases:
            with self.subTest(bind=name):
                self.assertEqual(expected, self._violations(source))

    def test_a_declared_key_is_not_reported(self):
        source = (
            "def chunk(generation_config, config):\n"
            "    return (generation_config.get('chunk_size'), generation_config['chunk_size'],\n"
            "            (config['generation'])['chunk_size'])\n"
        )
        self.assertEqual([], self._violations(source))

    def test_receiver_call_arguments_are_not_followed(self):
        # `use(...)` returns something, not the generation section. Only the
        # receiver's own shape is followed, not the arguments of its calls.
        source = (
            "def chunk(config, use):\n"
            "    return use(config.get('generation')).get('not_a_declared_setting')\n"
        )
        self.assertEqual([], self._violations(source))

    def test_a_reassigned_alias_is_not_assumed_to_be_a_section(self):
        source = (
            "def chunk(config):\n"
            "    g = config['generation']\n"
            "    g = {'unrelated': 1}\n"
            "    return g.get('not_a_declared_setting')\n"
        )
        self.assertEqual([], self._violations(source))

    def test_profile_subscript_is_not_a_config_key(self):
        source = (
            "def classify(profile):\n"
            "    return profile['leads'], profile['is_remote']\n"
        )
        self.assertEqual([], self._violations(source))

    def test_a_name_off_the_list_is_not_followed(self):
        source = (
            "def chunk(other):\n"
            "    return other.get('not_a_declared_setting')\n"
        )
        self.assertEqual([], self._violations(source))

    def test_a_computed_key_is_not_followed(self):
        source = (
            "def chunk(generation_config, name):\n"
            "    return generation_config.get(name)\n"
        )
        self.assertEqual([], self._violations(source))

    def test_a_tracked_name_is_assumed_to_be_its_section(self):
        # Kept, not narrowed. A function parameter named `llm` can only be
        # identified by name, so the scan treats it as the llm section even if
        # the caller passed something else. This is the documented cost of the
        # name-based rule; narrowing it would lose every config section passed
        # as a parameter.
        source = (
            "def chunk(llm):\n"
            "    return llm.get('not_a_declared_setting')\n"
        )
        self.assertEqual(["synthetic.py:2: undeclared llm.not_a_declared_setting"],
                         self._violations(source))

    def test_bool_or_wrapped_section_aliases(self):
        # Positive: empty-dict fallback and same-section alternatives unwrap.
        for expr, section in (
            ("config.get('generation') or {}", "generation"),
            ("config.get('generation') or dict()", "generation"),
            ("{} or config.get('generation')", "generation"),
            ("llm_config or profile", "llm"),
        ):
            with self.subTest(expr=expr):
                source = (
                    "def read_setting(config, llm_config, profile):\n"
                    f"    section = {expr}\n"
                    "    return section.get('not_a_declared_setting')\n"
                )
                self.assertEqual(
                    [f"synthetic.py:3: undeclared {section}.not_a_declared_setting"],
                    self._violations(source),
                )
        # Negative: mixed sections, non-empty fallback, unknown fallback,
        # non-section subscript, empty dicts only, and `and` stay unaliased.
        for expr in (
            "config.get('generation') or config.get('tts')",
            "config.get('generation') or {'default': 1}",
            "config.get('generation') or dict(a=1)",
            "config.get('generation') or dict(other)",
            "config.get('generation') or other",
            "config.get('generation') or profile['model_name']",
            "{} or {}",
            "config.get('generation') and {}",
        ):
            with self.subTest(expr=expr):
                source = (
                    "def read_setting(config, profile, other):\n"
                    f"    section = {expr}\n"
                    "    return section.get('not_a_declared_setting')\n"
                )
                self.assertEqual([], self._violations(source))

    def test_nested_class_does_not_inherit_outer_class_alias(self):
        leak_source = (
            "class Outer:\n"
            "    g = config['generation']\n"
            "    class Inner(g.get('not_a_declared_setting')):\n"
            "        x = g.get('not_a_declared_setting')\n"
        )
        self.assertEqual(
            ["synthetic.py:3: undeclared generation.not_a_declared_setting"],
            self._violations(leak_source),
        )

        shadow_source = (
            "g = config['generation']\n"
            "class Outer:\n"
            "    g = {'other': 1}\n"
            "    class Inner(g.get('not_a_declared_setting')):\n"
            "        x = g.get('not_a_declared_setting')\n"
        )
        self.assertEqual(
            ["synthetic.py:5: undeclared generation.not_a_declared_setting"],
            self._violations(shadow_source),
        )

    def test_nested_global_resolves_against_module_aliases(self):
        cases = (
            (
                "fn_shadow",
                "g = {'other': 1}\n"
                "def outer(config):\n"
                "    g = config['generation']\n"
                "    def inner():\n"
                "        global g\n"
                "        return g.get('not_a_declared_setting')\n",
                [],
            ),
            (
                "fn_expose",
                "g = config['generation']\n"
                "def outer(config):\n"
                "    g = {'other': 1}\n"
                "    def inner():\n"
                "        global g\n"
                "        return g.get('not_a_declared_setting')\n",
                ["synthetic.py:6: undeclared generation.not_a_declared_setting"],
            ),
            (
                "cls_shadow",
                "g = {'other': 1}\n"
                "def outer(config):\n"
                "    g = config['generation']\n"
                "    class Inner:\n"
                "        global g\n"
                "        x = g.get('not_a_declared_setting')\n",
                [],
            ),
            (
                "cls_expose",
                "g = config['generation']\n"
                "def outer(config):\n"
                "    g = {'other': 1}\n"
                "    class Inner:\n"
                "        global g\n"
                "        x = g.get('not_a_declared_setting')\n",
                ["synthetic.py:6: undeclared generation.not_a_declared_setting"],
            ),
            # Function `global` redirects nested def, lambda, class, and comp to module scope.
            (
                "fn_global_nested_scopes_module_other",
                "g = {'other': 1}\n"
                "def outer(config):\n"
                "    g = config['generation']\n"
                "    def inner():\n"
                "        global g\n"
                "        def deep():\n"
                "            return g.get('not_a_declared_setting')\n"
                "        fn = lambda: g.get('not_a_declared_setting')\n"
                "        class C:\n"
                "            x = g.get('not_a_declared_setting')\n"
                "        return [g.get('not_a_declared_setting') for _ in (1,)]\n",
                [],
            ),
            (
                "fn_global_nested_def_module_gen",
                "g = config['generation']\n"
                "def outer(config):\n"
                "    g = {'other': 1}\n"
                "    def inner():\n"
                "        global g\n"
                "        def deep():\n"
                "            return g.get('not_a_declared_setting')\n"
                "        return deep()\n",
                ["synthetic.py:7: undeclared generation.not_a_declared_setting"],
            ),
            # Global rebind inside inner must not leak outer's alias into deeper def.
            (
                "fn_global_rebind_in_inner",
                "g = {'other': 1}\n"
                "def outer(config):\n"
                "    g = config['generation']\n"
                "    def inner():\n"
                "        global g\n"
                "        g = {'rebound': 1}\n"
                "        def deep():\n"
                "            return g.get('not_a_declared_setting')\n"
                "        return deep()\n",
                [],
            ),
            # Sibling function is unaffected by another function's `global`.
            (
                "fn_global_sibling_isolation",
                "g = {'other': 1}\n"
                "def outer(config):\n"
                "    g = config['generation']\n"
                "    def sib1():\n"
                "        global g\n"
                "        return g\n"
                "    def sib2():\n"
                "        return g.get('not_a_declared_setting')\n"
                "    return sib2()\n",
                ["synthetic.py:8: undeclared generation.not_a_declared_setting"],
            ),
            # Local assignment in deeper def still shadows the module global.
            (
                "fn_global_deep_local_shadow",
                "g = config['generation']\n"
                "def outer(config):\n"
                "    g = {'other': 1}\n"
                "    def inner():\n"
                "        global g\n"
                "        def deep():\n"
                "            g = {'deep_other': 1}\n"
                "            return g.get('not_a_declared_setting')\n"
                "        return deep()\n",
                [],
            ),
            # Class `global` does not affect nested comp, method, or nested class body.
            (
                "cls_global_nested_scopes_outer_gen",
                "g = {'other': 1}\n"
                "def outer(config):\n"
                "    g = config['generation']\n"
                "    class Inner:\n"
                "        global g\n"
                "        xs = [g.get('not_a_declared_setting') for _ in (1,)]\n"
                "        def m(self):\n"
                "            return g.get('not_a_declared_setting')\n"
                "        class Deep:\n"
                "            x = g.get('not_a_declared_setting')\n",
                [
                    "synthetic.py:10: undeclared generation.not_a_declared_setting",
                    "synthetic.py:6: undeclared generation.not_a_declared_setting",
                    "synthetic.py:8: undeclared generation.not_a_declared_setting",
                ],
            ),
            (
                "cls_global_comp_outer_other",
                "g = config['generation']\n"
                "def outer(config):\n"
                "    g = {'other': 1}\n"
                "    class Inner:\n"
                "        global g\n"
                "        xs = [g.get('not_a_declared_setting') for _ in (1,)]\n",
                [],
            ),
        )
        for name, source, expected in cases:
            with self.subTest(case=name):
                self.assertEqual(expected, self._violations(source))

    def test_every_read_config_key_is_declared(self):
        violations, seen_exceptions = scan_app()
        self.assertEqual([], violations, "Read settings that no config model declares:\n"
                         + "\n".join(violations))
        stale = sorted(set(DOCUMENTED_EXCEPTIONS) - seen_exceptions)
        self.assertEqual([], stale, "Documented exceptions no longer read: " + repr(stale))


class ScanScopeTests(unittest.TestCase):
    def test_scan_reads_our_modules_and_not_a_virtualenv_beside_them(self):
        # The live checkout keeps app/env inside the scanned directory, with a
        # non-UTF-8 joblib file. A bare rglob reads it and raises; the helper
        # does not. A synthetic tree keeps this test independent of a venv.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "tts.py").write_text(
                "def chunk(tts_config):\n    return tts_config.get('not_a_declared_setting')\n",
                encoding="utf-8")
            venv = root / "env"
            (venv / "lib" / "python3.10" / "site-packages" / "joblib").mkdir(parents=True)
            (venv / "pyvenv.cfg").write_text("home = /usr\n", encoding="utf-8")
            (venv / "lib" / "python3.10" / "site-packages" / "joblib" / "binary.py"
             ).write_bytes(b"\xff\xfe not utf-8")
            with patch.object(sys.modules[__name__], "APP_DIR", root):
                violations, _ = scan_app()
        self.assertEqual(["tts.py:2: undeclared tts.not_a_declared_setting"],
                         violations)
