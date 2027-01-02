"""Guard saved audio identity and the script router's request depth checks."""

import ast
from functools import lru_cache
from itertools import combinations_with_replacement
import symtable
import unittest

from fastapi import APIRouter, FastAPI
from fastapi.routing import APIRoute
from starlette.convertors import PathConvertor
from starlette.routing import PARAM_REGEX, Match, Mount, Router, compile_path

from api_routes import get_app_routes
from tests.refactor_bindings import NamespaceWrites, get_binding, walk_module_scope
from tests.test_take_code_identity import get_app_source, get_covered_modules


# Review any change to the take walk before accepting a new module. Even its
# import lines contribute to the identity of a saved recording.
COVERED = """
adapter_checkpoint_transaction audio_encoding_layout audio_export audio_generation_owner
audio_pcm_producer audio_streaming audio_validation clone_reference_cache delivery_clips
device_utils gpu_stats json_depth model_revisions orsted_chunk_builder project pronunciation qwen_tts_compat
silent_word_characters speech_numbers speech_policy speech_retry speech_text synthesis_audio
synthesis_input synthesis_recovery synthesis_recovery_cache synthesis_recovery_context
synthesis_recovery_identity synthesis_recovery_serving synthesis_render synthesis_settings
synthesis_storage_capability synthesis_windows synthesis_workspace take_publication
timeline_anchors tts tts_capabilities tts_diagnostics utils voice_manifest
""".split()


def check_module_attributes(module, source):
    tree = ast.parse(source, filename=module)
    hook = '__getattr__'
    # A class can implement its own hook. A global declaration alone is
    # harmless. The compiler distinguishes reads from assignments and imports.
    for node in walk_module_scope(tree):
        if get_binding(node) == hook:
            raise AssertionError(f'{module}:{node.lineno} defines module {hook}')
    scopes = [symtable.symtable(source, module, 'exec')]
    while scopes:
        scope = scopes.pop()
        scopes.extend(scope.get_children())
        if hook in scope.get_identifiers():
            symbol = scope.lookup(hook)
            if symbol.is_global() and (symbol.is_assigned() or symbol.is_imported()):
                raise AssertionError(f'{module}:{scope.get_lineno()} binds global {hook}')
    NamespaceWrites({hook}, module, module_only=True).visit(tree)


def get_operation(row):
    return row['path'], tuple(row['methods'])


def walk_registrations(rows, *, prefix='', mounts=()):
    # FastAPI expands include_router in get_app_routes. Starlette Mount
    # keeps a separate application whose routes can reuse script endpoints.
    for row in rows:
        row = dict(row, path=prefix + row['path'], mounts=mounts)
        yield row
        route = row['route']
        if isinstance(route, Mount) and hasattr(route.app, 'routes'):
            yield from walk_registrations(get_app_routes(route.app), prefix=row['path'].rstrip('/'),
                                          mounts=(*mounts, id(row)))


@lru_cache(maxsize=2048)
def overlaps_script_path(path, earlier, pattern):
    """Script variables match one nonempty segment. A path converter may cross slashes."""
    if pattern.fullmatch(path):
        return True
    if '{' not in path:
        return False
    parts = path.split('/')
    for segment in parts:
        if '{' in segment and not (segment.startswith('{') and segment.endswith('}') and ':' not in segment):
            raise AssertionError(f'Review new script parameter pattern {path}')

    # Literal slashes always have to match, even around an empty capture.
    # Distribute just the extra slashes across the earlier path converters.
    # Keeping the original converter on each side preserves embedded literals
    # such as the x in /{a:path}x, and permits empty pieces on either side.
    extra = path.count('/') - earlier.count('/')
    if extra < 0:
        return False
    converters = compile_path(earlier)[2]
    tokens = ['{' + name + ':path}' for name, value in converters.items() if isinstance(value, PathConvertor)]
    for layout in combinations_with_replacement(tokens, extra):
        expanded = earlier
        for token in set(layout):
            expanded = expanded.replace(token, '/'.join([token] * (layout.count(token) + 1)))
        for part, other in zip(parts, expanded.split('/'), strict=True):
            if part.startswith('{'):
                if not other:
                    break
            elif not compile_path('/' + other)[0].fullmatch('/' + part):
                break
        else:
            return True
    return False


def check_priority(registered, included):
    # Compare effective paths, including any prefix from include_router.
    # These two GETs intentionally precede /api/status/{task_name}.
    from routers import system

    fixed_status = {'/api/status/eta': system.get_eta_status, '/api/status/version': system.get_version}
    previous = []
    guarded = {id(row) for row in included}
    for row in registered:
        mount = isinstance(row['route'], Mount)
        if not row['methods'] and not mount:
            continue
        route_path = row['path']
        if mount:
            parameters = {match[1] for match in PARAM_REGEX.finditer(route_path)}
            remainder = 'rest'
            while remainder in parameters:
                remainder += '_'
            route_path += '/{' + remainder + ':path}'
        pattern = compile_path(route_path)[0]
        if id(row) in guarded:
            method, = row['methods']
            for earlier, previous_path, regex, is_mount in previous:
                if id(earlier) in row['mounts']:
                    continue
                if not is_mount and method not in earlier['methods']:
                    continue
                if not overlaps_script_path(route_path, previous_path, regex):
                    continue
                if (route_path == '/api/status/{task_name}' and earlier['path'] in fixed_status
                        and earlier['route'].endpoint is fixed_status[earlier['path']]):
                    continue
                raise AssertionError(f'Script route shadowed at {method} {route_path} by {previous_path}')
        previous.append((row, route_path, pattern, mount))


def check_script_routes(direct, registered):
    from core import ScriptJSONRoute

    direct = list(walk_registrations(direct))
    registered = list(walk_registrations(registered))
    keys = {(row['path'], method) for row in direct for method in row['methods']}
    if len(direct) != 70 or len(keys) != 70 or any(len(row['methods']) != 1 for row in direct):
        raise AssertionError('Expected 70 distinct script routes')
    # A plain route can shadow an operation even if it also serves other
    # methods. Check extra registrations of a script handler at other paths.
    handlers = {row['route'].endpoint for row in direct}
    included = [row for row in registered if getattr(row['route'], 'endpoint', None) in handlers
                or any((row['path'], method) in keys for method in row['methods'])]
    for source, rows in (('router', direct), ('app', included)):
        for row in rows:
            route = row['route']
            if (not isinstance(route, ScriptJSONRoute) or route.max_depth != ScriptJSONRoute.max_depth
                    or type(route).get_route_handler is not ScriptJSONRoute.get_route_handler
                    or type(route).refuse_deep_body is not ScriptJSONRoute.refuse_deep_body
                    or type(route).handle is not ScriptJSONRoute.handle
                    or type(route).matches is not ScriptJSONRoute.matches):
                raise AssertionError(f'{source} {get_operation(row)} lost ScriptJSONRoute')

    def endpoints(rows):
        return [(get_operation(row), row['route'].endpoint) for row in rows]

    if endpoints(direct) != endpoints(included):
        raise AssertionError('Script route registration changed')

    check_priority(direct, direct)
    check_priority(registered, included)


class RefactorSafetyTests(unittest.TestCase):
    def check_coverage(self, modules):
        self.assertEqual(COVERED, modules)

    def test_exact_take_modules(self):
        modules = get_covered_modules()
        self.check_coverage(modules)
        for changed in (modules + ['new_render'], modules[:-1] + ['wrong_module']):
            with self.assertRaises(AssertionError):
                self.check_coverage(sorted(changed))

    def test_no_dynamic_module_attributes_in_the_take_walk(self):
        for module in get_covered_modules():
            check_module_attributes(module, get_app_source(module))
        check_module_attributes('ok', 'class Proxy:\n    def __getattr__(self, key): pass')
        check_module_attributes('ok', 'setattr(Proxy, "__getattr__", load)')
        check_module_attributes('ok', 'current_hook = globals().get("__getattr__")')
        check_module_attributes('ok', 'import sys\ncurrent = sys.modules[__name__]\n'
                                'def install(current):\n    current.__getattr__ = load')
        for source in ('def __getattr__(key): pass', 'if lazy:\n    __getattr__ = load',
                       'globals()["__getattr__"] = load', 'async def __getattr__(key): pass',
                       'match hooks:\n    case {"get": __getattr__}: pass',
                       'from helpers import get as __getattr__',
                       'def install():\n    global __getattr__\n    __getattr__ = load',
                       'class Hook:\n    globals().update(__getattr__=load)',
                       'from sys import modules as ms\nhere: object = ms[__name__]\nhere.__getattr__ = load',
                       'from builtins import setattr as put\nimport sys\nput(sys.modules[__name__], "__getattr__", load)',
                       'import sys\nsys.modules[__name__].__dict__["__getattr__"] = load',
                       'import sys\nns = vars(sys.modules[__name__])\nns["__getattr__"] = load',
                       'import sys\ncurrent = sys.modules[__name__]\n'
                       'current.__getattr__ = load\ncurrent = Proxy',
                       'globals().update(**{"__getattr__": load})',
                       'try:\n    __getattr__: object = load\nexcept Exception: pass',
                       'import sys\nsys.modules[__name__].__getattr__ = load',
                       'import sys as system\nsetattr(system.modules[__name__], "__getattr__", load)'):
            with self.subTest(source=source), self.assertRaisesRegex(AssertionError, '__getattr__'):
                check_module_attributes('split', source)

    def test_module_namespace_mutations_and_reads_obey_scope(self):
        preamble = 'import sys\ncurrent = sys.modules[__name__]\nns = vars(current)\n'
        for source in (
            'ns.get("__getattr__")', 'ns["__getattr__"]', 'ns.update(other="__getattr__")',
            'changes = {"__getattr__": func}\nns.get("__getattr__", changes)',
            'def read():\n    global __getattr__\n    return __getattr__',
            '[vars().update(__getattr__=func) for item in ("local",)]',
            '{item: locals().update(__getattr__=func) for item in rows}',
            '(vars().update(__getattr__=func) for item in rows)',
            'class Proxy:\n    def read(self):\n        global __getattr__\n        return __getattr__',
            'name = "__getattr__"\ndef read(name): ns.pop(name)',
            'name = "__getattr__"\nns.get(name)',
            'def f(ns, /): ns.pop("__getattr__")',
            'def f():\n    current = proxy\n    current.__getattr__ = func',
            'def f():\n    vars().update(__getattr__=func)',
            'def f(*, current):\n    def inner(): current.__getattr__ = func',
            'def f():\n    for current in proxies: current.__getattr__ = func',
            'lambda current: setattr(current, "__getattr__", func)',
            'class Proxy:\n    ns = {}\n    ns.update(__getattr__=func)',
        ):
            with self.subTest(source=source):
                check_module_attributes('reader', preamble + source)
        for source in (
            'ns.pop("__getattr__")', 'ns.setdefault("__getattr__", func)',
            'name = "__getattr__"\nkey = name\nns[key] = func',
            'name = "__getattr__"\nns.update([(name, func)])',
            'ns.__setitem__("__getattr__", func)', 'ns.__delitem__("__getattr__")',
            'del ns["__getattr__"]', 'ns |= {"__getattr__": func}',
            'ns.update(dict(__getattr__=func))', 'ns.update({**{"__getattr__": func}})',
            'changes = dict(__getattr__=func)\nns.update(changes)',
            'def remove():\n    global __getattr__\n    del __getattr__',
            'del __getattr__',
            'def install():\n    global __getattr__\n    from x import __getattr__',
            'def install():\n    global __getattr__\n    import x as __getattr__',
            '[x for x in (vars().update(__getattr__=func),)]',
            '[globals().update(__getattr__=func) for x in rows]',
            'class Proxy(vars().update(__getattr__=func)): pass',
            'ns.update([("__getattr__", func)])', 'write = ns.update\nwrite(__getattr__=func)',
            'vars().update(__getattr__=func)', 'locals()["__getattr__"] = func',
            'class Proxy:\n    current = other\n    def run(self): current.__getattr__ = func',
            'def f():\n    def inner(): current.__getattr__ = func',
        ):
            with self.subTest(source=source), self.assertRaisesRegex(AssertionError, '__getattr__'):
                check_module_attributes('writer', preamble + source)

    def test_module_updates_track_mapping_aliases_and_copies(self):
        preamble = 'ns = globals()\nchanges = dict(__getattr__=func)\n'
        for source in (
            'ns.update(**changes)', 'ns |= changes', 'ns.update({} | changes)',
            'ns.update(changes.copy())', 'alias = changes\nns.update({**alias})',
            'ns.update(changes.items())', 'view = changes.items()\nns.update(view)',
            'snapshot = list(changes.items())\nchanges.clear()\nns.update(snapshot)',
            'ns.update(tuple(changes.items()))',
            'ns.update(changes if enabled else {})', 'ns.update({} if enabled else changes)',
            'other = changes.copy()\nchanges.clear()\nns.update(other)',
            'import copy\nother = copy.copy(changes)\nchanges.clear()\nns.update(other)',
            'import copy\nother = copy.deepcopy(changes)\nchanges.clear()\nns.update(other)',
            'ns.update(dict.copy(changes))',
            'def clear(): changes.clear()\ndef install(): ns.update(changes)',
            'empty = {}\nalias = empty\nalias["__getattr__"] = func\nns.update(empty)',
            'changes.clear()\nchanges.update(__getattr__=func)\nns.update(changes)',
            'changes.clear()\nchanges |= {"__getattr__": func}\nns.update(changes)',
        ):
            with self.subTest(source=source), self.assertRaisesRegex(AssertionError, '__getattr__'):
                check_module_attributes('writer', preamble + source)
        for source in (
            'other = changes.copy()\nother.clear()\nns.update(other)',
            'alias = changes\nalias.pop("__getattr__")\nns.update(changes)',
            'changes = dict(other=func)\nns.update(**changes)',
            'def run(changes): ns.update(changes)',
            'ns.update(other=changes)',
            'view = changes.items()\nchanges.clear()\nns.update(view)',
            'ns.update(changes if False else {})',
        ):
            with self.subTest(source=source):
                check_module_attributes('reader', preamble + source)

    def test_item_views_stay_live_and_snapshots_keep_their_keys(self):
        preamble = 'changes = {"__getattr__": load}\nview = changes.items()\n'
        for source in (
            'pairs = tuple(view)\nchanges.clear()\nglobals().update(pairs)',
            'changes.clear()\nchanges["__getattr__"] = load\nglobals().update(view)',
            'changes = {}\nglobals().update(view)',
            'pairs = view if enabled else ()\nglobals().update(pairs)',
            'globals().update(tuple(view if enabled else ()))',
            'globals().update((changes if enabled else {}).items())',
            'globals().update((changes or {}).items())',
            'selected = {} if enabled else changes\nselected.clear()\nglobals().update(view)',
            'changes.pop("__getattr__" if enabled else "safe", None)\nglobals().update(view)',
            'changes.clear()\nselected = changes if enabled else {}\n'
            'selected["__getattr__"] = load\nglobals().update(view)',
        ):
            with self.subTest(source=source), self.assertRaisesRegex(AssertionError, '__getattr__'):
                check_module_attributes('writer', preamble + source)
        for source in (
            'changes.clear()\nglobals().update(tuple(view))',
            'changes.clear()\npairs = list(view)\nchanges["__getattr__"] = load\nglobals().update(pairs)',
            'pairs = view if enabled else ()\nchanges.clear()\nglobals().update(pairs)',
            'changes.pop("__getattr__")\nglobals().update(view)',
            'selected = changes if True else {}\nselected.clear()\nglobals().update(view)',
            'selected = False or changes\nselected.clear()\nglobals().update(view)',
        ):
            with self.subTest(source=source):
                check_module_attributes('reader', preamble + source)

    def test_short_circuit_mapping_updates(self):
        preamble = 'ns = globals()\nchanges = {"__getattr__": load}\n'
        for source in (
            'ns.update(changes or {})', 'ns.update({} or changes)',
            'ns.update(enabled and changes or {})', 'ns.update({} or (enabled and changes) or {})',
            'ns.update(**(changes or {}))', 'ns |= ({} or changes)',
            'ns.update(changes if not False else {})', 'ns.update((changes or {}).copy())',
            'selected = ns if enabled else {}\nselected["__getattr__"] = load',
            'key = "__getattr__" if enabled else "safe"\nns[key] = load',
        ):
            with self.subTest(source=source), self.assertRaisesRegex(AssertionError, '__getattr__'):
                check_module_attributes('writer', preamble + source)
        for source in (
            'ns.update(changes and {})', 'ns.update(False and changes or {})',
            'ns.update((changes and {}).items())',
            'ns.update(list((changes and {}).items()))', 'ns.update([*(changes and {}).items()])',
            'ns.update({"safe": 1} or changes)', 'ns.update({} if not False else changes)',
            'False and ns.update(changes)', 'True or ns.update(changes)',
            'ns.update(changes) if False else None',
        ):
            with self.subTest(source=source):
                check_module_attributes('reader', preamble + source)

    def test_conditional_module_and_key_writes(self):
        preamble = 'import sys\ncurrent = sys.modules[__name__]\n'
        with self.assertRaisesRegex(AssertionError, '__getattr__'):
            source = 'sys.modules[__name__ if active else "proxy"].__getattr__ = load'
            check_module_attributes('writer', preamble + source)
        with self.assertRaisesRegex(AssertionError, '__getattr__'):
            source = 'get_ns = vars if True else dict\nget_ns(current)["__getattr__"] = load'
            check_module_attributes('writer', preamble + source)
        for action in (
            'vars(mod)[key] = load', 'mod.__dict__[key] = load',
            'setattr(mod, key, load)', 'delattr(mod, key)',
            'mod.__getattr__ = load', 'del mod.__getattr__',
        ):
            for condition in ('enabled', 'False'):
                source = preamble + f'mod = current if {condition} else proxy\n'
                source += 'key = "__getattr__" if active else "safe"\n' + action
                with self.subTest(source=source):
                    if condition == 'False':
                        check_module_attributes('reader', source)
                    else:
                        with self.assertRaisesRegex(AssertionError, '__getattr__'):
                            check_module_attributes('writer', source)

    def test_conditional_destinations_preserve_possible_writes(self):
        preamble = 'edits = {}\nview = edits.items()\nns = globals()\nkey = "__getattr__"\n'
        for source in (
            'selected = edits if enabled else {}\nselected |= {key: load}\nns.update(view)',
            'selected = ns if enabled else {}\nselected |= {key: load}',
            'selected = edits and {}\nselected[key] = load\nns.update(view)',
            'write = ns.update if enabled else edits.update\nwrite({key: load})',
            'if enabled: selected = ns\nelse: selected = edits\nselected[key] = load',
            'selected = edits\nif enabled: selected = ns\nselected[key] = load',
            'selected = ns\n' + 'selected = selected if enabled else edits\n' * 1100 + 'selected[key] = load',
            'selected = ns\nselected = (selected := selected if active else edits)\nselected[key] = load',
        ):
            with self.subTest(source=source[:90]), self.assertRaisesRegex(AssertionError, '__getattr__'):
                check_module_attributes('writer', preamble + source)
        for remove in ('selected.clear()', 'selected.pop(key)', 'del selected[key]', 'selected.__delitem__(key)'):
            for condition in ('enabled', 'True'):
                source = preamble + f'edits[key] = load\nselected = edits if {condition} else edits.copy()\n'
                source += remove + '\nns.update(view)'
                with self.subTest(source=source):
                    if condition == 'True':
                        check_module_attributes('reader', source)
                    else:
                        with self.assertRaisesRegex(AssertionError, '__getattr__'):
                            check_module_attributes('writer', source)
        for remove in ('edits.pop(choice)', 'del edits[choice]', 'edits.__delitem__(choice)'):
            source = preamble + 'edits.update({key: load, "safe": 1})\nchoice = key if enabled else "safe"\n'
            with self.subTest(remove=remove), self.assertRaisesRegex(AssertionError, '__getattr__'):
                check_module_attributes('writer', source + remove + '\nns.update(view)')

    def test_conditional_removals_only_clear_definite_keys(self):
        preamble = 'edits = {"__getattr__": load}\nother = {}\n'
        for source in (
            'enabled and edits.clear()', 'edits.clear() if enabled else None',
            'if enabled: edits.clear()', 'if enabled: pass\nelse: edits.clear()',
            'reset = edits.clear if enabled else other.clear\nreset()',
        ):
            with self.subTest(source=source), self.assertRaisesRegex(AssertionError, '__getattr__'):
                check_module_attributes('writer', preamble + source + '\nglobals().update(edits)')
        for source in (
            'True and edits.clear()', 'edits.clear() if True else None',
            'if True: edits.clear()', 'if enabled: edits.clear()\nelse: edits.pop("__getattr__")',
        ):
            with self.subTest(source=source):
                check_module_attributes('reader', preamble + source + '\nglobals().update(edits)')

    def test_namespace_updates_keep_bound_copies_and_optional_loop_paths(self):
        preamble = "edits = {'__getattr__': load}\n"
        protected = (
            "make = edits.copy\nsnapshot = make()\nedits.clear()\nglobals().update(snapshot)",
            "safe = {}\nmake = edits.copy if active else safe.copy\nglobals().update(make())",
            "get_items = edits.items\nglobals().update(get_items())",
            "get_items = edits.items if active else {}.items\nview = get_items()\nglobals().update(view)",
            "get_items = edits.items\nput = globals().update\nput(get_items())",
            "put = globals().__ior__\nput(edits)",
            "make = edits.copy\nedits = {}\nglobals().update(make())",
            "make = edits.copy if active else edits.items\nsnapshot = make()\nedits.clear()\nglobals().update(snapshot)",
            "edits.clear()\nfor d in [edits]:\n    d.update(__getattr__=load)\nglobals().update(edits)",
            "for i in [1]:\n    if active: break\n    edits.clear()\nglobals().update(edits)",
            "view = edits.items()\nfor unused in candidates:\n    edits.clear()\nglobals().update(view)",
            "async def f():\n    async for item in candidates:\n        edits.clear()\n    globals().update(edits)",
            "while pending():\n    edits.clear()\nglobals().update(edits)",
            "for unused in candidates:\n    break\nelse:\n    edits.clear()\nglobals().update(edits)",
        )
        for source in protected:
            with self.subTest(source=source), self.assertRaisesRegex(AssertionError, "namespace write"):
                check_module_attributes("writer", preamble + source)
        for source in (
            "make = edits.copy\nsnapshot = make()\nsnapshot.clear()\nglobals().update(snapshot)",
            "get_items = edits.items\nview = get_items()\nedits.clear()\nglobals().update(view)",
            "get_items = edits.items if active else {}.items\nview = get_items()\nedits.clear()\nglobals().update(view)",
            "globals().update((edits and {}).copy())",
            "for d in [edits]:\n    d.clear()\nglobals().update(edits)",
            "while True:\n    edits.clear()\n    break\nglobals().update(edits)",
            "while False:\n    globals().update(edits)",
            "for unused in candidates:\n    pass\nelse:\n    edits.clear()\nglobals().update(edits)",
            "for unused in candidates:\n    edits.clear()\nedits.clear()\nglobals().update(edits)",
        ):
            with self.subTest(source=source):
                check_module_attributes("reader", preamble + source)

    def test_exception_paths_preserve_possible_namespace_updates(self):
        preamble = "edits = {'__getattr__': load}\nview = edits.items()\n"
        for source in (
            "try:\n    run()\n    edits.clear()\nexcept Error:\n    pass",
            "try:\n    run()\nexcept Error:\n    edits.pop('__getattr__')",
            "try:\n    run()\nexcept Error:\n    pass\nelse:\n    edits.clear()",
            "try:\n    run()\nexcept First:\n    pass\nexcept Second:\n    edits.clear()",
            "try:\n    run()\nexcept First:\n    pass\nexcept Second:\n    edits.clear()\nelse:\n    edits.clear()",
            "edits.clear()\ntry:\n    edits.update(__getattr__=load)\n    run()\n    edits.clear()\nexcept Error:\n    pass",
            "try:\n    run()\nexcept Error:\n    pass\nelse:\n    edits.clear()\nfinally:\n    globals().update(view)",
        ):
            with self.subTest(source=source), self.assertRaisesRegex(AssertionError, 'namespace write'):
                check_module_attributes('writer', preamble + source + '\nglobals().update(view)')
            if hasattr(ast, 'TryStar'):
                grouped = source.replace('except ', 'except* ')
                with self.subTest(grouped=grouped), self.assertRaisesRegex(AssertionError, 'namespace write'):
                    check_module_attributes('writer', preamble + grouped + '\nglobals().update(view)')
        for source in (
            "try:\n    run()\nexcept Error:\n    pass\nfinally:\n    edits.clear()",
            "try:\n    run()\nexcept Error:\n    edits.clear()\nelse:\n    edits.clear()",
            "try:\n    run()\nexcept First:\n    edits.clear()\nexcept Second:\n    edits.clear()\nelse:\n    edits.clear()",
        ):
            with self.subTest(source=source):
                check_module_attributes('reader', preamble + source + '\nglobals().update(view)')

    def test_script_json_route_survives_registration(self):
        import app
        from routers import script

        direct = get_app_routes(script.router)
        registered = get_app_routes(app.app)
        check_script_routes(direct, registered)

        # The public manifest reports APIRoute for both classes. Replace
        # only the object and leave all public route metadata intact.
        router = APIRouter()
        router.add_api_route('/probe', lambda: None)
        plain = get_app_routes(router)[0]['route']

        def replace_first(rows):
            return [dict(row, route=plain) if get_operation(row) == get_operation(direct[0]) else row
                    for row in rows]

        with self.assertRaisesRegex(AssertionError, 'router .*lost ScriptJSONRoute'):
            check_script_routes(replace_first(direct), registered)
        with self.assertRaisesRegex(AssertionError, 'app .*lost ScriptJSONRoute'):
            check_script_routes(direct, replace_first(registered))
        shadow = dict(direct[0], route=plain, methods=[*direct[0]['methods'], 'PATCH'])
        with self.assertRaisesRegex(AssertionError, 'app .*lost ScriptJSONRoute'):
            check_script_routes(direct, [shadow, *registered])
        extra = dict(direct[0], path='/second-path')
        with self.assertRaisesRegex(AssertionError, 'registration'):
            check_script_routes(direct, [*registered, extra])
        changed = [dict(row, route=direct[1]['route']) if get_operation(row) == get_operation(direct[0]) else row
                   for row in registered]
        with self.assertRaisesRegex(AssertionError, 'registration'):
            check_script_routes(direct, changed)
        with self.assertRaisesRegex(AssertionError, '70 distinct'):
            check_script_routes([*direct[:-1], direct[0]], registered)
        with self.assertRaisesRegex(AssertionError, 'registration'):
            check_script_routes(direct, [row for row in registered if get_operation(row) != get_operation(direct[0])])
        router.add_api_route('/api/uploads/{action}', lambda: None, methods=['POST'])
        catch_all = get_app_routes(router)[-1]
        check_script_routes(direct, [*registered, catch_all])
        with self.assertRaisesRegex(AssertionError, 'shadowed.*uploads/select'):
            check_script_routes(direct, [catch_all, *registered])

    def test_path_converter_overlap_agrees_with_starlette(self):
        # For each positive pair the witness is accepted by both regexes.
        # Negative pairs have incompatible literals or slash counts.
        for script, earlier, witness, expected in (
            ('/special', '/{prefix:path}/special', '/special', False),
            ('//special', '/{prefix:path}/special', '//special', True),
            ('/api/', '/api/{rest:path}', '/api/', True),
            ('/api', '/api/{rest:path}', '/api', False),
            ('/{id}', '/{prefix:path}/special', '/special', False),
            ('/api/{id}', '/api//{rest:path}', '/api/a', False),
            ('/api/{id}', '/api/', '/api/a', False),
            ('/api/status/{id}', '/{prefix:path}/special', '/api/status/special', True),
            ('/api/status/{id}', '/{a:path}x', '/api/status/x', True),
            ('/api/status/{id}', '/a{a:path}x', '/api/status/box', True),
            ('/api/status/{id}', '/b{a:path}x', '/api/status/box', False),
            ('/api/{id}/end', '/{a:path}x', '/api/a/end', False),
            ('/api/{id}/end', '/{a:path}d', '/api/a/end', True),
            ('/api/{id}/end', '/api/x{a:path}/end', '/api/x/end', True),
            ('/api/status/{id}/end', '/{a:path}/{b:path}x/end', '/api/status/x/end', True),
            ('/api/status/{id}/end', '/{a:path}t{b:path}x/end', '/api/status/x/end', True),
        ):
            with self.subTest(script=script, earlier=earlier):
                pattern = compile_path(earlier)[0]
                self.assertIsNotNone(compile_path(script)[0].fullmatch(witness))
                self.assertEqual(expected, bool(pattern.fullmatch(witness)))
                self.assertEqual(expected, overlaps_script_path(script, earlier, pattern))

    def test_nested_routers_mounts_and_narrower_paths(self):
        from routers import script

        direct = get_app_routes(script.router)
        nested = APIRouter()
        nested.include_router(script.router)
        application = FastAPI()
        application.include_router(nested)
        registered = get_app_routes(application)
        check_script_routes(direct, registered)

        subrouter = APIRouter()
        subrouter.add_api_route('/{action}', lambda: None, methods=['POST'])
        parent_router = APIRouter()
        parent_router.include_router(subrouter, prefix='/uploads')
        earlier = FastAPI()
        earlier.include_router(parent_router, prefix='/api')
        earlier.include_router(nested)
        with self.assertRaisesRegex(AssertionError, 'shadowed.*uploads/select'):
            check_script_routes(direct, get_app_routes(earlier))

        for path in ('/api/status/special', '/api/status/{number:int}', '/api/status/eta',
                     '/api/{section}/special', '/api/{section}/{number:int}'):
            plain = APIRouter()
            plain.add_api_route(path, lambda: None, methods=['GET'])
            with self.subTest(path=path), self.assertRaisesRegex(AssertionError, 'shadowed.*status'):
                check_script_routes(direct, [*get_app_routes(plain), *registered])
        plain = APIRouter()
        plain.add_api_route('/{prefix:path}/special', lambda: None, methods=['GET'])
        with self.assertRaisesRegex(AssertionError, 'shadowed'):
            check_script_routes(direct, [*get_app_routes(plain), *registered])
        for path in ('/other/{prefix:path}/special', '/{prefix:int}/status/special'):
            plain = APIRouter()
            plain.add_api_route(path, lambda: None, methods=['GET'])
            check_script_routes(direct, [*get_app_routes(plain), *registered])
        parent = FastAPI()
        parent.mount('/api/uploads', FastAPI())
        with self.assertRaisesRegex(AssertionError, 'shadowed.*uploads'):
            check_script_routes(direct, [*get_app_routes(parent), *registered])
        other = FastAPI()
        other.add_api_route('/copy', direct[0]['route'].endpoint)
        application.mount('/elsewhere', other)
        with self.assertRaisesRegex(AssertionError, 'app .*lost ScriptJSONRoute'):
            check_script_routes(direct, get_app_routes(application))
        mounted = FastAPI()
        child = FastAPI()
        child.include_router(nested)
        mounted.mount('/', child)
        check_script_routes(direct, get_app_routes(mounted))
        outer = FastAPI()
        outer.mount('/', mounted)
        check_script_routes(direct, get_app_routes(outer))
        # An unrelated earlier mount still intercepts the request.
        sibling = FastAPI()
        sibling.mount('/api/status', FastAPI())
        sibling.mount('/', mounted)
        with self.assertRaisesRegex(AssertionError, 'shadowed.*status'):
            check_script_routes(direct, get_app_routes(sibling))
        embedded = APIRouter()
        embedded.add_api_route('/{a:path}x', lambda: None, methods=['GET'])
        with self.assertRaisesRegex(AssertionError, 'shadowed'):
            check_script_routes(direct, [*get_app_routes(embedded), *registered])

    def test_mount_parameters_do_not_collide_with_the_remainder(self):
        from routers import script

        direct = get_app_routes(script.router)
        scope = dict(type='http', method='GET', path='/api/generate_script/preflight/example')
        # The mount needs a following slash even when its remainder is empty.
        parent = FastAPI()
        parent.mount('/api/status/{task}', Router())
        self.assertEqual(Match.NONE, parent.routes[-1].matches(dict(scope, path='/api/status/x'))[0])
        parent.include_router(script.router)
        check_script_routes(direct, get_app_routes(parent))

        for suffix in ('/{rest:path}', '/{rest}/{rest_:path}'):
            for prefix in ('/assets', '/api'):
                with self.subTest(prefix=prefix, suffix=suffix):
                    parent = FastAPI()
                    # An empty router isolates the mount. FastAPI's default
                    # OpenAPI route can independently shadow a script path.
                    parent.mount(prefix + suffix, Router())
                    mount = parent.routes[-1]
                    parent.include_router(script.router)
                    registered = get_app_routes(parent)
                    try:
                        if prefix == '/assets':
                            self.assertEqual(Match.NONE, mount.matches(scope)[0])
                            check_script_routes(direct, registered)
                        else:
                            self.assertEqual(Match.FULL, mount.matches(scope)[0])
                            with self.assertRaisesRegex(AssertionError, 'shadowed.*by /api/'):
                                check_script_routes(direct, registered)
                    except ValueError as exc:
                        self.fail(f'Guard could not compile valid mount {mount.path}: {exc}')

    def test_route_subclasses_must_preserve_the_depth_check(self):
        from core import ScriptJSONRoute
        from routers import script

        class Inherited(ScriptJSONRoute):
            pass

        class Unchecked(ScriptJSONRoute):
            get_route_handler = APIRoute.get_route_handler

        class DifferentLimit(ScriptJSONRoute):
            max_depth = ScriptJSONRoute.max_depth + 1

        direct = get_app_routes(script.router)
        first = direct[0]
        for cls in (Inherited, Unchecked, DifferentLimit):
            route = cls(first['path'], first['route'].endpoint, methods=first['methods'])
            changed = [dict(first, route=route), *direct[1:]]
            if cls is Inherited:
                check_script_routes(direct, changed)
                continue
            with self.subTest(cls=cls), self.assertRaisesRegex(AssertionError, 'lost ScriptJSONRoute'):
                check_script_routes(direct, changed)

    def test_finally_and_match_keep_possible_namespace_writes(self):
        for key, destination in (('__getattr__', 'globals()'), ('_gpu_lock', 'vars(owner)')):
            for body, should_refuse in (
                ("try:\n    run()\n    edits.clear()\nfinally:\n    DEST.update(edits)", True),
                ("try:\n    edits.clear()\n    run()\nfinally:\n    DEST.update(edits)", False),
                ("try:\n    run()\n    edits.clear()\nfinally:\n    pass\nDEST.update(edits)", False),
                ("try:\n    run()\n    edits.clear()\nexcept Error:\n    edits.clear()\n"
                 "finally:\n    DEST.update(edits)", True),
                ("try:\n    run()\n    edits.clear()\nexcept:\n    edits.clear()\n"
                 "finally:\n    DEST.update(edits)", False),
                ("try:\n    run()\nexcept Error:\n    edits.clear()\nelse:\n    run()\n    edits.clear()\n"
                 "finally:\n    DEST.update(edits)", True),
                ("with suppress(Error):\n    run()\n    edits.clear()\nDEST.update(edits)", True),
                ("with suppress(Error):\n    edits.clear()\n    run()\nDEST.update(edits)", False),
                ("with suppress(Error):\n    try:\n        run()\n    finally:\n        edits.clear()\n"
                 "DEST.update(edits)", False),
                ("async def f():\n    async with manager:\n        await run()\n        edits.clear()\n"
                 "    DEST.update(edits)", True),
                ("edits.clear()\nwith manager:\n    if active:\n        edits.update({KEY: replacement})\n"
                 "        run()\n        edits.clear()\nDEST.update(edits)", True),
                ("match enabled:\n    case True:\n        edits.clear()\n"
                 "    case False:\n        DEST.update(edits)", True),
                ("match enabled:\n    case True:\n        edits.clear()\nDEST.update(edits)", True),
                ("match enabled:\n    case True:\n        edits.clear()\n"
                 "    case _:\n        edits.clear()\nDEST.update(edits)", False),
                ("match n:\n    case 1 | _:\n        edits.clear()\nDEST.update(edits)", False),
                ("match n:\n    case (1 | _) as choice:\n        edits.clear()\nDEST.update(edits)", False),
                ("match n:\n    case 1 | _ if active:\n        edits.clear()\nDEST.update(edits)", True),
                ("match n:\n    case 1 | 2:\n        edits.clear()\nDEST.update(edits)", True),
                ("match n:\n    case _ if False:\n        DEST.update(edits)", False),
                ("match edits:\n    case alias:\n        DEST.update(alias)", True),
            ):
                body = body.replace('KEY', repr(key))
                text = f'edits = {{{key!r}: replacement}}\n' + body.replace('DEST', destination)
                with self.subTest(key=key, body=body):
                    guard = NamespaceWrites({key}, 'writer', module_only=key == '__getattr__')
                    if should_refuse:
                        with self.assertRaisesRegex(AssertionError, 'namespace write'):
                            guard.visit(ast.parse(text))
                    else:
                        guard.visit(ast.parse(text))
                if hasattr(ast, 'TryStar') and 'except Error:' in text:
                    with self.subTest(grouped=text), self.assertRaisesRegex(AssertionError, 'namespace write'):
                        guard = NamespaceWrites({key}, 'writer', module_only=key == '__getattr__')
                        guard.visit(ast.parse(text.replace('except Error:', 'except* Error:')))

    def test_match_guard_effects_reach_later_cases(self):
        for key, destination in (('__getattr__', 'globals()'), ('_gpu_lock', 'vars(owner)')):
            for body, should_refuse in (
                ("case _ if (edits := {KEY: replacement}) and False: pass\n"
                 "    case _: DEST.update(edits)", True),
                ("case _ if (edits := {KEY: replacement}) and True: pass\n"
                 "    case _: DEST.update(edits)", False),
                ("case _ if (edits := {'ordinary': replacement}) and False: pass\n"
                 "    case _: DEST.update(edits)", False),
                ("case alias if (edits := {KEY: replacement}) and False: pass\n"
                 "DEST.update(edits)", True),
                ("case _ if edits.update(payload) and False: pass\n"
                 "    case _: DEST.update(edits)", True),
                ("case _ if (edits := payload) and (True if active else True): pass\n"
                 "    case _: DEST.update(edits)", False),
                ("case _ if (edits := payload) and (False if active else False): pass\n"
                 "    case _: DEST.update(edits)", True),
                ("case _ if not ((edits := payload) or True): pass\n"
                 "    case _: DEST.update(edits)", True),
                ("case _ if not ((edits := payload) and False): pass\n"
                 "    case _: DEST.update(edits)", False),
                ("case _ if ((edits := {KEY: replacement}) if active else False): pass\n"
                 "    case _: DEST.update(edits)", False),
                ("case _ if (flag := (not (ready := False) if active else True)): pass\n"
                 "    case _: DEST.update(payload)", False),
                ("case _ if (flag := (active or True)): pass\n"
                 "    case _: DEST.update(payload)", False),
                ("case _ if (flag := (active and False)): DEST.update(payload)", False),
                ("case _ if (flag := (False if (ready := True) else True)): pass\n"
                 "    case _: DEST.update(payload)", True),
                ("case _ if active and (edits := {KEY: replacement}): pass\n"
                 "    case _: DEST.update(edits)", False),
                ("case _ if ((flag := True) or (edits := payload)) and False: pass\n"
                 "    case _: DEST.update(edits)", False),
                ("case alias if False: pass\n    case _: DEST.update(alias)", True),
                ("case alias if alias.clear() or False: pass\n    case _: DEST.update(alias)", False),
                ("case {'ordinary': value} if payload.clear() or True: pass\n"
                 "    case _: DEST.update(payload)", True),
                ("case _ if (edits := payload) and False: pass\n"
                 "    case _ if edits.clear() or False: pass\n    case _: DEST.update(edits)", False),
            ):
                text = ('payload = {KEY: replacement}\nedits = {}\nmatch payload:\n    ' + body).replace('KEY', repr(key))
                text = text.replace('DEST', destination)
                with self.subTest(key=key, body=body):
                    guard = NamespaceWrites({key}, 'writer', module_only=key == '__getattr__')
                    if should_refuse:
                        with self.assertRaisesRegex(AssertionError, 'namespace write'):
                            guard.visit(ast.parse(text))
                    else:
                        guard.visit(ast.parse(text))

    def test_nested_match_capture_survives_a_failed_guard(self):
        for subject, pattern, captured in (
            ("({'updates': payload},)", "({'updates': captured},)", 'captured'),
            ("{'a': payload}", "{'a': captured} | {'b': captured}", 'captured'),
            ("{'b': payload}", "{'a': captured} | {'b': captured}", 'captured'),
            ("[{}, payload, {}]", "[head, *tail, last]", 'tail[0]'),
            ("[payload, {}, {}]", "[head, *tail, last]", 'head'),
            ("[{}, {}, payload]", "[head, *tail, last]", 'last'),
            ("{'a': {}, 'b': payload}", "{'a': _, **remaining}", "remaining['b']"),
            ('payload', '{**remaining}', 'remaining'),
            ("[0, ('KEY', replacement), 1]", "[_, *pairs, _]", 'pairs'),
        ):
            for name in ('__getattr__', 'other'):
                source = (
                    f"payload = {{{name!r}: replacement}}\noriginal = {subject.replace('KEY', name)}\nsubject = original\n"
                    "payload = {}\nmatch subject:\n"
                    "    case _ if (subject := None): pass\n"
                    f"    case {pattern} if False: pass\n"
                    f"    case _: globals().update({captured})\n"
                )
                with self.subTest(name=name, subject=subject, captured=captured):
                    if name == '__getattr__':
                        with self.assertRaisesRegex(AssertionError, 'namespace write'):
                            check_module_attributes('fixture', source)
                    else:
                        check_module_attributes('fixture', source)
        check_module_attributes('fixture', "match {'__getattr__': hook, 'other': 1}:\n"
                                "    case {'__getattr__': _, **rest}: globals().update(rest)")
        check_module_attributes('fixture', "match [('__getattr__', hook), ('other', 1)]:\n"
                                "    case [first, *rest]: globals().update(rest)")
        check_module_attributes('fixture', "match [('other', 1), ('__getattr__', hook)]:\n"
                                "    case [*rest, last]: globals().update(rest)")
