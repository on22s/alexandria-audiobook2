"""Guard saved audio identity and the script router's request depth checks."""

import ast
import unittest

from fastapi import APIRouter, FastAPI
from fastapi.routing import APIRoute
from starlette.routing import Mount, compile_path

from api_routes import get_app_routes
from tests.test_refactor_concurrency_guards import get_binding, get_name, walk_module_scope
from tests.test_take_code_identity import get_app_source, get_covered_modules


# Review any change to the take walk before accepting a new module. Even its
# import lines contribute to the identity of a saved recording.
COVERED = """
adapter_checkpoint_transaction audio_encoding_layout audio_export audio_generation_owner
audio_pcm_producer audio_streaming audio_validation clone_reference_cache delivery_clips
device_utils gpu_stats json_depth model_revisions project pronunciation qwen_tts_compat
silent_word_characters speech_numbers speech_policy speech_retry speech_text synthesis_audio
synthesis_input synthesis_recovery synthesis_recovery_cache synthesis_recovery_context
synthesis_recovery_identity synthesis_recovery_serving synthesis_render synthesis_settings
synthesis_storage_capability synthesis_windows synthesis_workspace take_publication
timeline_anchors tts tts_capabilities tts_diagnostics utils voice_manifest
""".split()


def check_module_attributes(module, source):
    tree = ast.parse(source, filename=module)
    hook = '__getattr__'
    aliases = {item.asname: item.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
               for item in node.names if item.asname}
    current = set()
    namespaces = set()

    def resolve(node):
        name = get_name(node)
        return aliases.get(name, name)

    def current_module(node):
        return ((isinstance(node, ast.Name) and node.id in current)
                or (isinstance(node, ast.Subscript) and resolve(node.value) == 'modules'
                    and isinstance(node.slice, ast.Name) and node.slice.id == '__name__'))

    def namespace(node):
        if isinstance(node, ast.Name):
            return node.id in namespaces
        if isinstance(node, ast.Call):
            return (resolve(node.func) == 'globals'
                    or resolve(node.func) == 'vars' and len(node.args) == 1 and current_module(node.args[0]))
        return isinstance(node, ast.Attribute) and node.attr == '__dict__' and current_module(node.value)

    # A class can implement its own hook. A global declaration or explicit
    # module write inside a class or a function still changes the module.
    for node in walk_module_scope(tree):
        if get_binding(node) == hook:
            raise AssertionError(f'{module}:{node.lineno} defines module {hook}')
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name):
                    if current_module(node.value):
                        current.add(target.id)
                    elif namespace(node.value):
                        namespaces.add(target.id)
                    elif isinstance(node.value, (ast.Attribute, ast.Name)):
                        aliases[target.id] = resolve(node.value)

    for node in ast.walk(tree):
        if isinstance(node, ast.Global):
            writes = hook in node.names
        elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
            writes = node.attr == hook and current_module(node.value)
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store):
            writes = isinstance(node.slice, ast.Constant) and node.slice.value == hook and namespace(node.value)
        elif isinstance(node, ast.Call) and resolve(node.func) == 'setattr' and len(node.args) == 3:
            writes = current_module(node.args[0]) and isinstance(node.args[1], ast.Constant) and node.args[1].value == hook
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and namespace(node.func.value):
            writes = any(kw.arg == hook for kw in node.keywords) or any(
                isinstance(item, ast.Constant) and item.value == hook for arg in node.args for item in ast.walk(arg))
        else:
            continue
        if writes:
            raise AssertionError(f'{module}:{node.lineno} writes module {hook}')


def get_operation(row):
    return row['path'], tuple(row['methods'])


def walk_registrations(rows):
    # FastAPI expands include_router in get_app_routes. Starlette Mount
    # keeps a separate application whose routes can reuse script endpoints.
    for row in rows:
        yield row
        route = row['route']
        if isinstance(route, Mount) and hasattr(route.app, 'routes'):
            for child in walk_registrations(get_app_routes(route.app)):
                yield dict(child, path=row['path'].rstrip('/') + child['path'])


def overlaps_script_path(path, earlier, pattern):
    """Each current script parameter matches one arbitrary path segment."""
    if pattern.fullmatch(path):
        return True
    if '{' not in path:
        return False
    # A single sample misses crossed patterns such as /api/{section}/special
    # and /api/status/{task_name}. Compare the fixed segments instead.
    parts = path.split('/')
    prior = earlier.split('/')
    if len(parts) != len(prior):
        return False
    for segment, other in zip(parts, prior, strict=True):
        if segment.startswith('{') and segment.endswith('}') and ':' not in segment:
            continue
        if '{' in segment:
            raise AssertionError(f'Review new script parameter pattern {path}')
        if not compile_path(other)[0].fullmatch(segment):
            return False
    return True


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
        route_path = row['path'] + ('/{rest:path}' if mount else '')
        pattern = compile_path(route_path)[0]
        if id(row) in guarded:
            method, = row['methods']
            for earlier, previous_path, regex, is_mount in previous:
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
    if len(direct) != 69 or len(keys) != 69 or any(len(row['methods']) != 1 for row in direct):
        raise AssertionError('Expected 69 distinct script routes')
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
                       'try:\n    __getattr__: object = load\nexcept Exception: pass',
                       'import sys\nsys.modules[__name__].__getattr__ = load',
                       'import sys as system\nsetattr(system.modules[__name__], "__getattr__", load)'):
            with self.subTest(source=source), self.assertRaisesRegex(AssertionError, '__getattr__'):
                check_module_attributes('split', source)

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
        with self.assertRaisesRegex(AssertionError, '69 distinct'):
            check_script_routes([*direct[:-1], direct[0]], registered)
        with self.assertRaisesRegex(AssertionError, 'registration'):
            check_script_routes(direct, [row for row in registered if get_operation(row) != get_operation(direct[0])])
        router.add_api_route('/api/uploads/{action}', lambda: None, methods=['POST'])
        catch_all = get_app_routes(router)[-1]
        check_script_routes(direct, [*registered, catch_all])
        with self.assertRaisesRegex(AssertionError, 'shadowed.*uploads/select'):
            check_script_routes(direct, [catch_all, *registered])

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
        parent = FastAPI()
        parent.mount('/api/uploads', FastAPI())
        with self.assertRaisesRegex(AssertionError, 'shadowed.*uploads'):
            check_script_routes(direct, [*get_app_routes(parent), *registered])
        other = FastAPI()
        other.add_api_route('/copy', direct[0]['route'].endpoint)
        application.mount('/elsewhere', other)
        with self.assertRaisesRegex(AssertionError, 'app .*lost ScriptJSONRoute'):
            check_script_routes(direct, get_app_routes(application))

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
