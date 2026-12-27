"""Guard saved audio identity and the script router's request depth checks."""

import ast
import unittest

from fastapi import APIRouter

from api_routes import get_app_routes
from tests.test_refactor_concurrency_guards import walk_module_scope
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
    for node in walk_module_scope(ast.parse(source, filename=module)):
        if (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == '__getattr__'
                or isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and node.id == '__getattr__'
                or isinstance(node, ast.alias) and (node.asname or node.name) == '__getattr__'):
            raise AssertionError(f'{module}:{node.lineno} defines module __getattr__')


def get_operation(row):
    return row['path'], tuple(row['methods'])


def check_script_routes(direct, registered):
    from core import ScriptJSONRoute

    keys = {get_operation(row) for row in direct}
    if len(direct) != 69 or len(keys) != 69:
        raise AssertionError('Expected 69 distinct script routes')
    included = [row for row in registered if get_operation(row) in keys]
    for source, rows in (('router', direct), ('app', included)):
        for row in rows:
            if not isinstance(row['route'], ScriptJSONRoute):
                raise AssertionError(f'{source} {get_operation(row)} lost ScriptJSONRoute')
    def endpoints(rows):
        return [(get_operation(row), row['route'].endpoint) for row in rows]

    if endpoints(direct) != endpoints(included):
        raise AssertionError('Script route registration changed')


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
        for source in ('def __getattr__(key): pass', 'if lazy:\n    __getattr__ = load',
                       'from helpers import get as __getattr__'):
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
        with self.assertRaisesRegex(AssertionError, 'registration'):
            check_script_routes(direct, [row for row in registered if get_operation(row) != get_operation(direct[0])])
