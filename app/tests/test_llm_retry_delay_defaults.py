"""The LLM retry-delay defaults have one source: LLMConfig (#2805).

Six call sites used to repeat 1, 2, 30 and 0.2 as ``llm.get(...)``
fallbacks, so a change to one copy left the others behind.
"""
import ast
import unittest
from pathlib import Path
from unittest.mock import patch

import generate_personas
import three_pass_generate
from config_settings import LLMConfig, get_llm_retry_delay_settings
from tests.test_support import app_python_files

APP = Path(__file__).resolve().parent.parent
FIELDS = ("retry_initial_delay_seconds", "retry_multiplier",
          "retry_max_delay_seconds", "retry_jitter")
# (file, function, config argument) for every site that builds retry settings from an llm dict.
SITES = (("three_pass_generate.py", "get_three_pass_run_params", "llm"),
         ("generate_script.py", "main", "llm_config"),
         ("review_script.py", "main", "llm_config"),
         ("find_nicknames.py", "main", "llm"),
         ("generate_personas.py", "_persona_params", "llm_config"),
         ("routers/script.py", "build_recovery_detail", "llm"))


def _patched_defaults(values):
    """Patch LLMConfig's field defaults for the duration of a with block."""
    fields = LLMConfig.model_fields
    return [patch.object(fields[name], "default", value) for name, value in values.items()]


class RetryDelayHelperTest(unittest.TestCase):
    def test_omitted_settings_take_llm_config_defaults(self):
        self.assertEqual({"retry_initial_delay_seconds": 1, "retry_multiplier": 2,
                          "retry_max_delay_seconds": 30, "retry_jitter": 0.2},
                         get_llm_retry_delay_settings({}))
        self.assertEqual({name: LLMConfig.model_fields[name].default for name in FIELDS},
                         get_llm_retry_delay_settings({"model_name": "m"}))

    def test_configured_settings_pass_through_unchanged(self):
        # Same as the old llm.get(name, default): a present key wins, even 0
        # or None, and the other keys still take their defaults.
        self.assertEqual({"retry_initial_delay_seconds": 0, "retry_multiplier": 3,
                          "retry_max_delay_seconds": 30, "retry_jitter": None},
                         get_llm_retry_delay_settings({"retry_initial_delay_seconds": 0,
                                                       "retry_multiplier": 3,
                                                       "retry_jitter": None}))

    def test_changed_llm_config_default_reaches_the_helper(self):
        patches = _patched_defaults({"retry_initial_delay_seconds": 7, "retry_jitter": 0.5})
        for active in patches:
            active.start()
        self.addCleanup(lambda: [active.stop() for active in patches])
        settings = get_llm_retry_delay_settings({})
        self.assertEqual(7, settings["retry_initial_delay_seconds"])
        self.assertEqual(0.5, settings["retry_jitter"])


class RetryDelaySitesTest(unittest.TestCase):
    def test_changed_llm_config_defaults_reach_the_run_params(self):
        new = {"retry_initial_delay_seconds": 7, "retry_multiplier": 3,
               "retry_max_delay_seconds": 40, "retry_jitter": 0.5}
        patches = _patched_defaults(new)
        for active in patches:
            active.start()
        self.addCleanup(lambda: [active.stop() for active in patches])
        config = {"llm_mode": "local", "generation": {},
                  "llm": {"model_name": "fixture-model", "base_url": "http://localhost:1234/v1"}}
        for label, params in (
                ("three-pass", three_pass_generate.get_three_pass_run_params(config, {})),
                ("personas", generate_personas._persona_params("sys", 8192, {}, 500, 0.4))):
            with self.subTest(site=label):
                self.assertEqual(new, {name: getattr(params, name) for name in FIELDS})

    def test_every_site_calls_the_helper_and_repeats_no_default(self):
        sites = {}
        stray = []
        helper = "get_llm_retry_delay_settings"
        for path in app_python_files(APP):
            relative = path.relative_to(APP).as_posix()
            if relative.startswith("tests/") or relative == "config_settings.py":
                continue
            source = path.read_text(encoding="utf-8")
            if helper not in source:
                continue
            tree = ast.parse(source)
            aliases = {helper}
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    aliases.update(item.asname for item in node.names if item.name == helper and item.asname)
            for function, call in _get_calls(tree):
                if (getattr(call.func, "id", None) in aliases
                        or getattr(call.func, "attr", None) == helper):
                    name = function.name if function else None
                    sites.setdefault((relative, name), []).append((function, call))
            # Any other use (helper = get_llm_retry_delay_settings) would hide a call site.
            called = {id(call.func) for _, call in _get_calls(tree)}
            stray.extend(f"{relative}:{node.lineno}" for node in ast.walk(tree)
                         if id(node) not in called
                         and ((isinstance(node, ast.Name) and node.id in aliases)
                              or (isinstance(node, ast.Attribute) and node.attr == helper)))

        self.assertEqual([], stray)

        self.assertEqual({(path, function) for path, function, _ in SITES}, set(sites))
        for path, function, config in SITES:
            with self.subTest(site=f"{path}:{function}"):
                helpers = sites[path, function]
                self.assertEqual(1, len(helpers))
                body, call = helpers[0]
                self.assertEqual([config], [ast.unparse(arg) for arg in call.args])
                self.assertFalse(call.keywords)
                self.assertEqual([], _get_retry_fallbacks(body))

    def test_no_app_module_repeats_a_retry_default(self):
        found = {}
        for path in app_python_files(APP):
            relative = path.relative_to(APP)
            if relative.parts[0] == "tests":
                continue
            fallbacks = _get_retry_fallbacks(ast.parse(path.read_text(encoding="utf-8")))
            if fallbacks:
                found[str(relative)] = fallbacks
        self.assertEqual({}, found)


def _get_calls(node, function=None):
    """Pair each call with its innermost function, or None at module level."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        function = node
    if isinstance(node, ast.Call):
        yield function, node
    for child in ast.iter_child_nodes(node):
        yield from _get_calls(child, function)


def _get_retry_fallbacks(tree):
    """Source of every ``x.get("retry_...", default)`` call under ``tree``."""
    return [ast.unparse(node) for node in ast.walk(tree)
            if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "get"
            and len(node.args) > 1 and isinstance(node.args[0], ast.Constant)
            and node.args[0].value in FIELDS]


if __name__ == "__main__":
    unittest.main()
