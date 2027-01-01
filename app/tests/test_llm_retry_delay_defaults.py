"""The LLM retry-delay defaults have one source: LLMConfig (#2805).

Six call sites used to repeat 1, 2, 30 and 0.2 as ``llm.get(...)``
fallbacks, so a change to one copy left the others behind.
"""
import ast
import io
import json
import sys
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import find_nicknames
import generate_personas
import generate_script
import llm_provider
import review_script
import cliff_speaker_dedupe
import three_pass_generate
import ruijerd_script_recovery_admission
from tests.refactor_patch_helpers import patch_family
from config_settings import LLMConfig, get_llm_retry_delay_settings
from tests.test_support import app_python_files
import badigadi_artifacts
import badigadi_llm
from tests.refactor_patch_helpers import patch_family

APP = Path(__file__).resolve().parent.parent
FIELDS = ("retry_initial_delay_seconds", "retry_multiplier",
          "retry_max_delay_seconds", "retry_jitter")
# (file, function, config argument) for every site that builds retry settings from an llm dict.
SITES = (("badigadi_llm.py", "get_failover_request_policy", "config"),
         ("sylphiette_three_pass_settings.py", "get_three_pass_run_params", "llm"),
         ("sylphiette_three_pass_settings.py", "get_batch_config_digest", "failover"),
         ("generate_script.py", "main", "llm_config"),
         ("review_script.py", "main", "llm_config"),
         ("find_nicknames.py", "main", "llm"),
         ("elinalise_persona_llm.py", "_persona_params", "llm_config"),
         ("ruijerd_script_recovery_admission.py", "build_recovery_detail", "llm"))
# Configured values that differ from every LLMConfig default and from each other.
CONFIGURED = {"retry_initial_delay_seconds": 7, "retry_multiplier": 3,
              "retry_max_delay_seconds": 40, "retry_jitter": 0.5, "api_retry_limit": 5}
# Configured zeros (no retry, no wait, no jitter): a site that writes
# ``value or default`` replaces them. The multiplier's floor is 1.
ZEROS = {"retry_initial_delay_seconds": 0, "retry_multiplier": 1,
         "retry_max_delay_seconds": 0, "retry_jitter": 0, "api_retry_limit": 0}
# A stale ``llm`` mirror that differs from both, so a site that reads the
# mirror instead of the active profile reports the wrong values.
STALE = {"retry_initial_delay_seconds": 2, "retry_multiplier": 4,
         "retry_max_delay_seconds": 50, "retry_jitter": 0.1, "api_retry_limit": 1}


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

    def test_configured_values_reach_every_site(self):
        # #3164: the syntax-tree test below sees only the argument's name. A
        # site that rebinds its config first (llm = {}), reads the stale
        # ``llm`` mirror instead of the active profile, or replaces a
        # configured 0 with a default must fail here.
        for values in (CONFIGURED, ZEROS):
            llm = {"model_name": "fixture-model", "base_url": "http://localhost:1234/v1",
                   "api_key": "local", **values}
            config = {"llm_mode": "local", "generation": {}, "llm": {**llm, **STALE},
                      "llm_local": llm}
            for label, get_params, args in (
                    ("three_pass_generate.get_three_pass_run_params",
                     three_pass_generate.get_three_pass_run_params, (config, {})),
                    # Its caller picks the profile; this site reads what it is given.
                    ("generate_personas._persona_params",
                     generate_personas._persona_params, ("sys", 8192, llm, 500, 0.4)),
                    ("generate_script.main", _get_main_params, (generate_script, config)),
                    ("review_script.main", _get_main_params, (review_script, config)),
                    ("find_nicknames.main", _get_main_params, (find_nicknames, config))):
                with self.subTest(site=label, values=values):
                    params = get_params(*args)
                    self.assertEqual(values, {name: getattr(params, name) for name in values})

    def test_configured_values_reach_the_recovery_retry_profile(self):
        checkpoint = {"failed": {"pass": "attribute", "entries": [], "attempts": []}}
        for values in (CONFIGURED, ZEROS):
            llm = {"model_name": "fixture-model", "base_url": "http://localhost:1234/v1",
                   **values}
            config = {"llm_mode": "local", "llm": {**llm, **STALE}, "llm_local": llm}
            with self.subTest(values=values), \
                    patch.object(ruijerd_script_recovery_admission, "load_app_config", return_value=config):
                profile = ruijerd_script_recovery_admission.build_recovery_detail(checkpoint)["retry_profile"]
                self.assertEqual(values, {name: profile[name] for name in values})

    def test_configured_secondary_values_reach_the_failover_policy(self):
        for values in (CONFIGURED, ZEROS):
            with self.subTest(values=values):
                policy = generate_script.get_failover_request_policy(dict(values))
                self.assertEqual(values, {name: policy[name] for name in values})

    def test_failover_run_params_take_the_secondary_configured_values(self):
        # ensure_run_request_params is the runtime site that applies the
        # failover policy once a FailoverClient switches to its secondary.
        from openai import OpenAI
        sdk = OpenAI(base_url="http://fixture.invalid/v1", api_key="fixture", max_retries=0)
        self.addCleanup(sdk.close)
        wrapped = llm_provider.ConfiguredOpenAI(sdk, {})
        # The primary's own values differ from both secondaries in every field.
        primary = generate_script.LLMGenParams(context_length=8192, **STALE)
        for values in (CONFIGURED, ZEROS):
            with self.subTest(values=values):
                self.assertTrue(all(getattr(primary, name) != value
                                    for name, value in values.items()))
                secondary = {"base_url": "http://local.invalid/v1", "model_name": "local",
                             "api_key": "fixture", **values}
                client = llm_provider.FailoverClient(
                    wrapped, "remote", wrapped, "local",
                    secondary_label="local", secondary_config=secondary)
                with redirect_stdout(io.StringIO()):
                    client.failover({"category": "rate_limited"})
                with patch("lmstudio_settings.get_current_status", return_value={
                        "available": True, "loaded": True, "context_length": 8192,
                        "parallel": 1}):
                    effective = generate_script.ensure_run_request_params(client, primary)
                self.assertEqual(values, {name: getattr(effective, name) for name in values})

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


class RetryDelayConsumerTest(unittest.TestCase):
    """call_llm_for_entries turns the params' retry values into real waits (#3164)."""

    def _get_sleeps(self, api_retry_limit, failures, max_retries=0):
        params = generate_script.LLMGenParams(
            system_prompt="s", user_prompt_template="{batch}", temperature=0.0, max_tokens=64,
            api_retry_limit=api_retry_limit, retry_initial_delay_seconds=7, retry_multiplier=3,
            retry_max_delay_seconds=40, retry_jitter=0.5, on_api_exhaustion="fail")
        replies = [RateLimited("429")] * failures + [[{"type": "NARRATOR", "text": "He waited."}]]
        calls = []

        def create(**_kwargs):
            calls.append(1)
            reply = replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content=json.dumps(reply)), finish_reason="stop")],
                usage=None)

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        sleeps, spreads = [], []
        # The top of each jitter range, so a changed jitter changes the wait.
        def uniform(low, high):
            spreads.append((low, high))
            return high
        with tempfile.TemporaryDirectory() as tmp, \
                patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(tmp, "responses.log"))), \
                patch.object(generate_script.time, "sleep", sleeps.append), \
                patch.object(llm_provider.random, "uniform", uniform), \
                redirect_stdout(io.StringIO()):
            outcome = generate_script.call_llm_for_entries(
                client, "m", "sys", "user", params, log_name="t.log", label="T", max_retries=max_retries)
        return sleeps, spreads, len(calls), outcome

    def test_configured_delays_set_each_wait(self):
        sleeps, spreads, calls, outcome = self._get_sleeps(api_retry_limit=3, failures=3)
        # 7, 7*3 and 7*9 capped at 40, each raised by the 50% jitter and capped again.
        self.assertEqual([10.5, 31.5, 40], sleeps)
        self.assertEqual([(0.5, 1.5)] * 3, spreads)
        self.assertEqual(4, calls)
        self.assertEqual([{"type": "NARRATOR", "text": "He waited."}], outcome)

    def test_configured_retry_limit_sets_the_retry_count(self):
        sleeps, _, calls, outcome = self._get_sleeps(api_retry_limit=1, failures=3)
        self.assertEqual([10.5], sleeps)
        self.assertEqual(2, calls)
        # on_api_exhaustion="fail" gives up with no entries.
        self.assertEqual([], outcome)

    def test_configured_zero_limit_means_no_api_retry(self):
        # A configured 0 is "don't retry", not "unset": the run's own
        # max_retries applies only when the limit is None.
        for limit, sleeps_expected, calls_expected in ((0, [], 1), (None, [10.5, 31.5], 3)):
            with self.subTest(api_retry_limit=limit):
                sleeps, _, calls, _ = self._get_sleeps(api_retry_limit=limit, failures=2,
                                                       max_retries=2)
                self.assertEqual(sleeps_expected, sleeps)
                self.assertEqual(calls_expected, calls)


class RateLimited(Exception):
    status_code = 429


class _ParamsBuilt(Exception):
    pass


def _get_main_params(module, config):
    """Run ``module.main`` until it builds its LLMGenParams, and return them.

    The real config loader reads ``config`` from disk, so a value it drops or
    a site that ignores the loaded config both show up as a wrong field.
    """
    built = []

    class RecordedParams(generate_script.LLMGenParams):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            built.append(self)
            raise _ParamsBuilt

    with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
        root = Path(tmp)
        (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
        if module is generate_script:
            source = root / "input.txt"
            source.write_text("Anne waited for the boat. Then she went back to town.",
                              encoding="utf-8")
            argv = ["generate_script.py", str(source), "--output", str(root / "out.json")]
        else:
            source = root / "script.json"
            source.write_text(json.dumps([{"speaker": "ALICE", "text": "Synthetic line.",
                                           "instruct": "calm"}]), encoding="utf-8")
            argv = [f"{module.__name__}.py", "--input", str(source)]
            if module is find_nicknames:
                argv += ["--aliases-file", str(root / "aliases.json")]
        stack.enter_context(redirect_stdout(io.StringIO()))
        stack.enter_context(patch.object(sys, "argv", argv))
        stack.enter_context(patch.object(module, "get_runtime_data_dir", return_value=tmp))
        stack.enter_context(patch.object(module, "get_app_config_path",
                                         return_value=str(root / "config.json")))
        stack.enter_context(patch.object(module, "ensure_ideal_settings",
                                         return_value=(False, {}, "fixture")))
        stack.enter_context(patch.object(module, "make_run_client", return_value=None))
        if module is review_script:
            stack.enter_context(patch_family((module, cliff_speaker_dedupe), "LLMGenParams", RecordedParams))
        else:
            stack.enter_context(patch.object(module, "LLMGenParams", RecordedParams))
        if module is find_nicknames:
            stack.enter_context(patch.object(module, "ensure_cached_or_benchmarked_concurrency",
                                             return_value=1))
        try:
            module.main()
        except _ParamsBuilt:
            pass
    if len(built) != 1:
        raise AssertionError(f"{module.__name__}.main built {len(built)} LLMGenParams")
    return built[0]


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
