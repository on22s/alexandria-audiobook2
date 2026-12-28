"""Tests for app/lazy_regex.py and deferred regexes in core analysis modules."""

from concurrent.futures import ThreadPoolExecutor
import copy
import importlib
import os
import pickle
import re
import subprocess
import sys
import threading
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from hypothesis import given, strategies as st

import aisha_dash_dialogue
import aisha_quote_conventions
import almanfi_script_refusals
import atofe_redaction_patterns
import dialogue_spans
import language_prompt_packs
import lazy_regex
import linia_sentence_boundaries
import linia_token_windows
import luke_group_labels
import pass_quality
import perugius_review_parsing
import quotation_style
from tests import hypothesis_profile  # noqa: F401  (registers the profile)
from tests.pass_quality_family import PASS_QUALITY_FAMILY

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "app"


def _is_compiled(pattern: lazy_regex.LazyPattern) -> bool:
    return "search" in pattern.__dict__


def _collect_lazy_patterns(target: object) -> list[lazy_regex.LazyPattern]:
    found: list[lazy_regex.LazyPattern] = []
    seen: set[int] = set()
    stack: list[object] = [target]
    while stack:
        current = stack.pop()
        obj_id = id(current)
        if obj_id in seen:
            continue
        if isinstance(current, lazy_regex.LazyPattern):
            seen.add(obj_id)
            found.append(current)
        elif isinstance(current, types.ModuleType):
            seen.add(obj_id)
            for value in vars(current).values():
                if not isinstance(value, types.ModuleType):
                    stack.append(value)
        elif isinstance(current, dict):
            seen.add(obj_id)
            stack.extend(current.values())
        elif isinstance(current, (list, tuple, set, frozenset)):
            seen.add(obj_id)
            stack.extend(current)
    return found


class LazyRegexTests(unittest.TestCase):
    def test_metadata_unknown_attrs_repr_pickle_and_copy_stay_lazy(self):
        pat = lazy_regex.LazyPattern(r"(?P<word>[a-z]+)\s+(\d+)", re.IGNORECASE)
        self.assertEqual(r"(?P<word>[a-z]+)\s+(\d+)", pat.pattern)
        self.assertFalse(hasattr(pat, "cache_clear"))
        self.assertFalse(hasattr(pat, "does_not_exist"))
        with self.assertRaises(AttributeError):
            _ = pat.cache_clear
        self.assertIn("LazyPattern(", repr(pat))
        self.assertFalse(_is_compiled(pat))

        for roundtrip in (
            pickle.loads(pickle.dumps(pat)),
            copy.copy(pat),
            copy.deepcopy(pat),
        ):
            self.assertIsInstance(roundtrip, lazy_regex.LazyPattern)
            self.assertEqual((pat.pattern, pat._flags), (roundtrip.pattern, roundtrip._flags))
            self.assertFalse(_is_compiled(roundtrip))
        self.assertFalse(_is_compiled(pat))

        matched = pat.search("Hello 42")
        self.assertIsNotNone(matched)
        assert matched is not None
        self.assertEqual("Hello", matched.group("word"))
        self.assertTrue(_is_compiled(pat))

    def test_all_exposed_methods_and_metadata_match_re_compile(self):
        source = r"(?P<k>[a-z]+)=(\d+)"
        flags = re.IGNORECASE | re.MULTILINE
        lazy = lazy_regex.lazy_compile(source, flags)
        eager = re.compile(source, flags)
        sample = "a=1\nB=22\nc=333"

        self.assertEqual(eager.flags, lazy.flags)
        self.assertEqual(eager.groups, lazy.groups)
        self.assertEqual(dict(eager.groupindex), dict(lazy.groupindex))
        self.assertEqual(eager.search(sample).span(), lazy.search(sample).span())
        self.assertEqual(eager.match("x=9").groups(), lazy.match("x=9").groups())
        self.assertEqual(eager.fullmatch("x=9").groups(), lazy.fullmatch("x=9").groups())
        self.assertIsNone(lazy.fullmatch("x=9!"))
        self.assertEqual(
            [m.span() for m in eager.finditer(sample)],
            [m.span() for m in lazy.finditer(sample)],
        )
        self.assertEqual(eager.findall(sample), lazy.findall(sample))
        self.assertEqual(eager.split(sample), lazy.split(sample))
        self.assertEqual(eager.sub(r"\1:\2", sample), lazy.sub(r"\1:\2", sample))
        self.assertEqual(eager.subn(r"\1:\2", sample), lazy.subn(r"\1:\2", sample))
        self.assertEqual(eager.scanner(sample).search().span(), lazy.scanner(sample).search().span())

    def test_concurrent_first_compile_runs_once_per_pattern(self):
        real_compile = re.compile
        threads = 16

        def run_round() -> None:
            pat = lazy_regex.LazyPattern(r"([a-z]+)-(\d+)", re.IGNORECASE)
            barrier = threading.Barrier(threads)
            calls = 0
            count_lock = threading.Lock()

            def counting_compile(pattern, flags=0):
                nonlocal calls
                with count_lock:
                    calls += 1
                time.sleep(0.002)  # Hold the first compile open so that every thread overlaps it.
                return real_compile(pattern, flags)

            def worker(_idx: int) -> tuple[str, str] | None:
                barrier.wait(timeout=5)
                m = pat.search("Item-77")
                return m.groups() if m else None

            with patch.object(lazy_regex.re, "compile", side_effect=counting_compile):
                with ThreadPoolExecutor(max_workers=threads) as pool:
                    results = list(pool.map(worker, range(threads)))

            self.assertEqual(1, calls)
            self.assertEqual([("Item", "77")] * threads, results)

        for _ in range(40):
            run_round()

    def test_compile_error_does_not_poison_pattern(self):
        bad = lazy_regex.LazyPattern("[unclosed")
        with self.assertRaises(re.error):
            bad.search("text")
        self.assertFalse(_is_compiled(bad))
        with self.assertRaises(re.error):
            _ = bad.flags
        self.assertFalse(_is_compiled(bad))

        pat = lazy_regex.LazyPattern(r"ok-(\d+)")
        real_compile = re.compile
        with patch.object(lazy_regex.re, "compile", side_effect=RuntimeError("boom")):
            with self.assertRaises(RuntimeError) as caught:
                pat.match("ok-5")
        self.assertEqual("boom", str(caught.exception))
        self.assertFalse(_is_compiled(pat))
        with patch.object(lazy_regex.re, "compile", wraps=real_compile) as wrapped:
            self.assertEqual("5", pat.match("ok-5").group(1))
            self.assertEqual(1, wrapped.call_count)
        self.assertTrue(_is_compiled(pat))

    def test_compile_all_handles_cycles_containers_and_skips_module_getattr(self):
        p1 = lazy_regex.LazyPattern(r"a+")
        p2 = lazy_regex.LazyPattern(r"b+")
        p3 = lazy_regex.LazyPattern(r"c+")
        p4 = lazy_regex.LazyPattern(r"d+")

        child_mod = types.ModuleType("child_mod")
        child_mod.IGNORED = p4

        parent_mod = types.ModuleType("parent_mod")
        getattr_calls: list[str] = []
        parent_mod.SINGLE = p1
        parent_mod.MAPPING = {"inner": [p2, (p3,)]}
        parent_mod.CHILD = child_mod
        parent_mod.TEXT = "not iterable regex"
        parent_mod.RAW = b"bytes"
        cyclic_list: list[object] = [p2]
        cyclic_list.append(cyclic_list)
        cyclic_dict: dict[str, object] = {"p": p3}
        cyclic_dict["self"] = cyclic_dict
        parent_mod.CYCLIC_LIST = cyclic_list
        parent_mod.CYCLIC_DICT = cyclic_dict

        # Simulate a module-level __getattr__ hook that must never fire during vars() walk.
        class GuardedModule(types.ModuleType):
            def __getattr__(self, name: str):
                getattr_calls.append(name)
                raise AssertionError(f"unexpected __getattr__({name!r})")

        guarded = GuardedModule("guarded_mod")
        guarded.__dict__.update(parent_mod.__dict__)

        count = lazy_regex.compile_all(guarded)
        self.assertEqual(3, count)
        self.assertEqual([], getattr_calls)
        self.assertTrue(_is_compiled(p1))
        self.assertTrue(_is_compiled(p2))
        self.assertTrue(_is_compiled(p3))
        self.assertFalse(_is_compiled(p4))
        self.assertEqual(1, lazy_regex.compile_all(p4))
        self.assertTrue(_is_compiled(p4))

    def test_g1_compile_all_verifies_deferred_modules_and_metadata(self):
        roxy_unique: set[int] = set()
        for mod, expected_min in (
            (aisha_quote_conventions, 20),
            (aisha_dash_dialogue, 35),
            (dialogue_spans, 30),
            (linia_sentence_boundaries, 60),
            (linia_token_windows, 1),
            (luke_group_labels, 35),
            (almanfi_script_refusals, 4),
            (atofe_redaction_patterns, 39),
            (language_prompt_packs, 28),
            (perugius_review_parsing, 22),
            (quotation_style, 5),
            *((family_mod, 1) for family_mod in PASS_QUALITY_FAMILY),
        ):
            with self.subTest(module=mod.__name__):
                patterns = _collect_lazy_patterns(mod)
                self.assertGreaterEqual(len(patterns), expected_min)
                compiled = lazy_regex.compile_all(mod)
                self.assertEqual(len(patterns), compiled)
                if mod in PASS_QUALITY_FAMILY:
                    roxy_unique.update(id(pat) for pat in patterns)
                for pat in patterns:
                    self.assertTrue(_is_compiled(pat), repr(pat))
                    eager = re.compile(pat.pattern, pat._flags)
                    self.assertEqual(eager.flags, pat.flags)
                    self.assertEqual(eager.groups, pat.groups)
                    self.assertEqual(dict(eager.groupindex), dict(pat.groupindex))
        self.assertGreaterEqual(len(roxy_unique), 600)

        # Keep _TITLE_FRAME_STARTS flags in sync with its four source frames.
        frames = (
            pass_quality._EXPLICIT_NAME,
            pass_quality._PRINTED_LABEL,
            pass_quality._PRINTED_POST,
            pass_quality._QUOTED_ASSIGNMENT,
        )
        self.assertEqual(len(frames), len(pass_quality._TITLE_FRAME_STARTS))
        for frame, start_pat in zip(frames, pass_quality._TITLE_FRAME_STARTS, strict=True):
            self.assertEqual(frame.flags, start_pat.flags)
            self.assertEqual(frame.pattern.removesuffix("$"), start_pat.pattern)

    def test_printed_label_contrast_recognizes_lazy_pattern_match(self):
        # _contrasts_same_inscription checks that a Match came from _PRINTED_LABEL;
        # identity against the LazyPattern wrapper fails because Match.re is the
        # underlying compiled re.Pattern (#4261).
        plaque = (
            "The copper plaque read “Rev. Vale.” Only in her dream could she "
            "read those letters on the copper plaque, and in reality it was blank. "
        )
        self.assertFalse(
            pass_quality.is_attested_destination_cut(plaque + "He dashed past the Rev.", "Vale.")
        )
        self.assertTrue(
            pass_quality.is_attested_destination_cut(
                plaque
                + "The letters she remembered had worn away in the winter storms. "
                + "He dashed past the Rev.",
                "Vale.",
            )
        )
        explicit = pass_quality._EXPLICIT_NAME.search("Her full name was ")
        self.assertIsNotNone(explicit)
        self.assertFalse(
            pass_quality._contrasts_same_inscription(
                "In reality it was blank, and only in her dream could she read those letters on it.",
                explicit,
                "Rev. Vale",
            )
        )

    def test_g3_fresh_app_import_keeps_deferred_modules_lazy(self):
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONOPTIMIZE", None)
        roxy_names = [mod.__name__ for mod in PASS_QUALITY_FAMILY]
        probe = f"""
import importlib, json, types
import app, aisha_dash_dialogue, aisha_quote_conventions, dialogue_spans, lazy_regex, linia_sentence_boundaries, linia_token_windows, luke_group_labels
import almanfi_script_refusals, atofe_redaction_patterns, language_prompt_packs, perugius_review_parsing, quotation_style
pq_family = [importlib.import_module(name) for name in {roxy_names!r}]

def find_lazy(mod):
    found, seen, stack = [], set(), [mod]
    while stack:
        cur = stack.pop()
        cid = id(cur)
        if cid in seen:
            continue
        if isinstance(cur, lazy_regex.LazyPattern):
            seen.add(cid)
            found.append(cur)
        elif isinstance(cur, types.ModuleType):
            seen.add(cid)
            for v in vars(cur).values():
                if not isinstance(v, types.ModuleType):
                    stack.append(v)
        elif isinstance(cur, dict):
            seen.add(cid)
            stack.extend(cur.values())
        elif isinstance(cur, (list, tuple, set, frozenset)):
            seen.add(cid)
            stack.extend(cur)
    return found

stats = {{}}
pq_unique = set()
for mod in (aisha_quote_conventions, aisha_dash_dialogue, dialogue_spans, linia_sentence_boundaries, linia_token_windows, luke_group_labels, almanfi_script_refusals, atofe_redaction_patterns, language_prompt_packs, perugius_review_parsing, quotation_style, *pq_family):
    pats = find_lazy(mod)
    if mod.__name__ in {roxy_names!r}:
        pq_unique.update(id(p) for p in pats)
    stats[mod.__name__] = {{
        'total': len(pats),
        'compiled': sum('search' in p.__dict__ for p in pats),
    }}
stats['_pass_quality_family_unique'] = len(pq_unique)
print(json.dumps(stats))
"""
        done = subprocess.run(
            [sys.executable, "-c", probe],
            cwd=APP,
            env=env,
            capture_output=True,
            encoding="utf-8",
            timeout=60,
        )
        self.assertEqual(0, done.returncode, done.stderr)
        import json

        stats = json.loads(done.stdout.strip().splitlines()[-1])
        for name, expected_min in (
            ("aisha_quote_conventions", 20),
            ("aisha_dash_dialogue", 35),
            ("dialogue_spans", 30),
            ("linia_sentence_boundaries", 60),
            ("linia_token_windows", 1),
            ("luke_group_labels", 35),
            ("almanfi_script_refusals", 4),
            ("atofe_redaction_patterns", 39),
            ("language_prompt_packs", 28),
            ("perugius_review_parsing", 22),
            ("quotation_style", 5),
            *((family_name, 1) for family_name in roxy_names),
        ):
            with self.subTest(module=name):
                self.assertGreaterEqual(stats[name]["total"], expected_min)
                self.assertEqual(0, stats[name]["compiled"])
        self.assertGreaterEqual(stats["_pass_quality_family_unique"], 600)

    def test_fresh_no_site_import_stays_lazy_and_reloads_cleanly(self):
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONOPTIMIZE", None)
        probe = """
import aisha_dash_dialogue, aisha_quote_conventions, dialogue_spans, importlib, json, types
import lazy_regex, linia_sentence_boundaries, linia_token_windows, luke_group_labels, qwen_align, speaker_identity

def find_lazy(mod):
    found, seen, stack = [], set(), [mod]
    while stack:
        cur = stack.pop()
        cid = id(cur)
        if cid in seen:
            continue
        if isinstance(cur, lazy_regex.LazyPattern):
            seen.add(cid)
            found.append(cur)
        elif isinstance(cur, types.ModuleType):
            seen.add(cid)
            for v in vars(cur).values():
                if not isinstance(v, types.ModuleType):
                    stack.append(v)
        elif isinstance(cur, dict):
            seen.add(cid)
            stack.extend(cur.values())
        elif isinstance(cur, (list, tuple, set, frozenset)):
            seen.add(cid)
            stack.extend(cur)
    return found

stats = {}
for mod in (aisha_quote_conventions, aisha_dash_dialogue, dialogue_spans, linia_sentence_boundaries, linia_token_windows, luke_group_labels):
    pats = find_lazy(mod)
    stats[mod.__name__] = {
        'total': len(pats),
        'compiled': sum('search' in p.__dict__ for p in pats),
    }

reloaded = importlib.reload(lazy_regex)
assert reloaded is lazy_regex
assert importlib.reload(aisha_quote_conventions) is aisha_quote_conventions
assert importlib.reload(aisha_dash_dialogue) is aisha_dash_dialogue
assert importlib.reload(dialogue_spans) is dialogue_spans
assert importlib.reload(linia_sentence_boundaries) is linia_sentence_boundaries
assert importlib.reload(linia_token_windows) is linia_token_windows
assert importlib.reload(qwen_align) is qwen_align
assert importlib.reload(luke_group_labels) is luke_group_labels
assert importlib.reload(speaker_identity) is speaker_identity
print(json.dumps(stats))
"""
        done = subprocess.run(
            [sys.executable, "-S", "-c", probe],
            cwd=APP,
            env=env,
            capture_output=True,
            encoding="utf-8",
            timeout=30,
        )
        self.assertEqual(0, done.returncode, done.stderr)
        import json

        stats = json.loads(done.stdout.strip())
        self.assertGreaterEqual(stats["aisha_quote_conventions"]["total"], 20)
        self.assertEqual(0, stats["aisha_quote_conventions"]["compiled"])
        self.assertGreaterEqual(stats["aisha_dash_dialogue"]["total"], 35)
        self.assertEqual(0, stats["aisha_dash_dialogue"]["compiled"])
        self.assertGreaterEqual(stats["dialogue_spans"]["total"], 30)
        self.assertEqual(0, stats["dialogue_spans"]["compiled"])
        self.assertGreaterEqual(stats["linia_sentence_boundaries"]["total"], 60)
        self.assertEqual(0, stats["linia_sentence_boundaries"]["compiled"])
        self.assertGreaterEqual(stats["linia_token_windows"]["total"], 1)
        self.assertEqual(0, stats["linia_token_windows"]["compiled"])
        self.assertGreaterEqual(stats["luke_group_labels"]["total"], 35)
        self.assertEqual(0, stats["luke_group_labels"]["compiled"])

    @given(
        token=st.sampled_from(["alpha", "beta", "cat", "dog", "x", "ab"]),
        repeat=st.sampled_from(["", "+", "?"]),
        digit=st.booleans(),
        flags=st.sampled_from([0, re.IGNORECASE, re.MULTILINE, re.DOTALL]),
        text=st.text(alphabet="abcdegoABCT0123 \n-", max_size=24),
    )
    def test_hypothesis_matches_re_compile_and_compiles_once(self, token, repeat, digit, flags, text):
        pattern = f"(?P<head>({token}){repeat})" + (r"(\d*)" if digit else "")
        real_compile = re.compile
        eager = real_compile(pattern, flags)
        lazy = lazy_regex.LazyPattern(pattern, flags)
        with patch.object(lazy_regex.re, "compile", wraps=real_compile) as wrapped:
            self.assertEqual(eager.flags, lazy.flags)
            self.assertEqual(eager.groups, lazy.groups)
            self.assertEqual(dict(eager.groupindex), dict(lazy.groupindex))
            e_search, l_search = eager.search(text), lazy.search(text)
            self.assertEqual(e_search.span() if e_search else None, l_search.span() if l_search else None)
            e_match, l_match = eager.match(text), lazy.match(text)
            self.assertEqual(e_match.span() if e_match else None, l_match.span() if l_match else None)
            e_full, l_full = eager.fullmatch(text), lazy.fullmatch(text)
            self.assertEqual(e_full.span() if e_full else None, l_full.span() if l_full else None)
            self.assertEqual(eager.findall(text), lazy.findall(text))
            self.assertEqual(eager.split(text), lazy.split(text))
            self.assertEqual(eager.sub("Z", text), lazy.sub("Z", text))
            self.assertEqual(eager.subn("Z", text), lazy.subn("Z", text))
            self.assertEqual(1, wrapped.call_count)
