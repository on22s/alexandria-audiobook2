"""The gate that keeps every property test under the shared Hypothesis profile (#4791). The Ruff workflow runs the gate itself."""
import unittest

from tests.ruff_checks import get_hypothesis_imports_without_profile

IMPORT = "from hypothesis import given, strategies as st\n"
TEST = "@given(st.booleans())\ndef test_it(value): pass\n"


class HypothesisProfileGateTests(unittest.TestCase):
    def test_a_module_with_the_profile_passes(self):
        for profile in ("from tests import hypothesis_profile\n", "from tests import hypothesis_profile, test_support\n",
                        "import tests.hypothesis_profile  # noqa: F401\n", "from tests.hypothesis_profile import ACTIVE_SETTINGS\n",
                        "from . import hypothesis_profile\n", "from .hypothesis_profile import ACTIVE_SETTINGS\n",
                        "try:\n    from tests import hypothesis_profile\nexcept ImportError:\n    raise\n"):
            for source in (profile + IMPORT + TEST, IMPORT + profile + TEST):
                with self.subTest(source=source):
                    self.assertEqual([], get_hypothesis_imports_without_profile(source))

    def test_a_module_without_the_profile_fails(self):
        for name, source, lines in (
                ("no profile", IMPORT + TEST, [1]),
                ("each import", "import hypothesis\nimport json\nfrom hypothesis.stateful import rule\n", [1, 3]),
                ("a guarded import", "import os\nif os.name:\n    import hypothesis.strategies as st\n", [3]),
                ("the profile loads after the test", IMPORT + TEST + "from tests import hypothesis_profile\n", [1]),
                ("a decorator is part of the test", IMPORT + "@given(st.booleans())\n@staticmethod\ndef test_it(value): pass\n"
                                                             "from tests import hypothesis_profile\n", [1]),
                ("another module of that name", "import hypothesis_profile\nfrom tools import hypothesis_profile\n" + IMPORT + TEST, [3]),
                ("only a comment", "# from tests import hypothesis_profile\n" + IMPORT + TEST, [2]),
                ("only a text", "NOTE = 'from tests import hypothesis_profile'\n" + IMPORT + TEST, [2]),
                ("the profile in a function", IMPORT + "def load():\n    from tests import hypothesis_profile\n" + TEST, [1])):
            with self.subTest(name=name):
                self.assertEqual(lines, get_hypothesis_imports_without_profile(source))

    def test_an_import_in_a_function_needs_the_profile_there_or_in_the_module(self):
        def write(*lines):
            return "".join(f"{line}\n" for line in ("class Tests:", "    def test_it(self):", *(f"        {line}" for line in lines)))

        profile, hypothesis = "from tests import hypothesis_profile", "from hypothesis import given"
        self.assertEqual([], get_hypothesis_imports_without_profile(write(profile, hypothesis)))
        self.assertEqual([], get_hypothesis_imports_without_profile(profile + "\n" + write(hypothesis)))
        self.assertEqual([3], get_hypothesis_imports_without_profile(write(hypothesis)))
        self.assertEqual([5], get_hypothesis_imports_without_profile(write(profile) + "    def test_two(self):\n        import hypothesis\n"))

    def test_other_names_are_no_hypothesis_import(self):
        for source in ("import hypothesis_tools\n", "from tests import hypothesis_profile\n", "from tests.hypothesis import x\n", "hypothesis = 1\n"):
            with self.subTest(source=source):
                self.assertEqual([], get_hypothesis_imports_without_profile(source))


if __name__ == "__main__":
    unittest.main()
