"""A skip must ask whether the artifact is FINISHED, not whether it exists.

A partial result can cover the most common terms and omit the rarest.
The published counts let this test reproduce that split with synthetic terms.

Six chains define `artifact_complete()` for exactly this reason. On 2026-08-19
one of them - e_row_arms_20260817.sh - defined the helper at line 38 and never
called it, keeping the bare `-e` test it was written to replace. That is the
class this file guards: a fix that was written and not wired up.
"""
import glob
import os
import re
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CHAINS = sorted(glob.glob(os.path.join(REPO, "run_chains", "*.sh")))


def source_of(path):
    with open(path, encoding="utf-8") as handle:
        return handle.read()


class ChainSkipGuardTest(unittest.TestCase):
    def test_a_chain_that_defines_the_completeness_helper_calls_it(self):
        unused = []
        for path in CHAINS:
            source = source_of(path)
            if "artifact_complete()" not in source:
                continue
            calls = re.findall(r'(?<!\w)artifact_complete\s+"', source)
            if not calls:
                unused.append(os.path.basename(path))
        self.assertEqual([], unused,
                         "these define artifact_complete and never call it, "
                         "which means their skip is still the bare existence "
                         "test the helper was written to replace: %s" % unused)

    def test_no_chain_skips_on_existence_alone(self):
        """`[ -e "$out" ] && continue` with no completeness check beside it."""
        offenders = []
        for path in CHAINS:
            for number, line in enumerate(source_of(path).splitlines(), 1):
                stripped = line.strip()
                if stripped.startswith("#"):
                    continue
                # A skip is an existence test that leads to `continue` on the
                # same line, with nothing else consulted.
                if not re.search(r'\[\s*-[ef]\s+"\$\{?\w+\}?"\s*\]', stripped):
                    continue
                if "continue" not in stripped:
                    continue
                if "artifact_complete" in stripped or "complete" in stripped:
                    continue
                offenders.append("%s:%d %s" % (os.path.basename(path), number,
                                               stripped[:70]))
        self.assertEqual([], offenders,
                         "an artifact that exists is not an artifact that "
                         "finished:\n  " + "\n  ".join(offenders))

    def test_the_known_partial_artifact_would_be_rejected(self):
        """The real completion guard rejects the partial set and accepts the full set."""
        import json
        from experiments.respelling_completion import get_respelling_document_completion_error

        partial = os.path.join(REPO, "ab_test_runtime", "experiments",
                               "respelling_e_row__ay_n1200.json")
        with open(partial, encoding="utf-8") as handle:
            published = json.load(handle)
        finished, considered = published["counts"]["results"], published["candidates_considered"]
        self.assertEqual((1129, 1200), (finished, considered))
        rows = [{"term": f"T{i}"} for i in range(considered)]
        document = {"results": rows[:finished], "candidates_considered": considered}
        self.assertEqual("result row count differs from candidates considered",
                         get_respelling_document_completion_error(document, considered))
        self.assertIsNone(get_respelling_document_completion_error(
            {**document, "results": rows}, considered))


if __name__ == "__main__":
    unittest.main()
