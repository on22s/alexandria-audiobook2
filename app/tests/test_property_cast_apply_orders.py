"""Property test: in any order of clicks and replies, a cast review never hides what its Apply button does.

#4591: Apply is off, with a note, exactly while an earlier save of the same kind runs. #4593 and #4656: the end of a save
is told once, on the page or in a toast. #4656: the voice cards reload after each save to the open book that worked.
#4675: the panel shows the view that the user opened last, whatever reload or match ends later.
#4719: the page says when a reload closes a match, a new match clears that message, and a match selects the server's voice.
The page code is real. The server replies are synthetic.
"""
import json
from pathlib import Path
import subprocess
import unittest

from hypothesis import example, given, strategies as st

from tests import hypothesis_profile
from tests.frontend_source import build_frontend_js_dir

SOURCE = build_frontend_js_dir() / "app-core.js"
FIXTURE = Path(__file__).with_name("cast_apply_orders_fixture.js")
STEPS = ("review one", "review many", "apply", "other cast", "cancel", "pick books", "collapse",
         "one succeeds", "one fails", "many succeeds", "many fails")
# Two of three steps open or apply a review, so most orders reach a second review during a save.
STEP = st.one_of(st.sampled_from(STEPS[:3]), st.sampled_from(STEPS[:3]), st.sampled_from(STEPS))
VIEW_FIXTURE = Path(__file__).with_name("cast_panel_view_orders_fixture.js")
VIEW_OPENS = ("review", "form", "picker", "bulk review")
VIEW_REPLIES = ("match ends", "match fails", "apply", "save ends", "save ends, cards fail", "reload", "reload ends")
VIEW_STEP = st.one_of(st.sampled_from(VIEW_OPENS), st.sampled_from(VIEW_REPLIES), st.sampled_from(VIEW_REPLIES),
                      st.sampled_from(("cancel", "other cast")))
MESSAGE_FIXTURE = Path(__file__).with_name("cast_panel_message_orders_fixture.js")
MESSAGE_CHANGES = ("own voice changes", "shared voice changes", "lines change")
MESSAGE_STEP = st.one_of(st.sampled_from(("review", "bulk review")), st.sampled_from(MESSAGE_CHANGES),
                         st.sampled_from(("reload", "match ends")), st.sampled_from(("reload", "match ends", "manual match ends")),
                         st.sampled_from(("match fails", "apply", "save ends", "form", "picker", "cancel")))


class CastApplyOrderPropertyTests(unittest.TestCase):
    def test_uses_shared_hypothesis_profile(self):
        configured = hypothesis_profile.given_test_settings(__import__(__name__, fromlist=["*"]))
        self.assertTrue(configured)
        for name, value in configured.items():
            self.assertEqual(hypothesis_profile.ACTIVE_SETTINGS, value, name)

    @given(steps=st.lists(STEP, min_size=3, max_size=14))
    @example(steps=["review one", "apply", "review one", "apply", "one succeeds", "apply"])  # #4591
    @example(steps=["review many", "apply", "review many", "many succeeds"])  # #4593
    @example(steps=["review many", "apply", "review many", "many fails"])  # #4593
    @example(steps=["review one", "apply", "cancel", "one succeeds"])  # #4656
    @example(steps=["review one", "apply", "review one", "one fails"])  # #4656
    @example(steps=["review one", "apply", "collapse", "one succeeds"])  # #4656
    def test_apply_and_its_result_are_never_hidden(self, steps):
        result = subprocess.run(["node", str(FIXTURE), str(SOURCE), json.dumps(steps)],
                                capture_output=True, text=True, encoding="utf-8", timeout=30)
        self.assertEqual(0, result.returncode, result.stderr)

    @given(steps=st.lists(VIEW_STEP, min_size=3, max_size=16))
    @example(steps=["review", "match ends", "apply", "save ends, cards fail", "reload ends"])  # #4675
    @example(steps=["review", "match ends", "apply", "save ends", "review", "match ends", "reload ends"])  # #4675
    @example(steps=["review", "form", "match ends"])  # #4675
    def test_a_late_reload_or_match_never_replaces_the_newest_view(self, steps):
        result = subprocess.run(["node", str(VIEW_FIXTURE), str(SOURCE), json.dumps(steps)],
                                capture_output=True, text=True, encoding="utf-8", timeout=30)
        self.assertEqual(0, result.returncode, result.stderr)

    @given(steps=st.lists(MESSAGE_STEP, min_size=3, max_size=16))
    @example(steps=["review", "own voice changes", "reload", "match ends", "review", "match ends"])  # #4719, item 1
    @example(steps=["bulk review", "match fails", "bulk review", "match ends"])  # #4719, item 1
    @example(steps=["review", "lines change", "reload", "match ends"])  # #4719, item 2
    @example(steps=["bulk review", "lines change", "reload", "match ends"])  # #4719, item 2
    @example(steps=["own voice changes", "review", "match ends", "apply"])  # #4719, item 3
    @example(steps=["own voice changes", "bulk review", "match ends", "apply"])  # #4719, item 3
    @example(steps=["own voice changes", "reload", "review", "match ends", "apply", "lines change", "reload", "save ends"])
    @example(steps=["shared voice changes", "own voice changes", "reload", "review", "match ends", "apply"])  # #4729
    @example(steps=["shared voice changes", "reload", "own voice changes", "bulk review", "match ends", "apply"])
    @example(steps=["shared voice changes", "own voice changes", "reload", "own voice changes", "review", "match ends"])
    @example(steps=["shared voice changes", "reload", "own voice changes", "review", "manual match ends"])
    @example(steps=["shared voice changes", "own voice changes", "reload", "own voice changes", "bulk review", "manual match ends"])
    @example(steps=["shared voice changes", "reload", "shared voice changes", "review", "manual match ends"])
    def test_a_closed_match_is_told_and_a_match_selects_the_voice_of_the_server(self, steps):
        result = subprocess.run(["node", str(MESSAGE_FIXTURE), str(SOURCE), json.dumps(steps)],
                                capture_output=True, text=True, encoding="utf-8", timeout=30)
        self.assertEqual(0, result.returncode, result.stderr)


if __name__ == "__main__":
    unittest.main()
