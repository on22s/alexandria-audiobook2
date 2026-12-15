"""Reader choices, damaged attributes and optional HTML ends (#3105, #3144, #3146)."""
import unittest

from bracket_html import get_html_lines, get_html_tag
from bracket_roles import _get_whole_bracket_shape, get_bracket_paragraphs
from pass_quality import iter_chunk_quote_analyses


class BracketHtmlTests(unittest.TestCase):
    def test_damaged_known_attributes_are_neither_messages_nor_dialogue(self):
        roles = {"angle": "speech"}
        for tag in ('<p class="unterminated>', '<p title="x"class="y">', '<p class=a=b>',
                    "<P id='unfinished>", "<div lang=en=us>"):
            with self.subTest(tag=tag):
                self.assertIsNone(get_html_tag(tag))
                self.assertIsNone(_get_whole_bracket_shape(tag))
                source = tag + '\n\n<Max HP=120>\n\n“Wait.”'
                analysis = next(iter_chunk_quote_analyses([source], bracket_roles=roles))
                self.assertEqual(["Wait."], [r["text"] for r in analysis["regions"] if r["type"] == "SPOKEN"])
                self.assertEqual(["<Max HP=120>"], [source[a:b] for a, b, _, _ in
                                                   get_bracket_paragraphs(source, analysis, roles)])
        for text in ("<Max HP=120>", "<p HP=a=b>", "<menu open>", "<p class=x>", "<input required required>"):
            self.assertEqual("angle", _get_whole_bracket_shape(text))
        for tag in ("<img controls>", "<audio loading=lazy>", "<template for=x>",
                    "<template shadowrootslotassignment=manual>"):
            self.assertIsNotNone(get_html_tag(tag))

    def test_bare_runs_prompt_once_per_line_but_sequences_stay_markup(self):
        for role in ("system", "speech"):
            roles = {"angle": role}
            for line in ("<Menu> <Map>", "<BR><HR>", "<Menu>\t<Map> <Search>"):
                with self.subTest(line=line, role=role):
                    source = "  " + line + "\n\n<p><br></p>"
                    analysis = next(iter_chunk_quote_analyses([source], bracket_roles=roles))
                    self.assertEqual([1], analysis["html_hints"])
                    self.assertEqual([(2, 2 + len(line), "angle", "hint_" + role)],
                                     get_bracket_paragraphs(source, analysis, roles))
            split = list(iter_chunk_quote_analyses(["<Menu>", "<Map>"], bracket_roles=roles))
            self.assertEqual([[1], [1]], [a["html_hints"] for a in split])
            valued = ['<Menu>', '<a href="x">']
            self.assertEqual([{0: "markup"}] * 2, get_html_lines(valued))

    def test_optional_groups_need_their_own_parent(self):
        for parent, child in (("table", "thead"), ("table", "tbody"), ("table", "tfoot"),
                              ("table", "colgroup"), ("select", "optgroup"), ("ruby", "rb"),
                              ("ruby", "rt"), ("ruby", "rtc"), ("ruby", "rp"), ("rtc", "rt")):
            for container, expected in ((parent, "markup"), ("div", "story")):
                with self.subTest(child=child, container=container):
                    chunks = [f"<{container}>", "First.", f"<{child}>", "Last.", f"</{container}>"]
                    self.assertEqual({0: expected}, get_html_lines(chunks)[2])

    def test_a_row_cannot_certify_a_section_outside_a_table(self):
        for parent, expected in (("div", "borderline"), ("table", "markup")):
            chunks = [f"<{parent}>", "<Tbody>", "<Tr>", f"</{parent}>"]
            self.assertEqual([{0: expected}] * 2, get_html_lines(chunks)[1:3])
        chunks = ["<div>", "<tbody>", "<tr>", "<td>", "</div>"]
        self.assertEqual([{0: "borderline"}] * 3, get_html_lines(chunks)[1:4])
        for row, expected in (("<tr>", "markup"), ("Text.", "story")):
            chunks = ["<table>", "<tbody>", row, "First.", "<td>", "Last.", "</table>"]
            self.assertEqual({0: expected}, get_html_lines(chunks)[4])

    def test_crossed_items_expire_with_the_list(self):
        chunks = ["<ul>", "<li>", "A", "<div>", "<li>", "B", "</div>", "</ul>", "Text.", "</li>", "Hi."]
        self.assertEqual(["markup"] * 6 + ["story"], [m[0] for m in get_html_lines(chunks) if m])
        # The outer closer must leave the inner item available for </li>.
        chunks = ["<ul>", "<li>", "A", "<ol>", "Next.", "<li>", "B", "</ul>", "Text.", "</li>"]
        self.assertEqual({0: "markup"}, get_html_lines(chunks)[5])
        # An earlier, unrelated item still has its own explicit end.
        chunks = ["<li>", "A", "<ul>", "<li>", "B", "</ul>", "Text.", "</li>"]
        self.assertEqual(["markup"] * 5, [m[0] for m in get_html_lines(chunks) if m])
