"""Reader choices, damaged attributes and optional HTML ends (#3105, #3144, #3146)."""
import unittest

from bracket_html import get_html_lines, get_html_tag
from bracket_roles import _get_whole_bracket_shape, get_bracket_paragraphs
from pass_quality import iter_chunk_quote_analyses


class BracketHtmlTests(unittest.TestCase):
    def test_damaged_known_attributes_are_neither_messages_nor_dialogue(self):
        roles = {"angle": "speech"}
        for tag in ('<p class="unterminated>', '<p title="x"class="y">', '<p class=a=b>',
                    "<P id='unfinished>", "<div lang=en=us>", '<p class="a" class="b">',
                    "<p class=a class=b>", "<input required required>", "<P CLASS='a' class='b'>",
                    '<p title="a>b" title="b">', '<p class="a"class="b">'):
            with self.subTest(tag=tag):
                self.assertIsNone(get_html_tag(tag))
                self.assertIsNone(_get_whole_bracket_shape(tag))
                source = tag + '\n\n<Max HP=120>\n\n“Wait.”'
                analysis = next(iter_chunk_quote_analyses([source], bracket_roles=roles))
                self.assertEqual(["Wait."], [r["text"] for r in analysis["regions"] if r["type"] == "SPOKEN"])
                self.assertEqual(["<Max HP=120>"], [source[a:b] for a, b, _, _ in
                                                   get_bracket_paragraphs(source, analysis, roles)])
        for text in ("<Max HP=120>", "<p HP=a=b>", "<menu open>", "<p class=x>", "<p hp=a hp=b>",
                     "<input required required hp=10>", "<input required disabled>"):
            self.assertEqual("angle", _get_whole_bracket_shape(text))
        for tag in ("<img controls>", "<audio loading=lazy>", "<template for=x>",
                    "<template shadowrootslotassignment=manual>"):
            self.assertIsNotNone(get_html_tag(tag))

    def test_bare_runs_prompt_once_per_line_but_sequences_stay_markup(self):
        for role in ("system", "speech"):
            roles = {"angle": role}
            for line in ("<Menu> <Map>", "<BR><HR>", "<Menu>\t<Map> <Search>"):
                with self.subTest(line=line, role=role):
                    source = "  " + line + "\n\nText.\n\n<p><br></p>"
                    analysis = next(iter_chunk_quote_analyses([source], bracket_roles=roles))
                    self.assertEqual([1], analysis["html_hints"])
                    self.assertEqual([(2, 2 + len(line), "angle", "hint_" + role)],
                                     get_bracket_paragraphs(source, analysis, roles))
            for line in ("<p><br></p>", "<Menu> </Map>", "<Menu/> <Map/>", "<p class=x> <br>",
                         "<input required> <br>", "<!-- x --> <br>"):
                with self.subTest(line=line, role=role):
                    analysis = next(iter_chunk_quote_analyses([line], bracket_roles=roles))
                    self.assertEqual({0: "markup"}, analysis["html_lines"])
                    self.assertEqual([], get_bracket_paragraphs(line, analysis, roles))
            split = list(iter_chunk_quote_analyses(["<Menu>", "<Map>"], bracket_roles=roles))
            self.assertEqual([[1], [1]], [a["html_hints"] for a in split])
            valued = ['<Menu>', '<a href="x">']
            self.assertEqual([{0: "markup"}] * 2, get_html_lines(valued))

        for chunks in (
                ["<table>", "<tr><td>", "Cell one.", "<tr><td>", "Cell two.", "</table>"],
                ["<ul>", "<li><p>", "Item one.", "</ul>"],
                ["<body><div>", "Text here.", "</div></body>"],
                ["<body><div>", "Text here.", "</div>", "</body>"],
                ["<table>", "<tr><td>", "Cell.", "</td></tr>", "</table>"],
                ["Hi.", "<div><p>", "Some text.", "</p></div>", "Bye."],
                ["<Menu> <Map>", '<a href="x">'], ["<!DOCTYPE html>", "<Menu> <Map>"],
                ["<Menu> <Map>", "<p><br></p>"],
                ["<!-- x --> <br>", "<Menu>"], ["<p class=x> <br>", "<Menu>"],
                ["<div><form>", "Name.", "<input>", "Text.", "</form>"],
                ["<form>", "Name.", "<input><br>", "Text.", "</form>"],
                ["<div><div>", "Text.", "</div>", "More.", "</div>"],
                ["<ul><li>", "Item.", "</ul>", "After.", "</li>"]):
            with self.subTest(chunks=chunks):
                expected = [{0: "markup"} if line.startswith("<") else {} for line in chunks]
                if chunks[-1] == "</li>":
                    expected[-1] = {0: "story"}
                self.assertEqual(expected, get_html_lines(chunks))
                source = "\n\n".join(chunks)
                roles = {"angle": "speech"}
                analysis = next(iter_chunk_quote_analyses([source], bracket_roles=roles))
                self.assertEqual([], analysis["html_hints"])
                self.assertEqual(["</li>"] if chunks[-1] == "</li>" else [],
                                 [source[a:b] for a, b, _, _ in get_bracket_paragraphs(source, analysis, roles)])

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
        for line in ("<tr><td>", "<tbody><tr>", "<Menu> <Map>"):
            with self.subTest(line=line):
                self.assertEqual([{}, {0: "borderline"}, {}], get_html_lines(["Before.", line, "After."]))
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

    def test_a_damaged_tag_beside_another_tag_never_speaks(self):
        # L1: one damaged tag on a line of tags keeps its values out of speech.
        for role in ("speech", "system"):
            for line in ('<p class="a" class="b"> <br>', '<p class="x> <br>',
                         '<br> <p class="x>', '<p title="x"class="y"><br>'):
                with self.subTest(line=line, role=role):
                    source = "She looked.\n\n" + line + "\n\n“Go,” he said."
                    analysis = next(iter_chunk_quote_analyses([source], bracket_roles={"angle": role}))
                    self.assertEqual(["Go,"], [r["text"] for r in analysis["regions"] if r["type"] == "SPOKEN"])

    def test_closers_pair_the_latest_opening_and_inline_text_stays_story(self):
        # N2: a closer pairs the latest open element of its name.
        self.assertEqual([{0: "borderline", 7: "markup", 17: "markup"}],
                         get_html_lines(["<div>\n\n<div>\n\nA\n\n</div>\n\nB"]))
        # N1: a run's own opening takes the closer, as when its tags sit on separate lines.
        self.assertEqual([{0: "story", 14: "markup", 42: "markup"}],
                         get_html_lines(["<div>\n\nText.\n\n<div><span class=x>\n\nMore.\n\n</div>\n\nEnd."]))
        # N3: text between tags on one line is story, not markup.
        self.assertEqual([{}], get_html_lines(["Story one.\n\n<b>Bold</b>\n\nStory two."]))
