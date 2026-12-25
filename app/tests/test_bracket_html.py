"""Reader choices, damaged attributes and optional HTML ends (#3105, #3144, #3146)."""
import html.parser
import sys
import unittest
from unittest.mock import patch

from bracket_html import _TagParser, _parse_tag, get_html_lines, get_html_tag, is_damaged_html_tag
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


class OversizedNumericCharrefTests(unittest.TestCase):
    """Issue #4164: guard oversized numeric character references in HTML tags."""

    def test_5000_digit_decimal_and_hex_charrefs_do_not_crash_entry_points(self):
        dec_5000 = "&#" + "9" * 5000 + ";"
        hex_lower_5000 = "&#x" + "f" * 5000 + ";"
        hex_upper_5000 = "&#X" + "F" * 5000 + ";"
        for ref in (dec_5000, hex_lower_5000, hex_upper_5000):
            for tag in (
                f'<a href="{ref}">',
                f"<a href='{ref}'>",
                f"<a href={ref}>",
                f'<A HREF="{ref}" />',
            ):
                with self.subTest(tag=tag[:32]):
                    self.assertEqual(("a", {"href": "\ufffd"}), get_html_tag(tag))
                    self.assertFalse(is_damaged_html_tag(tag))
                    self.assertEqual([{0: "story"}], get_html_lines([tag]))
                    expected_paired = (
                        [{0: "story"}, {}, {0: "story"}]
                        if tag.endswith("/>")
                        else [{0: "markup"}, {}, {0: "markup"}]
                    )
                    self.assertEqual(
                        expected_paired,
                        get_html_lines([tag, "Link text.", "</a>"]),
                    )

        # Direct _parse_tag also handles non-tag data with 5000-digit charrefs.
        for raw in (dec_5000, f"<p>{dec_5000}</p>", f'<a href="{dec_5000}">{dec_5000}'):
            with self.subTest(raw=raw[:32]):
                parser = _parse_tag(raw)
                self.assertIsNotNone(parser)
        self.assertEqual(("a", {"href": "\ufffd"}), _parse_tag(f'<a href="{dec_5000}">{dec_5000}').tag)

    def test_leading_zeros_and_boundary_codepoints_preserve_html5_semantics(self):
        cases = [
            ("&#0;", "\ufffd"),
            ("&#" + "0" * 5000 + ";", "\ufffd"),
            ("&#x" + "0" * 5000 + ";", "\ufffd"),
            ("&#1;", ""),
            ("&#" + "0" * 5000 + "1;", ""),
            ("&#65;", "A"),
            ("&#" + "0" * 5000 + "65;", "A"),
            ("&#x41;", "A"),
            ("&#X41;", "A"),
            ("&#x" + "0" * 5000 + "41;", "A"),
            ("&#X" + "0" * 5000 + "41;", "A"),
            ("&#128;", "\u20ac"),
            ("&#" + "0" * 5000 + "128;", "\u20ac"),
            ("&#55296;", "\ufffd"),
            ("&#1114110;", ""),
            ("&#1114111;", ""),
            ("&#" + "0" * 5000 + "1114111;", ""),
            ("&#x10ffff;", ""),
            ("&#x" + "0" * 5000 + "10ffff;", ""),
            ("&#1114112;", "\ufffd"),
            ("&#" + "0" * 5000 + "1114112;", "\ufffd"),
            ("&#x110000;", "\ufffd"),
            ("&#x" + "0" * 5000 + "110000;", "\ufffd"),
            ("&#9999999;", "\ufffd"),
            ("&#10000000;", "\ufffd"),
            ("&#9999999999;", "\ufffd"),
            ("&#x1000000;", "\ufffd"),
            ("&#" + "9" * 4300 + ";", "\ufffd"),
            ("&#" + "9" * 4301 + ";", "\ufffd"),
        ]
        for ref, expected in cases:
            with self.subTest(ref=ref[:24], length=len(ref)):
                self.assertEqual(("a", {"href": expected}), get_html_tag(f'<a href="{ref}">'))

        # Audio/video src truthiness follows HTML5 decoded values.
        self.assertEqual([{0: "markup"}], get_html_lines(['<audio src="&#' + "9" * 5000 + ';">']))
        self.assertEqual([{0: "story"}], get_html_lines(['<audio src="&#' + "0" * 5000 + '1;">']))

    def test_malformed_incomplete_multiple_and_named_entities_keep_parity(self):
        dec_5000 = "&#" + "9" * 5000
        hex_5000 = "&#x" + "f" * 5000
        cases = [
            ('<a href="&#;">', "&#;"),
            ('<a href="&#x;">', "&#x;"),
            ('<a href="&#X;">', "&#X;"),
            ('<a href="&#">', "&#"),
            ('<a href="&#x">', "&#x"),
            ('<a href="&#abc;">', "&#abc;"),
            ('<a href="&#xzzz;">', "&#xzzz;"),
            ('<a href="&amp;&lt;&gt;">', "&<>"),
            (f'<a href="&amp;#{ "9" * 5000 };">', "&#" + "9" * 5000 + ";"),
            (f'<a href="&#38;#{ "9" * 5000 };">', "&#" + "9" * 5000 + ";"),
            (f'<a href="{dec_5000}">', "\ufffd"),
            (f'<a href="{dec_5000}abc">', "\ufffdabc"),
            (f'<a href="{dec_5000}=1">', "\ufffd=1"),
            (f'<a href="{hex_5000}g;">', "\ufffdg;"),
            ('<a href="&#' + "0" * 5000 + 'x41;">', "\ufffdx41;"),
            (f'<a href="&#65; {dec_5000}; &amp; &#x42; {hex_5000};">', "A \ufffd & B \ufffd"),
        ]
        for tag, expected_href in cases:
            with self.subTest(tag=tag[:36]):
                self.assertEqual(("a", {"href": expected_href}), get_html_tag(tag))

        # Multiple attributes, including boolean and mixed valid/oversized values.
        multi = f'<a download href="{dec_5000};" title="&#65;&amp;&#x42;" rel="&#x{"0" * 5000}43;">'
        self.assertEqual(
            ("a", {"download": None, "href": "\ufffd", "title": "A&B", "rel": "C"}),
            get_html_tag(multi),
        )

        # Unquoted self-closing tag keeps stdlib bare-value parsing.
        self.assertEqual(
            ("img", {"src": "\ufffd/"}),
            get_html_tag(f"<img src={dec_5000};/>"),
        )

    def test_damaged_unknown_and_custom_attribute_edge_tags(self):
        dec_5000 = "&#" + "9" * 5000 + ";"
        # Unknown tag or unknown attribute stays None/False without crashing.
        self.assertIsNone(get_html_tag(f'<unknown href="{dec_5000}">'))
        self.assertFalse(is_damaged_html_tag(f'<unknown href="{dec_5000}">'))
        self.assertIsNone(get_html_tag(f'<a bogus="{dec_5000}">'))
        self.assertFalse(is_damaged_html_tag(f'<a bogus="{dec_5000}">'))
        self.assertFalse(is_damaged_html_tag(f'<p bogus="{dec_5000}" class="unterminated>'))

        # Damaged known tags with oversized charrefs stay damaged and never leak speech quotes.
        damaged_tags = (
            f'<a href="{dec_5000}" href="other">',
            f'<a href="{dec_5000[:-1]}>',
            f'<a href="{dec_5000}" title="unterminated>',
            f'<a title="x"href="{dec_5000}">',
            f'<p class=="{dec_5000}">',
            f'<p class=a={dec_5000}>',
            f'<a href="{dec_5000}"> <p class="unterminated>',
        )
        for tag in damaged_tags:
            with self.subTest(tag=tag[:40]):
                self.assertIsNone(get_html_tag(tag))
                self.assertTrue(is_damaged_html_tag(tag))
                self.assertEqual([{0: None}], get_html_lines([tag]))
                source = "Before.\n\n" + tag + '\n\n“Hello.”'
                analysis = next(iter_chunk_quote_analyses([source], bracket_roles={"angle": "speech"}))
                self.assertEqual(["Hello."], [r["text"] for r in analysis["regions"] if r["type"] == "SPOKEN"])

        # Custom data-* attribute names are never rewritten or collided inside _parse_tag.
        distinct_names = "<p data-&#99999999=1 data-&#999999999=2>"
        parsed_distinct = _parse_tag(distinct_names)
        self.assertFalse(parsed_distinct.duplicate)
        self.assertEqual(
            ("p", {"data-&#99999999": "1", "data-&#999999999": "2"}),
            parsed_distinct.tag,
        )
        self.assertIsNone(get_html_tag(distinct_names))
        self.assertTrue(is_damaged_html_tag(distinct_names))
        oversized_attr_name = f"<p data-{dec_5000}=1>"
        parsed_oversized_name = _parse_tag(oversized_attr_name)
        self.assertFalse(parsed_oversized_name.duplicate)
        self.assertEqual(("p", {f"data-{dec_5000}": "1"}), parsed_oversized_name.tag)
        self.assertIsNone(get_html_tag(oversized_attr_name))
        self.assertTrue(is_damaged_html_tag(oversized_attr_name))

        # Declarations with oversized charrefs remain declarations.
        self.assertEqual(("!", {}), get_html_tag(f'<!ENTITY copy "{dec_5000}">'))
        self.assertFalse(is_damaged_html_tag(f'<!ENTITY copy "{dec_5000}">'))

        # Clamped parse_starttag restores rawdata and returns original endpos.
        tag_with_inner_tag = f'<a href="{dec_5000}" title="<p>">'
        self.assertEqual(("a", {"href": "\ufffd", "title": "<p>"}), get_html_tag(tag_with_inner_tag))
        multiline_tag = f'<a href="{dec_5000}" title="a\nb">'
        multiline_parser = _parse_tag(multiline_tag)
        self.assertEqual(("a", {"href": "\ufffd", "title": "a\nb"}), multiline_parser.tag)
        self.assertEqual((2, 3), multiline_parser.getpos())

        # Oversized hex charrefs are clamped before reaching stdlib unescape.
        seen_unescape_args = []
        real_unescape = html.parser.unescape

        def recording_unescape(value):
            seen_unescape_args.append(value)
            return real_unescape(value)

        with patch.object(html.parser, "unescape", side_effect=recording_unescape):
            self.assertEqual(("a", {"href": "\ufffd"}), get_html_tag('<a href="&#x' + "f" * 5000 + ';">'))
            self.assertEqual(("a", {"href": "\ufffd"}), get_html_tag('<a href="&#X' + "F" * 5000 + ';">'))
            self.assertEqual(
                ("a", {"href": ""}),
                get_html_tag('<a href="&#X' + "0" * 5000 + '10FFFF;">'),
            )
        self.assertEqual(3, len(seen_unescape_args))
        self.assertTrue(all(len(arg) < 32 for arg in seen_unescape_args), seen_unescape_args)

        # Clamped parse_starttag works when the tag starts at i > 0 and restores rawdata on error.
        offset_raw = f'a <a href="{dec_5000}" title="&#{"0" * 5000}128;">suffix'
        offset_parser = _TagParser()
        offset_parser.rawdata = offset_raw
        self.assertEqual(offset_raw.index(">") + 1, offset_parser.parse_starttag(2))
        self.assertEqual(offset_raw, offset_parser.rawdata)
        self.assertEqual(("a", {"href": "\ufffd", "title": "\u20ac"}), offset_parser.tag)

        raising_parser = _TagParser()
        raising_parser.rawdata = offset_raw
        with patch.object(raising_parser, "handle_starttag", side_effect=RuntimeError("boom")):
            with self.assertRaisesRegex(RuntimeError, "boom"):
                raising_parser.parse_starttag(2)
        self.assertEqual(offset_raw, raising_parser.rawdata)

    def test_guard_holds_even_at_minimum_int_max_str_digits(self):
        if not hasattr(sys, "set_int_max_str_digits"):
            return
        previous = sys.get_int_max_str_digits()
        self.addCleanup(sys.set_int_max_str_digits, previous)
        sys.set_int_max_str_digits(sys.int_info.str_digits_check_threshold)
        tag = '<a href="&#' + "9" * 1000 + ';" title="&#' + "0" * 1000 + '65;">'
        self.assertEqual(("a", {"href": "\ufffd", "title": "A"}), get_html_tag(tag))
