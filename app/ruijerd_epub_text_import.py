from array import array
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
import difflib
from functools import partial
import hashlib
from html.entities import html5 as HTML_ENTITIES
import io
import logging
import re
import stat
import struct
from typing import Any
import unicodedata
import xml.parsers.expat as expat
import zipfile
import zlib
from xml.etree.ElementTree import ParseError
from xml.sax.saxutils import quoteattr
from scene_breaks import is_scene_break_ornament
from speech_policy import SCENE_BREAK_MARKER
from utils import get_unsafe_text_controls, is_nonverbal_text
from ruby_text import RUBY_TAG, RubyCollector
from alexandria_alignment import (
    HTML_RCDATA_TAGS,
    get_epub_word_text,
    HTML_SKIPPED_TAGS,
    HTML_SKIP_OPEN_RE,
    XHTML_HEAD_OPEN_RE,
    needs_xhtml_projection,
    cut_xml_subtrees,
    get_tolerant_xhtml_markup,
    HtmlFlowParser,
    HTML_BLOCKS,
    HTML_CONTAINERS,
    HTML_HEADINGS,
    HTML_VOID_TAGS,
    MAX_HTML_DEPTH,
    check_epub_html_limits,
    get_xhtml_text_cut,
    EPUB_XML_DECL_MAX_BYTES,
    decode_epub_markup,
    EpubMarkupRefusal,
    EpubNamespaceGuard,
    get_epub_mixed_encoding_count,
    get_epub_navigation_export_bytes,
    get_epub_utf8_recovery,
    get_epub_xml_parser_encoding,
    unescape_html_bounded,
    validate_epub_manifest_ids,
    html_hidden_handling_applies,
    is_safe_epub_member_name,
    is_well_formed_xml,
    validate_epub_archive,
)
from epub_html5 import Html5Reader
from epub_package import (
    EpubAmbiguousResourceError,
    UnsafeEpubMember,
    get_epub_navigation_omissions,
    EpubNavigationEvidence,
    _normalize_toc_label,
    _TITLE_PRESENT_RATIO,
    EpubMissingSpineResourceError,
    EpubResourceResolver,
    MAX_EPUB_XML_MEMBER_BYTES,
    _prepare_navigation_import,
    _read_bounded_zip_member,
    _resolve_epub_href,
    get_declared_manifest_paths,
    get_epub_manifest,
    get_epub_package,
    get_normalized_media_type,
    get_package_without_nav,
    get_epub_toc_entries,
    get_spine_index_by_key,
    get_spine_itemrefs,
    is_html_document,
    is_linear_spine_item,
    is_navigation_document,
    is_ncx_document,
    preflight_retained_members,
    validate_retained_member_name,
)
from epub_extraction_report import EpubExtractionReport


logger = logging.getLogger("AlexandriaUI")
MAX_SCRIPT_UPLOAD_BYTES = 512 * 1024**2


# Normalize fixed spaces for text matching. alexandria_alignment.get_epub_word_text
# removes zero-width characters for all three EPUB readers.
# Keep standalone numeric lines because they can be chapter numbers.
_INVISIBLE = str.maketrans({
    "\u00a0": " ", "\u202f": " ", "\u2009": " ",              # fixed spaces
})


def normalize_extracted_text(text):
    """-> text with invisible characters removed and blank runs collapsed."""
    text = get_epub_word_text(text).translate(_INVISIBLE)
    # Three or more newlines carry no more meaning than two, and uneven runs
    # make paragraph counts depend on the publisher's spacer markup.
    return re.sub(r"\n{3,}", "\n\n", text)


def _get_anchor_id(tag, attrs):
    """Return the anchor id an XHTML element contributes to navigation lookup.

    MUST match the inline lookup in ``_HTMLTextExtractor.on_start``
    exactly (``id``, then ``xml:id``, then ``name`` on ``<a>``), because the
    extraction report compares this helper's XML-path results with that
    extractor's ``anchor_counts``/``anchor_positions`` for
    ``target_in_hidden_subtree``. Expat reports attribute names as written,
    while HTMLParser lowercases them, so the attribute names are lowercased
    here (``<p ID="x">`` contributes the same anchor as ``id="x"``).
    """
    attributes = {
        str(name).lower(): value
        for name, value in (attrs.items() if isinstance(attrs, dict) else attrs)
    }
    return (attributes.get('id') or attributes.get('xml:id')
            or (attributes.get('name') if tag == 'a' else None))


def _has_jpeg_end_marker(data, offset):
    """Look for EOI between scan data and marker segments."""
    while (marker_start := data.find(b'\xff', offset)) >= 0:
        offset = marker_start + 1
        while offset < len(data) and data[offset] == 0xff:
            offset += 1
        if offset == len(data):
            return False
        marker = data[offset]
        offset += 1
        if marker == 0xd9:
            return True
        if marker in (0, 1) or 0xd0 <= marker <= 0xd7:
            continue  # Stuffed byte, TEM, or restart marker.
        if marker == 0xd8 or offset + 2 > len(data):
            return False
        length = int.from_bytes(data[offset:offset + 2], 'big')
        if length < 2 or offset + length > len(data):
            return False
        offset += length
    return False


def _is_wide_image(archive, member):
    """Read only small raster files. Never decode pixels or follow external links."""
    try:
        data = _read_bounded_zip_member(archive, member, 256 * 1024)
    except ValueError:
        return False
    from PIL import Image
    source = io.BytesIO(data)
    try:
        with Image.open(source, formats=('PNG', 'JPEG', 'GIF')) as picture:
            width, height = picture.size
            # JPEG verification accepts a header even when the scan was cut off.
            if picture.format == 'JPEG' and not _has_jpeg_end_marker(data, source.tell()):
                return False
            picture.verify()
            # Include 19-by-4 rules (4.8 to one decimal place).
            return width > 0 and height > 0 and width >= 4.75 * height
    except (OSError, ValueError, SyntaxError, EOFError, LookupError, OverflowError,
            struct.error, zlib.error, Image.DecompressionBombError):
        # Pillow's format readers raise different exceptions for damaged data.
        # Leave the letters alone and include this picture in the upload warning.
        return False


class _InlineImages:
    """Cache one size decision per ZIP member for this import only."""

    def __init__(self, archive, resolver):
        self.archive = archive
        self.resolver = resolver
        self.wide = {}

    def read_text(self, chapter, attrs):
        alt = ' '.join((attrs.get('alt') or '').split())
        if (alt and not re.fullmatch(r'(?:img|image|picture|illustration)(?:[ _-]*\d+)?', alt, re.I)
                and not re.search(r'\.(?:jpe?g|png|gif|webp|svg|bmp|tiff?|avif)$', alt, re.I)
                and not get_unsafe_text_controls(alt)):
            return alt
        path, _ = _resolve_epub_href(chapter, attrs.get('src') or '', epub3_navigation=True)
        if not path or not is_safe_epub_member_name(path):
            return ''
        try:
            member, _ = self.resolver.resolve(path, allow_declared=True)
        except EpubAmbiguousResourceError:
            return ''
        if member is None:
            return ''
        if member not in self.wide:
            self.wide[member] = _is_wide_image(self.archive, member)
        return '—' if self.wide[member] else ''


@dataclass(slots=True)
class _InlineGap:
    # A block or line break before more text leaves this placeholder silent.
    image: dict | None = None
    style: str = ''
    confirmed: bool = False


class _HTMLTextExtractor(HtmlFlowParser):
    """Strip HTML tags from EPUB content, preserving block-level structure.

    A real ``<hr/>`` scene break is written as ``speech_policy.SCENE_BREAK_MARKER``
    in its own paragraph, which the speech pipeline turns into a pause and never
    narrates. Decorative rules (leading, trailing, repeated, under a heading,
    above or inside footnotes, or beside a printed scene-break ornament) stay as
    the plain paragraph break main produced (#2328).
    """
    BLOCK_TAGS = HTML_BLOCKS | HTML_CONTAINERS | {'br', 'hr'}
    SKIP_TAGS = HTML_SKIPPED_TAGS
    HEADING_TAGS = HTML_HEADINGS
    # EPUB footnote sections, matched on the semantics a publisher can state
    # rather than on surrounding prose (see _is_footnote_container).
    FOOTNOTE_EPUB_TYPES = frozenset({
        'footnote', 'footnotes', 'endnote', 'endnotes',
        'rearnote', 'rearnotes',
    })
    FOOTNOTE_ROLES = frozenset({
        'doc-footnote', 'doc-footnotes', 'doc-endnote', 'doc-endnotes',
    })
    FOOTNOTE_CLASS_TOKENS = frozenset({
        'footnote', 'footnotes', 'endnote', 'endnotes',
        'rearnote', 'rearnotes',
    })
    # In text/html these are RCDATA: their content is literal text, so markup
    # that looks like a skipped element inside them is not an element at all.
    RCDATA_TAGS = HTML_RCDATA_TAGS

    # A paragraph ends with a BLANK LINE, not a single newline. `br` is a line
    # break inside one paragraph and stays single.
    #
    # WHY IT MATTERS: everything downstream that reasons about structure keys
    # on "\n\n" - the dialogue span map refuses to let a quote cross a
    # paragraph break, and chunking splits on them. With one newline per block
    # this extractor produced 162 paragraph breaks for a book where ebooklib
    # found 3,830, and 25 against 1,445 for another. The words were all there;
    # the shape was gone, and it depended on the publisher: books that leave an
    # empty <p> between paragraphs looked fine, books that do not looked like
    # one enormous paragraph.
    PARAGRAPH_TAGS = BLOCK_TAGS - {'br', 'td', 'th'}

    def __init__(self, anchor_ids=None, *, html_rcdata=False, joined_tags=frozenset(), older_ruby=False,
                 image_text=None):
        super().__init__(html_rcdata=html_rcdata)
        # Only fresh imports supply a reader. Keep the older read-along
        # projection for previously saved text and its title decisions.
        self._image_text: Any = image_text
        self._pending_gaps = []
        self._line_has_text = self._paragraph_start = False
        self._initial_tag = None
        self.initials = []
        self.unread_images = 0
        self.changed_images = False
        # Read-along also reads a chapter by the ruby rule from before #4019.
        self._older_ruby = older_ruby
        # Read-along names the tags whose words an older version joined (#3702),
        # to read a chapter as that version did.
        self._joined_tags = joined_tags
        if joined_tags:
            self.BLOCK_TAGS = self.BLOCK_TAGS - joined_tags
            self.PARAGRAPH_TAGS = self.PARAGRAPH_TAGS - joined_tags
            # That version did let these three end a paragraph, and closed
            # hidden paragraphs at the other five HTML5 block tags.
            self._P_END = self._P_END - (joined_tags - {'details', 'summary', 'form'})
            self._ENDS_HIDDEN = {
                **self._ENDS_HIDDEN,
                **{tag: 'p' for tag in joined_tags & {'center', 'dir', 'listing', 'menu', 'search'}},
            }
        self._pending_newline = 0
        self._pending_option_space = False
        self._after_block = None
        self._after_option = False
        self._at_divider = False
        self._page_stack = []
        # Skipped-element names are kept on a stack only so the EOF
        # diagnostic can name the pending element. End tags pop count-wise
        # (the original tolerant balancing): on the qualified raw/RCDATA
        # parsers a skipped close is only delivered for the open skipped
        # element, and XHTML structure is owned by the XML parser before
        # this extractor runs, so no name-mismatch policy is needed here.
        self._skip_stack = []
        self._anchor_ids = frozenset(anchor_ids or ())
        self.anchor_counts = {}
        self.hidden_anchors = set()
        # Ruby is narrated by ruby_text's rule (a kana reading replaces its
        # base), the same rule the read-aloud mapper applies.
        self._ruby = None
        # A rule is a candidate scene break until the block that follows it
        # ends. The block's own words decide whether the rule is a scene break
        # or decoration: a chapter heading's underline and a footnote
        # separator carry no words, and a printed ornament that is already a
        # scene-break rendering (a row of asterisks, bullets or box glyphs)
        # carries the pause itself.
        self._saw_text = False
        self._heading_depth = 0
        self._last_text_was_heading = False
        self._footnote_stack = []
        self._pending_scene_break = None
        self._scene_break_text_seen = False
        self._scene_break_word_seen = False
        self._scene_break_following_text = ''
        # Text in the current paragraph, so a rule can tell that the book
        # printed its own ornament immediately before it.
        self._paragraph_tail = ''
        # Whether a kept marker already separates the text we have read: a run
        # of silent ornament glyphs between two rules is one break, and giving
        # it a pause on both sides would be the "second pause" of #2328.
        self._post_marker_valid = False
        self._post_marker_text = False
        self._post_marker_word = False

    def feed_lexbor_xhtml(self, content):
        """Read Lexbor's escaped XML after the shared visibility pass.

        Lexbor has already balanced the HTML and written explicit end tags.
        Buffer text across character references, as HTMLParser does. Leave
        raw text, declarations and XML newline normalization to that parser.
        """
        if ('<!' in content or '<?' in content or '\r' in content
                or re.search(r'<[^<>]*[\n\t]', content) or HTML_SKIP_OPEN_RE.search(content)):
            self.feed(content)
            return
        parser = expat.ParserCreate(encoding='utf-8')
        data = content.encode('utf-8')
        parser.buffer_size = len(data) + 1
        parser.buffer_text = True
        parser.StartElementHandler = lambda tag, attrs: self.on_start(tag, attrs.items())
        parser.EndElementHandler = self.on_end
        parser.CharacterDataHandler = self.on_text
        parser.Parse(data, True)

    def on_start(self, tag, attrs):
        tag = tag.lower()
        if tag in self.SKIP_TAGS and not (tag == 'template' and self._may_lack_end(tag)):
            self._skip_stack.append(tag)
            return
        if self._skip_stack:
            return
        if self._xhtml and tag == 'body':
            self._pending_newline = 2
        if self._ruby is not None:
            self._ruby.start_tag(tag)
        elif tag == RUBY_TAG and not self._skip_stack:
            self._ruby = RubyCollector(older_rule=self._older_ruby)
        if tag in self.HEADING_TAGS:
            self._heading_depth += 1
        page = self._is_page_marker(attrs)
        if self._image_text is not None:
            if tag in self.BLOCK_TAGS or tag == 'body':
                self._reset_inline()
                self._paragraph_start = tag in ('p', 'div')
            elif self._paragraph_start and tag in ('span', 'big', 'font', 'strong', 'b', 'em', 'i', 'small', 'a'):
                self._initial_tag = (tag, dict(attrs).get('class') or '')
            else:
                self._initial_tag = None
                self._paragraph_start = False
            if (tag == 'img' and self._line_has_text and self._ruby is None
                    and not (page or self._page_stack or self._is_explicit_divider(attrs))):
                image = dict(attrs)
                if not re.search(r'(?:^|;)\s*display\s*:\s*(?:block|none)\b', image.get('style') or '', re.I):
                    self._add_gap(_InlineGap(image=image))
        if tag not in HTML_VOID_TAGS and (page or self._page_stack):
            self._page_stack.append(tag)
        if self._is_explicit_divider(attrs):
            self._at_divider = True
            if not self._scene_break_text_seen:
                self._drop_pending_scene_break()
        if (tag in self.BLOCK_TAGS and tag not in ('hr', 'br')
                and self._is_footnote_container(tag, attrs)):
            self._footnote_stack.append(tag)
            # A rule immediately above a footnote section separates notes from
            # story; it is not a scene break, and narrating a pause there
            # would also put silence between the text and its own notes.
            if self._pending_scene_break is not None and not self._scene_break_text_seen:
                self._drop_pending_scene_break()
        if tag in self.BLOCK_TAGS:
            self._after_block = None
            self._pending_newline = max(
                self._pending_newline, 2 if tag in self.PARAGRAPH_TAGS else 1)
            if tag == 'hr' and not (page or self._page_stack or self._at_divider):
                self._start_scene_break()
            elif tag != 'br' and self._scene_break_text_seen:
                # Soft line breaks keep the following paragraph open.
                self._resolve_pending_scene_break()
        elif tag == 'option':
            if self._after_option:
                self._pending_newline = max(1, self._pending_newline)
            elif (tag not in self._joined_tags and not self._pending_newline and self._paragraph_tail
                  and not self._paragraph_tail[-1].isspace()):
                self._pending_option_space = True
        if tag in self.BLOCK_TAGS or tag == 'option':
            self._after_option = False
        if not self._skip_stack and self._anchor_ids:
            attributes = dict(attrs)
            anchor_id = (attributes.get('id') or attributes.get('xml:id')
                         or (attributes.get('name') if tag == 'a' else None))
            if anchor_id in self._anchor_ids:
                self.anchor_counts[anchor_id] = self.anchor_counts.get(anchor_id, 0) + 1
                self.parts.append(('anchor', anchor_id))

    def _add_gap(self, gap):
        self._pending_gaps.append(gap)
        self.parts.append(('gap', gap))

    def _reset_inline(self):
        self._pending_gaps.clear()
        self._line_has_text = self._paragraph_start = False
        self._initial_tag = None

    def on_end(self, tag):
        tag = tag.lower()
        if self._skip_stack:
            if tag in self.SKIP_TAGS:
                self._skip_stack.pop()
            return
        if self._image_text is not None:
            if tag in self.BLOCK_TAGS or tag == 'body':
                self._reset_inline()
            elif self._initial_tag and tag == self._initial_tag[0]:
                if self._line_has_text:
                    self._add_gap(_InlineGap(style=self._initial_tag[1]))
                self._initial_tag = None
        # Malformed XHTML can close a marker's container before the marker.
        # A self-closing void tag has no corresponding entry to unwind.
        if tag not in HTML_VOID_TAGS:
            while self._page_stack:
                if self._page_stack.pop() == tag:
                    break
        if tag == 'option':
            self._after_option = True
        if self._xhtml and tag == 'body':
            self._pending_newline = 2
        if tag in self.HEADING_TAGS and self._heading_depth:
            self._heading_depth -= 1
        if self._footnote_stack:
            if tag == self._footnote_stack[-1]:
                self._footnote_stack.pop()
            elif tag in self._footnote_stack:
                # Tolerant balancing for a mismatched close, matching the
                # extractor's existing no-name-mismatch policy.
                self._footnote_stack.remove(tag)
        if tag in self.BLOCK_TAGS and tag not in ('br', 'hr'):
            self._after_block = tag
            if self._scene_break_text_seen:
                # The block that followed the rule has ended.
                self._resolve_pending_scene_break()
        if self._ruby is not None and self._ruby.end_tag(tag):
            self._flush_ruby()

    def on_hidden_start(self, tag, attrs):
        anchor_id = _get_anchor_id(tag, attrs) if self._anchor_ids else None
        if anchor_id in self._anchor_ids:
            self.hidden_anchors.add(anchor_id)

    @staticmethod
    def _is_explicit_divider(attrs):
        # Like _is_footnote_container, both checks recognize only literal
        # epub:type. HTMLParser cannot resolve another prefix for the OPS namespace.
        return any(name == 'epub:type' and {'section-divider', 'backmatter', 'part',
                                             'chapter', 'section'}.intersection((value or '').split())
                   for name, value in attrs)

    @staticmethod
    def _is_page_marker(attrs):
        # A page marker applies to its own rule or descendants, never a sibling.
        return any((name == 'role' and 'doc-pagebreak' in (value or '').split())
                   or (name == 'epub:type' and 'pagebreak' in (value or '').split())
                   for name, value in attrs)

    @classmethod
    def _is_footnote_container(cls, tag, attrs):
        """Whether this element opens a footnote/endnote section.

        Judged on the semantics the markup states (``epub:type``, ``role``,
        class tokens), not on the text, so real prose is never guessed at.
        """
        if not attrs:
            return False
        attributes = {str(name).lower(): value or '' for name, value in attrs}
        for name, allowed in (('epub:type', cls.FOOTNOTE_EPUB_TYPES),
                              ('role', cls.FOOTNOTE_ROLES)):
            if set(attributes.get(name, '').split()) & allowed:
                return True
        return bool(set(attributes.get('class', '').split())
                    & cls.FOOTNOTE_CLASS_TOKENS)

    _is_scene_break_ornament = staticmethod(is_scene_break_ornament)

    @classmethod
    def _has_trailing_scene_break_ornament(cls, text):
        """Whether a paragraph ends with a printed ornament next to a rule.

        A soft break can put prose and an ornament in one paragraph:

            <p>Prose.<br/>* * *</p>

        ``_is_scene_break_ornament`` sees the prose and says no, so a rule
        beside that paragraph keeps its marker and the ornament adds a second
        pause (#2521). The ornament line itself is still the printed divider;
        the rule is redundant only when it follows that ornament without
        intervening prose.
        """
        lines = [line for line in (text or '').splitlines() if line.strip()]
        for line in reversed(lines):
            if not is_nonverbal_text(line):
                break
            if cls._is_scene_break_ornament(line):
                return True
        return False

    def _start_scene_break(self):
        """Register an eligible <hr/> as a pending scene-break placeholder.

        Decided when the rule itself is read (leading, heading, ornament and
        already-separated text), and finished when the block after it ends
        (printed scene-break ornament, trailing and repeated rules). The
        placeholder is a tuple part so a later decision can remove it; anchors
        already use that shape.
        """
        # A rule inside a footnote section or inside skipped markup never
        # separates story scenes.
        self._resolve_pending_scene_break()
        if self._footnote_stack or self._skip_stack:
            return
        # A rule with nothing before it has no audio anchor to pause at.
        if not self._saw_text or self._last_text_was_heading:
            return
        # The book printed its own scene-break rendering at the paragraph edge
        # immediately above.
        if self._has_trailing_scene_break_ornament(self._paragraph_tail):
            return
        # A kept marker already pauses before the silent ornament glyphs
        # between it and this rule; a second pause there would read as a long
        # stall around a divider the narrator never speaks.
        if (self._post_marker_valid and self._post_marker_text
                and not self._post_marker_word):
            return
        if (self.parts and isinstance(self.parts[-1], tuple)
                and self.parts[-1][0] == 'scene-break'):
            # Consecutive rules are one break.
            return
        self._pending_scene_break = len(self.parts)
        self._scene_break_text_seen = False
        self._scene_break_word_seen = False
        self._scene_break_following_text = ''
        self.parts.append(('scene-break',))

    def _drop_pending_scene_break(self):
        if self._pending_scene_break is None:
            return
        del self.parts[self._pending_scene_break]
        self._pending_scene_break = None

    def _keep_pending_scene_break(self):
        self._pending_scene_break = None
        # The text that has been read since the marker is the block that
        # followed it; it decides whether a second rule right after silent
        # glyphs would stack a second pause on the same divider.
        self._post_marker_valid = True
        self._post_marker_text = self._scene_break_text_seen
        self._post_marker_word = self._scene_break_word_seen

    def _resolve_pending_scene_break(self):
        """Decide the pending marker from the block that followed the rule."""
        if self._pending_scene_break is None:
            return
        if self._scene_break_word_seen:
            # Keep the marker before prose, even when a leading ornament is
            # folded into the following script entry. Speech preparation
            # coalesces adjacent breaks at the previous speakable part.
            self._keep_pending_scene_break()
            return
        if self._is_scene_break_ornament(self._scene_break_following_text):
            # The following block is entirely a printed ornament.
            self._drop_pending_scene_break()
            return
        if self._scene_break_text_seen:
            # Glyphs such as "❦" and "—" need the rule's marker to pause
            # when the surrounding paragraphs share one entry.
            self._keep_pending_scene_break()
            return
        # Nothing followed the rule: a trailing rule is decoration.
        self._drop_pending_scene_break()

    def _flush_ruby(self):
        """Emit the open ruby collector's text, if any."""
        if self._ruby is None:
            return
        spoken, self._ruby = self._ruby.finish(), None
        if spoken:
            self._append_text(spoken)

    def flush_unclosed_ruby(self):
        """Emit an unterminated <ruby> collector's text at end of document.

        HTMLParser never synthesizes the closing tag at EOF, so a <ruby> left
        open dropped its base text even though a browser shows it (#2383).
        Flush any trailing cut-entity text first so text held inside an open
        ruby reaches the collector before it closes (#3759).
        This is deliberately not HTMLParser.close(): extraction keeps
        feed-only semantics for every other incomplete EOF element.
        """
        self._finalize_pending_rcdata()
        self._flush_ruby()

    def on_text(self, data):
        if self._skip_stack:
            return
        if self.cdata_elem == 'textarea' and not getattr(self, '_escapable', False):
            # RCDATA decodes character references; HTMLParser suppresses its
            # own unescape in raw-text mode (script/style stay raw), so apply
            # it here for the one RCDATA element whose text is narration.
            # On Python 3.10.18+/3.14, XHTML textarea enters escapable RCDATA
            # where HTMLParser.goahead already decoded references once; skip
            # the second pass and bound oversized numeric references (#4564).
            # Decode before any consuming collector (ruby below) sees it.
            data = unescape_html_bounded(data)
        if self._ruby is not None:
            self._ruby.add(data)
            return
        self._append_text(data)

    def _append_text(self, data):
        if self._after_block and data.strip():
            data = data.lstrip(" ")
            self._pending_newline = 2
        if self._pending_newline and self.parts:
            newlines = '\n' * self._pending_newline
            self.parts.append(newlines)
            if self._pending_newline >= 2:
                # A blank line is the paragraph boundary trailing text is
                # measured against.
                self._paragraph_tail = ''
            else:
                # A soft break is a line boundary, not a paragraph boundary.
                # Keep it in the structural text so an ornament on its own
                # line is still recognised beside a rule (#2521).
                self._paragraph_tail = (self._paragraph_tail + newlines)[-400:]
                if self._pending_scene_break is not None:
                    self._scene_break_following_text = (
                        self._scene_break_following_text + newlines)[-400:]
        if self._pending_option_space:
            self._pending_option_space = False
            if not self._pending_newline and data and not data[0].isspace():
                self.parts.append(' ')
        if (self._after_option and 'option' not in self._joined_tags
                and not self._pending_newline and data and data[0].isalnum()):
            last_text = next((part for part in reversed(self.parts) if isinstance(part, str)), '')
            if last_text and not last_text[-1].isspace():
                self.parts.append(' ')
        self._pending_newline = 0
        self.parts.append(data)
        if data.strip():
            if self._image_text is not None:
                for gap in self._pending_gaps:
                    gap.confirmed = True
                self._pending_gaps.clear()
                if self._initial_tag:
                    letter = data.lstrip().rstrip(_INITIAL_SPACES)
                    if letter[:1] in ('“', '‘', '"', "'"):
                        letter = letter[1:]
                    if self._line_has_text or not _is_uppercase_initial(letter):
                        self._initial_tag = None
                self._line_has_text = True
                self._paragraph_start = False
            self._after_option = False
            self._at_divider = False
            self._after_block = None
            self._saw_text = True
            self._last_text_was_heading = self._heading_depth > 0
            self._paragraph_tail = (self._paragraph_tail + data)[-400:]
            word_seen = any(char.isalnum() for char in data)
            if self._post_marker_valid:
                self._post_marker_text = True
                if word_seen:
                    self._post_marker_word = True
            if self._pending_scene_break is not None:
                self._scene_break_text_seen = True
                self._scene_break_following_text = (
                    self._scene_break_following_text + data)[-400:]
                if word_seen:
                    self._scene_break_word_seen = True

    def _consume_pending_rawdata(self):
        pending = self.rawdata
        self.rawdata = ''
        # Python 3.14 buffers short trailing feeds in _pending instead of rawdata.
        # A chunked feed can leave the trailing suffix there, so include it too;
        # on older versions there is no _pending and rawdata already has it all.
        buffered = getattr(self, '_pending', None)
        if buffered:
            pending += ''.join(buffered)
            self._pending = []
            # close() also clears the buffered-length counter; leave the parser
            # consistent if a caller feeds again after a text accessor.
            if hasattr(self, '_pending_len'):
                self._pending_len = 0
        return pending

    def _finalize_pending_rcdata(self):
        # html.parser buffers RCDATA that is still open at EOF and its close()
        # intentionally will not flush it while cdata_elem is set. Finalise
        # ONLY that buffer, through handle_data so entities are decoded once
        # and the same dispatch applies. Without this, a readable <textarea>
        # left open at EOF silently loses its whole suffix. Unrelated
        # incomplete EOF tags (no cdata_elem) and genuinely unclosed skipped
        # elements (title/script/style) keep their feed-only contracts.
        if self.cdata_elem in ('textarea', 'xmp') and not self._xhtml:
            pending = self._consume_pending_rawdata()
            if pending:
                self.handle_data(pending)
            self.cdata_elem = None
            return
        # #3759: HTMLParser.goahead(0) holds plain text back at EOF when it
        # ends in a cut entity reference (e.g. "tail &am" or "tail &"). Flush
        # only pure text (no '<' markup opener), decoding references once just
        # as HTMLParser.goahead(1) does.
        if self.cdata_elem is None:
            buffered = getattr(self, '_pending', None)
            if self.rawdata or buffered:
                peek = self.rawdata + (''.join(buffered) if buffered else '')
                if '&' in peek and '<' not in peek:
                    pending = self._consume_pending_rawdata()
                    if self.convert_charrefs and getattr(self, '_escapable', True):
                        pending = unescape_html_bounded(pending)
                    self.handle_data(pending)

    def _ensure_skipped_elements_closed(self):
        # Balance is validated here, in the text accessors, rather than by
        # flushing the parser with close(): feed() alone leaves any skipped
        # element still open at the end of the fed document on the stack,
        # while close() would decode/flush buffered trailing data first -
        # including the skipped payload itself - changing extraction
        # semantics for incomplete EOF markup unrelated to skipped elements.
        if self._skip_stack:
            raise ValueError(
                f'unclosed <{self._skip_stack[-1]}> element: '
                'skipped content would hide the rest of the resource')

    def _render_parts(self):
        """Return [(text, anchor_id_or_None)] for the parts stream.

        Scene-break placeholders render as the canonical marker in their own
        paragraph. A placeholder that was still undecided at end of document
        is resolved first, so a trailing rule contributes nothing.
        """
        self._resolve_pending_scene_break()
        rendered = []
        last = ''
        after_word = False
        for part in self.parts:
            if isinstance(part, str):
                if after_word and part[:1].isalnum():
                    part = ' ' + part
                after_word = False
                last = part[-1:]
                rendered.append((part, None))
            elif part[0] == 'anchor':
                rendered.append(('', part[1]))
            elif part[0] == 'gap':
                gap = part[1]
                if not gap.confirmed:
                    continue
                if gap.image is None:
                    rendered.append(('', gap))
                else:
                    replacement = self._image_text(gap.image)
                    if not replacement:
                        self.unread_images += 1
                        continue
                    # A letter belongs inside a word. A phrase needs its own
                    # boundaries even when both sides touch the image.
                    word = sum(ch.isalnum() for ch in replacement) > 1
                    if word and last.isalnum() and replacement[0].isalnum():
                        replacement = ' ' + replacement
                    last = replacement[-1]
                    after_word = word and last.isalnum()
                    self.changed_images = True
                    rendered.append((replacement, None))
            else:
                # The paragraph break is part of the marker so a dropped
                # placeholder leaves no stray blank line behind, and a
                # navigation label inserted at the next anchor still lands
                # on its own paragraph.
                prefix = ('' if rendered and rendered[-1][0].endswith('\n\n')
                          else '\n\n')
                rendered.append((prefix + SCENE_BREAK_MARKER + '\n\n', None))
        return rendered

    def get_text(self):
        self._finalize_pending_rcdata()
        self._ensure_skipped_elements_closed()
        return ''.join(text for text, _ in self._render_parts())

    def get_text_with_anchor_positions(self):
        """Return extracted text and character offsets for requested anchors."""
        self._finalize_pending_rcdata()
        self._ensure_skipped_elements_closed()
        text_parts = []
        positions = {}
        length = 0
        for text, anchor_id in self._render_parts():
            if isinstance(anchor_id, _InlineGap):
                self.initials.append((length, anchor_id.style))
            elif anchor_id is not None:
                positions.setdefault(anchor_id, length)
            text_parts.append(text)
            length += len(text)
        return ''.join(text_parts), positions


# Conservative hint for the XML pass below (``HTML_SKIP_OPEN_RE``,
# imported from alexandria_alignment and built from the same SKIP_TAGS set,
# so the #2449 decision shares it): a resource with no possible '<skip-name'
# opening (XML name boundary, case-insensitive) cannot contain a real ignored
# element or a metadata literal that could become a phantom ignored start, so
# it needs neither the UTF-8 copy nor the Expat pass. False positives (e.g.
# a literal opening inside CDATA/PI/DTD text) simply take the XML path.
# Conservative linear hint for possible HTML `hidden` markup. Any occurrence of
# the exact bytes `hidden` engages the strict pass, which then decides with the
# one attribute predicate. This covers a literal `hidden="..."` attribute and a
# DTD internal-subset `<!ATTLIST ... hidden ...>` that defaults it onto every
# element: Expat applies that default exactly as browsers do, so the walker -
# not this hint - must make the hidden decision. False positives (prose,
# `class="hidden"`, `aria-hidden`) simply take the XML path, whose output is
# unchanged when nothing is hidden. A plain substring test is linear and has
# none of the backtracking memory a start-tag regex needs on a huge tag.
_HIDDEN_MARKUP_HINT = 'hidden'
# Conservative linear hint for a possible XHTML ``head`` element (#2561,
# ``XHTML_HEAD_OPEN_RE``, imported from alexandria_alignment): a start
# tag named ``head``, optionally prefixed, never prose that merely contains
# the word. It engages the well-formedness probe and the XML pass, which
# decide by namespace and exact name. The prefix class excludes ``<``, so the
# scans started at different ``<`` never overlap and the search is linear.
# HTML void elements omit no text of their own, so a hidden void element is
# not counted as an omitted element in the extraction report.
_XML_VOID_TAGS = HTML_VOID_TAGS


def _omit_xml_ignored_subtrees(html_content: str, *, anchor_ids: Any = None, stats: Any = None,
                              omit_hidden: bool = True, omit_head: bool = False,
                              keep_subtree_at=None, html_cdata_comments=False) -> str:
    """Omit true XML ignored subtrees, preserving everything outside them.

    :func:`alexandria_alignment.get_xhtml_text_cut` shares the XML walk and
    omission rules with ``load_epub``. Extraction also tracks anchors, reports
    hidden content and names the resource on failure.

    WHY THE WALK MATTERS. Well-formed XHTML can carry literal skipped-element
    markup inside CDATA sections, comments and processing instructions (only
    the CDATA/comment terminator ends those constructs). HTMLParser's raw-text
    scanning would end the skipped element at the literal close and
    reinterpret a literal open as a phantom element, falsely rejecting the
    book or silently swallowing following chapters. Expat (stdlib, no fetch,
    no entity expansion) locates the real ignored elements in a UTF-8 copy of
    the already-decoded resource; the untouched outside slices - CRLF,
    whitespace, anchors and all - are fed to the HTML extractor instead.
    In XHTML body flow, the XML walk protects foreign names from HTML skips.
    ``omit_hidden`` additionally omits subtrees whose attributes
    match :func:`alexandria_alignment.is_html_hidden_attrs`; the shared
    predicate :func:`html_hidden_handling_applies` answers it for the caller,
    and it is True only for well-formed ``application/xhtml+xml`` resources.
    ``omit_head`` omits every XHTML ``head`` the same way (#2561) and records
    ``stats['head_body_start']`` and ``stats['head_text_line']``;
    ``keep_subtree_at`` returns only the subtree starting at that offset (see
    :func:`alexandria_alignment.cut_xml_subtrees`). A requested anchor that
    either drops is kept as an empty ``<a>`` where the dropped region was, so
    a TOC target there resolves at the cut point, as it did before #2561.
    Nonspoken PIs outside ignored elements are omitted likewise,
    and a DOCTYPE whose internal subset or identifiers could carry literal
    skip markup makes the whole nonspoken prolog be omitted at the root
    element (its lexical start is not directly reported by Expat).
    A chapter without a title takes the XML pass only if its named references
    can be recovered. Otherwise it keeps the tolerant path, loose markup included.
    This helper is invoked only for application/xhtml+xml resources (see
    extract_epub_text): if the resource is not XML well-formed, a genuine
    ExpatError rejects actionably with the pending ignored element named
    when one is open. No partial transformed output is ever fed on XML
    failure.
    """
    has_hidden_attr = omit_hidden and _HIDDEN_MARKUP_HINT in html_content
    # A malformed chapter with only a template stays readable. The extractor
    # skips the template itself (#3764).
    skip_names = {name.lower() for name in HTML_SKIP_OPEN_RE.findall(html_content)}
    has_skip = bool(skip_names - {'<template'}) or bool(skip_names) and is_well_formed_xml(html_content)
    if (not has_skip and not has_hidden_attr
            and not omit_head and not (needs_xhtml_projection(html_content)
                                       and is_well_formed_xml(html_content))
            and not html_cdata_comments and _get_xhtml_with_html_references(html_content) is None):
        return get_tolerant_xhtml_markup(html_content)

    def track_hidden(name, attrs, line, inside_ignored, in_hidden, hidden_start):
        # Extraction's own extra work: anchors inside a hidden subtree and the
        # hidden_content report. The shared walker owns the cut and the state.
        if not in_hidden:
            return
        lower_name = name.lower()
        if inside_ignored:
            if anchor_ids:
                anchor_id = _get_anchor_id(lower_name, attrs)
                if anchor_id in anchor_ids:
                    stats['hidden_anchors'].add(anchor_id)
            return
        # hidden_start: the outermost hidden element, the one that can omit
        # text and is counted in the report.
        if lower_name not in _XML_VOID_TAGS:
            # A hidden void element (br/img/...) omits no text, so it is not
            # an omitted element in the report.
            stats['hidden_elements'] += 1
            if stats['first_hidden_location'] is None:
                stats['first_hidden_location'] = f'line {line}, <{lower_name}>'
        anchor_id = _get_anchor_id(lower_name, attrs)
        if anchor_ids and anchor_id in anchor_ids:
            stats['hidden_anchors'].add(anchor_id)

    def keep_anchor(name, attrs):
        # The anchor the extractor would have recorded for this element.
        anchor_id = _get_anchor_id(name.lower(), attrs)
        if anchor_id in anchor_ids:
            return f'<a id={quoteattr(anchor_id)}></a>'
        return None

    try:
        cut = get_xhtml_text_cut(
            html_content, omit_hidden=omit_hidden, omit_head=omit_head,
            on_element=track_hidden if stats is not None else None,
            keep_subtree_at=keep_subtree_at,
            relocate_element=keep_anchor if anchor_ids else None,
            html_cdata_comments=html_cdata_comments,
        )
    except UnicodeEncodeError as error:
        # A declared nonstandard codec can decode to lone surrogates
        # (e.g. unicode_escape with a literal \ud800), which cannot be
        # represented in UTF-8 for the XML pass. Fail closed with an
        # actionable error (the caller adds spine index/resource) instead
        # of silently falling back to the raw-HTML path, which can drop
        # chapters. Ordinary ExpatError tolerant fallback is unaffected.
        raise ValueError(
            'invalid Unicode: decoded resource cannot be encoded as UTF-8'
        ) from error
    except UnicodeDecodeError as error:
        raise ValueError(
            'invalid Unicode: transformed resource cannot be decoded '
            'as UTF-8') from error
    if stats is not None:
        stats['head_body_start'] = cut.head_body_start
        stats['head_text_line'] = cut.dropped_text_line
    if not cut.omitted:
        return html_content
    return cut.visible


def _toc_title_already_present(label, window):
    """Whether `label` is effectively already written in `window`.

    Exact containment first, because it is cheap and covers the common case.
    Then line by line: a heading occupies its own line, so comparing against
    whole lines keeps the ratio meaningful instead of diluting it across 500
    characters of surrounding prose.
    """
    normalized_label = _normalize_toc_label(label)
    if not normalized_label:
        return True
    if normalized_label in _normalize_toc_label(window):
        return True
    for line in window.splitlines():
        normalized_line = _normalize_toc_label(line)
        if not normalized_line:
            continue
        ratio = difflib.SequenceMatcher(
            None, normalized_label, normalized_line).ratio()
        if ratio >= _TITLE_PRESENT_RATIO:
            return True
    return False


def _block_starts_with_toc_label(block, label):
    """Whether `block` opens with the whole `label`, as a heading or a heading
    with a subtitle does. Prose that merely mentions the title does not, and
    `Chapter 10` does not open with `Chapter 1`."""
    normalized_block = _normalize_toc_label(block)
    normalized_label = _normalize_toc_label(label)
    if not normalized_label or not normalized_block.startswith(normalized_label):
        return False
    rest = normalized_block[len(normalized_label):]
    return not rest or not rest[0].isalnum()


def _get_epub_toc_title_decisions(text, anchor_positions, toc_targets, *, hidden_anchors=None):
    decisions = []
    seen = set()
    for fragment, label in toc_targets:
        key = (fragment, label.casefold())
        if key in seen:
            decisions.append({'fragment': fragment, 'label': label, 'position': None,
                              'reason': 'duplicate_navigation_entry'})
            continue
        seen.add(key)
        if fragment is None:
            position = 0
        elif fragment in anchor_positions:
            position = anchor_positions[fragment]
        else:
            reason = ('target_in_hidden_subtree'
                      if hidden_anchors and fragment in hidden_anchors
                      else 'unresolved_anchor')
            decisions.append({'fragment': fragment, 'label': label, 'position': None,
                              'reason': reason})
            continue
        present = _toc_title_already_present(label, text[position:position + 500])
        if position and not present:
            boundary = text.rfind('\n\n', 0, position)
            start = boundary + 2 if boundary >= 0 else 0
            if text.startswith('\n\n', position):
                # A trailing heading anchor and the next block's anchor can
                # share this offset. Only suppress a preceding block that
                # opens with the title, such as the heading itself.
                present = _block_starts_with_toc_label(text[start:position], label)
                if not present:
                    position += 2
            else:
                # Inline anchors use their paragraph start. An anchor after
                # the final paragraph places the title before that paragraph.
                position = start
                present = _toc_title_already_present(label, text[position:position + 500])
                if not present and start >= 2:
                    # The heading just before this paragraph may already say it.
                    previous = text.rfind('\n\n', 0, start - 2)
                    present = _block_starts_with_toc_label(
                        text[previous + 2 if previous >= 0 else 0:start - 2], label)
        reason = 'label_already_near_target' if present else 'insert_navigation_label'
        decisions.append({'fragment': fragment, 'label': label, 'position': position, 'reason': reason})
    return decisions


def _insert_epub_toc_titles(text, anchor_positions, toc_targets, *, decisions=None):
    """Insert missing TOC labels at their resolved positions in one document."""
    if decisions is None:
        decisions = _get_epub_toc_title_decisions(text, anchor_positions, toc_targets)
    insertions = [(row['position'], row['label']) for row in decisions
                  if row['reason'] == 'insert_navigation_label']
    # BACK TO FRONT BY POSITION, not by TOC order. Inserting shifts every
    # offset after the insertion point, so each insert must happen at a
    # position no earlier than the ones already applied. `reversed()` alone
    # gives that only when the TOC happens to list anchors in ascending
    # document order - legal EPUBs need not, and a table of contents that
    # names a later anchor first then lands its title short by the length of
    # everything inserted before it, which can be mid-word.
    # Equal-offset labels are prepended in reverse TOC order so their final
    # order matches the TOC, while distinct offsets still run back to front.
    for position, label in sorted(reversed(insertions), key=lambda entry: entry[0],
                                  reverse=True):
        text = text[:position] + label + '\n\n' + text[position:]
    return text


def _get_added_title_lines(body, text, decisions):
    """Return the line numbers of the added titles in the stripped chapter ``text``."""
    lines, position, line = set(), 0, -text.count('\n', 0, len(text) - len(text.lstrip()))
    for row in sorted((row for row in decisions if row['reason'] == 'insert_navigation_label'),
                      key=lambda row: row['position']):
        line += body.count('\n', position, row['position'])
        position = row['position']
        lines.add(line)
        line += 2  # the title and the empty line after it
    return lines


def get_epub_xhtml_text(data: bytes, *, resource=None) -> str:
    """Decode XHTML using its Unicode byte order or XML encoding declaration.

    ``resource`` names the archive member in the refusal raised when the
    declaration is unreadable and the bytes are not valid UTF-8, so the
    diagnostic identifies the one member that must be fixed.
    """
    return decode_epub_markup(data, resource=resource)


def _is_head_body_chapter(content, href, text):
    """Whether only the body inside the XHTML head is the chapter (#2561).

    Read-aloud's own decision (:func:`epub_readaloud.is_head_body_chapter`),
    asked of the same decoded markup, so extraction and read-aloud choose the
    same chapter text (Rule 15). Read-aloud refuses a document it cannot build
    a tree for - an undefined entity such as ``&nbsp;`` under an external DTD,
    which Expat's well-formedness probe accepts - or cannot segment, so there
    is no decision to share. Extraction then keeps narrating the chapter with
    the words test read-aloud applies: the head body is the chapter when the
    rest of the extracted ``text`` says nothing.
    """
    from epub_readaloud import get_head_body_chapter_decision
    return get_head_body_chapter_decision(content, href, get_fallback_text=lambda: text)


def _get_new_xml_stats():
    return {'hidden_elements': 0, 'first_hidden_location': None, 'hidden_anchors': set(),
            'head_body_start': None, 'head_text_line': None, 'head_body_only': False}


_UNDEFINED_ENTITY = expat.errors.codes[expat.errors.XML_ERROR_UNDEFINED_ENTITY]
_XHTML_REFERENCE_METADATA = HTML_SKIPPED_TAGS | {'head', 'base', 'link', 'meta'}
# Match the entire literal region, even at a missing terminator. Expat
# diagnoses malformed markup. A second opener never rescans the same tail.
_XHTML_REFERENCE = re.compile(
    r'<!--.*?(?:-->|\Z)|<!\[CDATA\[.*?(?:\]\]>|\Z)|<\?.*?(?:\?>|\Z)|'
    r'<!DOCTYPE|&(?!(?:amp|lt|gt|apos|quot);)([A-Za-z][A-Za-z0-9]*;)', re.DOTALL)
# HTML can recover a name that XML does not define, but read-along export reads
# every chapter as XML. This only picks the chapters to ask export about (#4624).
_HTML_NAME_HINT = re.compile(r'&(?!(?:amp|lt|gt|apos|quot);)[A-Za-z]')


def _are_xhtml_body_references(data, offsets):
    """Require every replacement to lie in the same direct HTML body."""
    # The caller ruled out DTDs. Bound expanded names before asking Expat
    # for the namespace of the body (#4192).
    EpubNamespaceGuard(encoding='utf-8').feed(data, final=True)
    parser = expat.ParserCreate(encoding='utf-8', namespace_separator=' ')
    pending = iter(offsets)
    offset = next(pending)
    depth = 0
    expected_body = None
    in_body = False
    metadata_depth = 0

    def check_references():
        # A start event points at '<'. Check the preceding run before
        # changing scope so the new element owns its own attributes.
        nonlocal offset
        while offset is not None and offset < parser.CurrentByteIndex:
            if not in_body or metadata_depth:
                raise ValueError
            offset = next(pending, None)

    def start(name, _attrs):
        nonlocal depth, expected_body, in_body, metadata_depth
        check_references()
        local = name.rpartition(' ')[2]
        if depth == 0:
            if name == 'html':
                expected_body = 'body'
            elif name == 'http://www.w3.org/1999/xhtml html':
                expected_body = 'http://www.w3.org/1999/xhtml body'
            else:
                raise ValueError
        elif local == 'body':
            if depth != 1 or name != expected_body:
                raise ValueError
            in_body = True
            expected_body = None  # A second body cannot reopen the scope.
        depth += 1
        if not metadata_depth and local.lower() in _XHTML_REFERENCE_METADATA:
            metadata_depth = depth

    def end(_name):
        nonlocal depth, in_body, metadata_depth
        check_references()
        if depth == 2:
            in_body = False
        if depth == metadata_depth:
            metadata_depth = 0
        depth -= 1

    parser.StartElementHandler = start
    parser.EndElementHandler = end
    parser.DefaultHandler = lambda _data: None
    try:
        parser.Parse(data, True)
    except (ValueError, expat.ExpatError):
        return False
    finally:
        parser.StartElementHandler = parser.EndElementHandler = None
    return offset is None


def _get_xhtml_with_html_references(content):
    """Retry only an undeclared name in an XHTML body without a DTD (#4612)."""
    # Exact names only. Numeric references cannot introduce markup, close
    # an attribute or make a second reference out of an escaped ampersand.
    if '&' not in content or len(content) > MAX_EPUB_XML_MEMBER_BYTES:
        return None
    try:
        if len(content.encode('utf-8')) > MAX_EPUB_XML_MEMBER_BYTES:
            return None
    except UnicodeEncodeError:
        return None
    output = bytearray()
    cursor = 0
    # The shortest name takes four bytes. Packed offsets stay within
    # the member budget even when the chapter consists only of names.
    offsets = array('I')
    for match in _XHTML_REFERENCE.finditer(content):
        name = match[1]
        if not name:
            if match[0] == '<!DOCTYPE':
                return None
            continue
        value = HTML_ENTITIES.get(name)
        if value is None:
            return None
        output.extend(content[cursor:match.start()].encode('utf-8'))
        offsets.append(len(output))
        for char in value:
            output.extend(f'&#{ord(char)};'.encode('ascii'))
        cursor = match.end()
        if len(output) > MAX_EPUB_XML_MEMBER_BYTES:
            return None
    if not offsets:
        return None
    output.extend(content[cursor:].encode('utf-8'))
    if len(output) > MAX_EPUB_XML_MEMBER_BYTES or not _are_xhtml_body_references(output, offsets):
        return None
    return output.decode('utf-8')


def get_epub_resource_text_with_anchors(html_bytes, href, media_type, anchor_ids, *,
                                        joined_tags=frozenset(), older_ruby=False, from_html5=False, image_text=None):
    """Extract a spine resource and retain the positions used for TOC insertions."""
    # text/html RCDATA (<title>, <textarea>) keeps literal markup as
    # text; XHTML stays on the strict XML path with element semantics.
    def extract(content):
        new_extractor = partial(_HTMLTextExtractor,
            anchor_ids,
            html_rcdata=media_type != 'application/xhtml+xml', joined_tags=joined_tags,
            older_ruby=older_ruby, image_text=image_text)
        extractor = new_extractor()
        if from_html5 and xml_semantics:
            try:
                extractor.feed_lexbor_xhtml(content)
            except expat.ExpatError:
                # A cut can leave a fragment. Discard every partial event.
                extractor = new_extractor()
                extractor.feed(content)
        else:
            extractor.feed(content)
        # The text accessor validates skipped-element balance.
        # close() is deliberately not called here: it would flush
        # incomplete EOF markup (and decode buffered skipped
        # content) into extraction, changing feed-only semantics.
        # Ruby is the one collector that must still emit at EOF.
        extractor.flush_unclosed_ruby()
        text, positions = extractor.get_text_with_anchor_positions()
        if image_text is not None:
            xml_stats.update(initials=extractor.initials, unread_images=extractor.unread_images,
                             changed_images=extractor.changed_images)
        if media_type != 'application/xhtml+xml':
            # XHTML counts these in its own XML pass, before the extractor.
            xml_stats.update(hidden_elements=extractor.hidden_elements,
                             first_hidden_location=extractor.first_hidden_location,
                             hidden_anchors=extractor.hidden_anchors)
        return text, positions, extractor.anchor_counts

    xml_stats = _get_new_xml_stats()
    html_content = get_epub_xhtml_text(html_bytes, resource=href)
    # XHTML resources are XML: omit true ignored subtrees via
    # the strict XML path (a malformed XHTML resource with a
    # skip-tag opening rejects actionably, exactly as before this
    # feature). Hidden omission is gated by the one shared
    # predicate (Rule 15): well-formed application/xhtml+xml.
    # The probe below uses the extraction pass's own Expat
    # configuration (DefaultHandler, no entity expansion), so
    # extraction and load_epub agree on "well-formed". Only a
    # document the predicate accepts may let a hidden attribute
    # engage the strict pass; a malformed one keeps origin/main's
    # gate exactly (skip-tag openings only), so its output or
    # refusal is byte-identical to origin/main and a hidden-only
    # document is narrated, never newly refused. The tolerant HTML
    # parser honors aria-hidden independently of the HTML hidden attribute.
    # The XHTML head is omitted under the same predicate (#2561):
    # read-aloud never maps it, because a reading system parses the
    # document as XML and does not render it. text/html keeps
    # narrating stray head flow, which an HTML parser renders.
    # Rebind so the original string is released before the
    # HTML parser accumulates its parts; html_bytes (used for
    # report hashes) is unchanged by this.
    source: Any = None
    omit_hidden = False
    xml_semantics = False
    if media_type == 'application/xhtml+xml':
        has_aria = HtmlFlowParser.needs_aria_projection(html_content)
        has_hidden = _HIDDEN_MARKUP_HINT in html_content
        has_head = bool(XHTML_HEAD_OPEN_RE.search(html_content))
        xml_semantics = (has_hidden or has_head or has_aria) and html_hidden_handling_applies(
            media_type, xml_well_formed=is_well_formed_xml(html_content))
        apply_head = has_head and xml_semantics
        omit_hidden = has_hidden and xml_semantics
        try:
            cut_content = _omit_xml_ignored_subtrees(
                html_content, anchor_ids=anchor_ids, stats=xml_stats,
                omit_hidden=omit_hidden, omit_head=apply_head)
        except ValueError as error:
            cause = error.__cause__
            if not isinstance(cause, expat.ExpatError) or cause.code != _UNDEFINED_ENTITY:
                raise
            # The fallback HTML reader ends a prose CDATA comment at the
            # first '>'. Its aria/graphic projection drops the whole comment.
            html_cdata_comments = ('<![CDATA[' in html_content and not has_aria
                                   and '<svg' not in html_content.lower())
            repaired = _get_xhtml_with_html_references(html_content)
            if repaired is None:
                raise
            if '<![CDATA[' in repaired and not html_cdata_comments:
                repaired = cut_xml_subtrees(repaired, omit_hidden=False, empty_cdata=True).visible
            # Discard partial events. Keep the hidden and head decisions
            # from the original bytes, even on this strict retry.
            xml_stats = _get_new_xml_stats()
            cut_content = _omit_xml_ignored_subtrees(
                repaired, anchor_ids=anchor_ids, stats=xml_stats,
                omit_hidden=omit_hidden, omit_head=apply_head,
                html_cdata_comments=html_cdata_comments)
        if xml_stats['head_body_start'] is not None:
            # Kept only for the rare older-book fallback below.
            source = html_content
        html_content = cut_content
        if not xml_semantics and has_aria:
            html_content = HtmlFlowParser.get_visible_markup(html_content)
    text, positions, anchor_counts = extract(html_content)
    head_body_start = xml_stats.pop('head_body_start')
    if head_body_start is not None and _is_head_body_chapter(source, href, text):
        # Read-aloud's fallback (epub_readaloud.get_xhtml_segments): that body
        # alone is the chapter. The second walk covers the whole document, so
        # its hidden-content and dropped-text report replaces the first.
        xml_stats = _get_new_xml_stats()
        text, positions, anchor_counts = extract(_omit_xml_ignored_subtrees(
            source, anchor_ids=anchor_ids, stats=xml_stats, omit_hidden=omit_hidden,
            omit_head=True, keep_subtree_at=head_body_start))
        del xml_stats['head_body_start']
        xml_stats['head_body_only'] = True
    return text, positions, anchor_counts, xml_stats


def _get_epub_encoding_warnings(data, visible, *, recovered=False):
    """Keep the warning counts for the report without retaining raw chapters."""
    if recovered:
        yield 'recovered_utf8', 1
    for reason, count in (
            ('literal_replacement_character', visible.count('\ufffd')),
            ('ambiguous_mixed_encoding', get_epub_mixed_encoding_count(data, visible))):
        if count:
            yield reason, count


def _format_control_character_snippet(line, found):
    start, end = max(found.start() - 60, 0), found.end() + 60
    words = ''.join(f'[U+{ord(char):04X}]' if get_unsafe_text_controls(char) else char
                    for char in line[start:end])
    return ('…' if start else '') + words + ('…' if end < len(line) else '')


def _build_control_character_warning(count, codes, places, *, source_kind):
    values = {'count': count, 'characters': ', '.join(codes), 'places': '; '.join(places)}
    noun = 'EPUB' if source_kind == 'epub' else 'file'
    template = (
        f'Script generation refuses this book because of 1 invisible control character ({{characters}}). '
        f'It is in {{places}}. Remove it from the {noun}, then upload the book again.' if count == 1 else
        f'Script generation refuses this book because of {{count}} invisible control characters ({{characters}}). '
        f'They are in {{places}}. Remove them from the {noun}, then upload the book again.'
    )
    return {
        'readaloud_warning': template.format(**values),
        'readaloud_warning_key': 'script.upload.control-characters',
        'readaloud_warning_values': values,
        'control_character_warning': {**values, 'source_kind': source_kind},
    }


def get_text_control_character_warning(raw_bytes, filename):
    """Return the notice fields for characters generation refuses in a TXT/MD upload, or None (#4672)."""
    from source_encoding import get_decoded_source_text, get_normalized_source_newlines
    repaired = get_normalized_source_newlines(get_decoded_source_text(raw_bytes)[0])
    codes = get_unsafe_text_controls(set(repaired))
    if not codes:
        return None
    control = re.compile('[' + ''.join(chr(int(code[2:], 16)) for code in codes) + ']')
    places, count, lines = [], 0, 0
    label = (filename or 'file')[:160]
    for number, line in enumerate(repaired.split('\n'), 1):
        found = control.search(line)
        if found is None:
            continue
        lines += 1
        if len(places) < 3:
            words = _format_control_character_snippet(line, found)
            places.append(f'{label}, line {number} ("{words}")')
        count += len(control.findall(line))
    if lines > len(places):
        places.append(f'and {lines - len(places)} more')
    return _build_control_character_warning(count, codes, places, source_kind='text')


def _get_control_character_warning(text, chapters, navigation_file):
    """Return the notice fields for characters generation refuses, or None (#4660).

    ``chapters`` lists ``(file, text, added title lines)`` in the order the
    text was joined. An added title comes from ``navigation_file``.
    """
    # Generation first repairs text that was read in the wrong encoding. The
    # repair keeps each line, and it can remove or expose a character (#4681).
    from source_encoding import get_decoded_source_text
    repaired = get_decoded_source_text(text.encode('utf-8', 'replace'))[0]
    codes = get_unsafe_text_controls(set(repaired))
    if not codes:
        return None
    control = re.compile('[' + ''.join(chr(int(code[2:], 16)) for code in codes) + ']')
    # Joining changes only empty lines, so the others keep their order.
    files = iter([navigation_file if number in titles else file
                  for file, chapter, titles in chapters
                  for number, line in enumerate(chapter.split('\n')) if normalize_extracted_text(line)])
    places, count, lines = [], 0, 0
    for number, (source, line) in enumerate(zip(text.split('\n'), repaired.split('\n'), strict=True), 1):
        file = next(files) if source else ''
        found = control.search(line)
        if found is None:
            continue
        lines += 1
        if len(places) < 3:
            words = _format_control_character_snippet(line, found)
            places.append(f'{file[:160]}, line {number} of the imported text ("{words}")')
        count += len(control.findall(line))
    if lines > len(places):
        places.append(f'and {lines - len(places)} more')
    return _build_control_character_warning(count, codes, places, source_kind='epub')


@dataclass(slots=True)
class _ChapterText:
    resource: str
    recovered: bool
    text: str
    anchors: dict
    counts: dict
    stats: dict
    digest: str | None


_INITIAL_SPACES = ' \t\r\n\u00a0\u202f\u2009'
_LETTER = r"\p{L}\p{M}*+"
_WORD_BODY = rf"{_LETTER}(?:{_LETTER}|['’])*+"


def _is_uppercase_initial(text):
    return (text[:1].isalpha() and text[0].isupper()
            and all(unicodedata.category(mark).startswith('M') for mark in text[1:]))


def _get_spelling(word):
    return unicodedata.normalize('NFC', word.rstrip("'’").lower().replace('’', "'"))


def _get_initial_joins(pages):
    """Count only candidate words in visible prose, before adding TOC labels."""
    if not any(page.stats['initials'] for page in pages.values()):
        return {}

    import regex

    initial_rest = regex.compile(rf"[{re.escape(_INITIAL_SPACES)}]+({_WORD_BODY})(?!\w)")
    candidates = []
    wanted = set()
    for index, page in pages.items():
        for start, style in page.stats['initials']:
            # The gap can start before the initial's closing tag.
            while start > 0 and page.text[start - 1] in _INITIAL_SPACES:
                start -= 1
            if not start:
                continue
            letter_start = start - 1
            while letter_start and unicodedata.category(page.text[letter_start]).startswith('M'):
                letter_start -= 1
            letter = unicodedata.normalize('NFC', page.text[letter_start:start])
            if not _is_uppercase_initial(letter):
                continue
            match = initial_rest.match(page.text, start)
            if not match:
                continue
            rest = match[1].rstrip("'’")
            if rest[0].isupper() and not rest.isupper():
                continue  # an initial followed by a name
            suffix = _get_spelling(rest)
            whole = _get_spelling(letter + rest)
            # The same opening can be valid with or without a space.
            # A mark such as an underline can leave the NFC starter as A, I or O.
            # Preserve that possible one-letter word before a longer suffix.
            if letter[0] in 'AIO' and len(suffix) > 1:
                continue
            candidates.append((index, start, match.start(1), style, letter, whole, suffix))
            wanted.update((whole, suffix))
    if not candidates:
        return {}
    word_pattern = regex.compile(rf"\b{_WORD_BODY}(?!\w)")
    counts = Counter(word for page in pages.values() for match in word_pattern.finditer(page.text)
                     if (word := _get_spelling(match[0])) in wanted)
    # For a possible one-letter word, require the same style on a different
    # initial that the book also spells out as part of a word.
    styles = {style for _, _, _, style, letter, whole, suffix in candidates
              if style and letter.isascii() and letter not in 'AIO' and counts[whole] > counts[suffix]}
    split_counts = Counter(suffix for *_, suffix in candidates)
    joins = {}
    for index, start, end, style, letter, whole, suffix in candidates:
        if letter in 'AIO' or not letter.isascii():
            # Styling applies to standalone initials too. A recurring whole
            # word cannot override an independently attested word ("A way").
            independent = counts[suffix] > split_counts[suffix]
            if style not in styles or (independent and (len(suffix) > 1 or counts[whole] < 4 * counts[suffix])):
                continue
        # Short excerpts may have no other instance of a common opener.
        # A publisher's drop-cap style also resolves a tie such as T + he.
        opener = (counts[suffix] == 1 and (not counts[whole] or 'dropcap' in style.lower())
                  and whole in {'before', 'behind', 'between', 'during', 'the', 'then', 'when', 'while'})
        if counts[whole] > counts[suffix] or opener:
            joins.setdefault(index, []).append((start, end))
    return joins


def _get_joined_paragraphs(text, anchors, gaps):
    """Remove the gaps in one pass and move anchors with their original text."""
    if not gaps:
        return text, anchors
    parts, starts, removed = [], [], [0]
    previous = 0
    for start, end in gaps:
        parts.append(text[previous:start])
        starts.append(start)
        removed.append(removed[-1] + end - start)
        previous = end
    parts.append(text[previous:])
    positions = {}
    for key, offset in anchors.items():
        count = bisect_right(starts, offset)
        if count:
            offset = max(offset, gaps[count - 1][1])
        positions[key] = offset - removed[count]
    return ''.join(parts), positions


def extract_epub_text(epub_path: str, *, archive_bytes: bytes | None = None, include_report=False,
                      include_navigation_only=False):
    """Extract plain text from an EPUB file, ordered by spine (reading order).

    Parses the EPUB ZIP structure directly:
    META-INF/container.xml -> .opf manifest+spine -> XHTML content files.

    ``include_report`` returns ``(text, report)``. ``include_navigation_only``
    returns ``(text, report_or_None, navigation_only)``. A captured upload with
    an export warning includes its report even without opt-in. This lets one caller
    (the upload route) act on the extractor's own spine classification without
    a second pass over the same bytes.
    """
    if include_report and archive_bytes is None:
        with open(epub_path, 'rb') as source:
            archive_bytes = source.read(MAX_SCRIPT_UPLOAD_BYTES + 1)
        if len(archive_bytes) > MAX_SCRIPT_UPLOAD_BYTES:
            raise ValueError('EPUB exceeds source upload limit')
    report = EpubExtractionReport(archive_bytes) if include_report else None
    if archive_bytes is None:
        validate_epub_archive(epub_path, allow_links=True)
    else:
        validate_epub_archive(epub_path, archive_bytes=archive_bytes, allow_links=True)
    source = io.BytesIO(archive_bytes) if archive_bytes is not None else epub_path
    with zipfile.ZipFile(source, 'r') as zf, Html5Reader() as html5_reader:
        # Share the package parser with bounded publication metadata review.
        if report is not None:
            opf_path, opf, package_details = get_epub_package(
                zf, include_details=True, require_safe_names=True)
            report.apply_row('package', resource=opf_path, sha256=hashlib.sha256(zf.read(opf_path)).hexdigest(),
                             digest_scope='original_archive_member_bytes', **package_details)
        else:
            opf_path, opf = get_epub_package(zf, require_safe_names=True)
        # Detect OPF namespace (varies between EPUB 2 and 3)
        opf_ns = opf.tag.split('}')[0] + '}' if '}' in opf.tag else ''

        # Build manifest from the package's direct manifest children. EbookLib
        # reads the same set, so an OPF-namespaced element elsewhere (metadata,
        # for example) cannot supply a spine item or navigation properties.
        manifest_element = opf.find(f'{opf_ns}manifest')
        manifest_items = (manifest_element.findall(f'{opf_ns}item')
                          if manifest_element is not None else ())
        validate_epub_manifest_ids(item.get('id') for item in manifest_items)
        manifest, manifest_item_ids = get_epub_manifest(opf_path, manifest_items)

        # Get spine order. Keep each itemref beside its idref: the ``linear``
        # attribute is read from the same element read-aloud reads.
        spine_items = []
        for itemref in get_spine_itemrefs(opf, opf_ns):
            idref = itemref.get('idref')
            if idref:
                spine_items.append((idref, itemref))
        spine_ids = [item_id for item_id, _itemref in spine_items]

        resolver = EpubResourceResolver(
            zf.namelist(),
            declared_paths=get_declared_manifest_paths(manifest),
            package_path=opf_path)
        if report is not None:
            # Identical duplicate member names are not an ambiguity: zipfile
            # reads the last copy (main's behaviour). Name them once.
            for name, count in resolver.duplicate_members:
                report.apply_row('duplicate_archive_member', member=name,
                                 count=count)
        spine_index_by_key = get_spine_index_by_key(
            manifest[item_id]['path'] if item_id in manifest else None
            for item_id in spine_ids)

        # 3. Read EPUB3 navigation, falling back to EPUB2 NCX.
        from epub_readaloud import (MissingNavTarget, get_readaloud_navigation_points, get_readaloud_toc_status,
                                    get_xhtml_segments, validate_readaloud_link, validate_readaloud_manifest,
                                    validate_readaloud_spine, validate_retained_nav_count)
        omitted = get_epub_navigation_omissions(zf, opf, opf_ns, manifest, resolver)
        toc_manifest = {key: item for key, item in manifest.items() if key not in omitted}
        omitted_names = set(omitted.values())
        archive_paths = set(zf.namelist()) - omitted_names
        # Keep the first publication problem outside the report's row budget.
        blocker = None
        try:
            preflight_retained_members(zf.infolist(), omitted_nav=omitted_names)
            validate_retained_nav_count([item for item in manifest_items
                                         if item.get('id') not in omitted
                                         and is_navigation_document(item.get('properties'))])
            validate_readaloud_spine([key for key in spine_ids if key not in omitted])
            validate_readaloud_manifest(
                opf_path, get_package_without_nav(opf, opf_ns, omitted) if omitted else opf, opf_ns, resolver)
        except ValueError as error:
            blocker = error

        missing_target = None

        def check_link(path, href, *, ncx=False):
            nonlocal blocker, missing_target
            if blocker is None:
                try:
                    validate_readaloud_link(path, href, archive_paths, resolver=resolver, source=True)
                except MissingNavTarget as error:
                    if ncx:
                        blocker = error
                    elif missing_target is None:
                        missing_target = href[:480]
                except ValueError as error:
                    blocker = error

        def _needs_readaloud_chapter_check(data, member, media_type):
            if get_normalized_media_type(media_type) != 'application/xhtml+xml':
                return True
            if (len(data) > MAX_EPUB_XML_MEMBER_BYTES
                    or b'<!ENTITY' in data or b'<!ATTLIST' in data):
                return True
            root_ns = [None]
            parser = None

            def on_root(name, _attrs):
                root_ns[0] = name.partition(' ')[0] if ' ' in name else ''
                if parser is not None:
                    parser.StartElementHandler = None

            try:
                encoding = get_epub_xml_parser_encoding(data)
                parser = (expat.ParserCreate(encoding=encoding, namespace_separator=' ')
                          if encoding else expat.ParserCreate(namespace_separator=' '))
                parser.StartElementHandler = on_root
                parser.Parse(data, True)
            except (expat.ExpatError, LookupError, ValueError):
                return True
            finally:
                if parser is not None:
                    parser.StartElementHandler = None
            if root_ns[0] != 'http://www.w3.org/1999/xhtml':
                return True
            if b'&' in data or b'\x00' in data[:4] or data.startswith((b'+/v8', b'+/v9', b'+/v+', b'+/v/', b'+ADw-')):
                return bool(_HTML_NAME_HINT.search(get_epub_xhtml_text(data, resource=member)))
            return False

        def check_chapter(data, member, media_type):
            # Only export's own reader knows which chapters it refuses.
            nonlocal blocker
            if blocker is not None or not (include_report or include_navigation_only):
                return
            try:
                if _needs_readaloud_chapter_check(data, member, media_type):
                    # The reader opens its archive for each chapter. Give it one
                    # with this chapter only, or a long book takes minutes.
                    archive = io.BytesIO()
                    with zipfile.ZipFile(archive, 'w') as target:
                        target.writestr(member, data)
                    get_xhtml_segments(archive.getvalue(), member, media_type=media_type,
                                       declared_paths=(), package_path=opf_path)
            except ValueError as error:
                blocker = (ValueError(f'{error} ({error.__cause__})')
                           if isinstance(error.__cause__, ParseError) else error)

        def read_evidence_member(name):
            if stat.S_ISLNK(zf.getinfo(name).external_attr >> 16):
                raise ValueError(f"EPUB archive entry is a symbolic link: {name!r}")
            return zf.read(name)

        tocs = []
        encoding_notices = []
        evidence = EpubNavigationEvidence(read_evidence_member, resolver, toc_manifest, opf.find(opf_ns + 'spine'),
                                          on_warning=encoding_notices.append)
        toc_entries, navigation = get_epub_toc_entries(
            zf, opf, opf_ns, toc_manifest, resolver=resolver, report=report, evidence=evidence,
            spine_index_by_key=spine_index_by_key, on_link=check_link, on_toc=tocs.append)
        used_ncx = navigation[-1][1] == 'selected_epub2_navigation'
        replacement = None
        if blocker is None and (report is not None or include_navigation_only):
            try:
                _, replacement = get_readaloud_navigation_points(
                    zf, toc_manifest, opf_path, opf.find(opf_ns + 'spine'),
                    toc_status=get_readaloud_toc_status(tocs, navigation),
                    ncx_selected=used_ncx, omitted=omitted_names, resolver=resolver,
                    prepare_navigation=partial(get_epub_navigation_export_bytes, evidence=evidence))
            except ValueError as error:
                blocker = error
        skipped = []
        for key, member in omitted.items():
            if is_ncx_document(manifest[key]['media_type']):
                reason = 'unusable_ncx_skipped' if is_safe_epub_member_name(member) else 'unsafe_ncx_skipped'
            else:
                reason = 'unsafe_navigation_replaced_by_ncx' if used_ncx else 'unsafe_navigation_skipped'
            skipped.append((member, reason))
        navigation = skipped + navigation
        navigation_head = None
        if report is not None or (include_navigation_only and blocker is None):
            # Export also keeps NCX files that supplied no titles. Check
            # their retained bytes even when the upload omits the report.
            reported = {resource for resource, _ in navigation}
            checked = {resource for resource, reason in navigation if reason == 'selected_epub2_navigation'}
            for item in toc_manifest.values():
                if not is_ncx_document(item['media_type']):
                    continue
                try:
                    member, _ = resolver.resolve(item['path'], context='navigation document')
                except EpubAmbiguousResourceError:
                    continue
                if member and member not in checked and is_safe_epub_member_name(member):
                    checked.add(member)
                    if stat.S_ISLNK(zf.getinfo(member).external_attr >> 16):
                        continue
                    if blocker is not None and member in reported:
                        continue
                    raw = zf.read(member)
                    if report is not None and member not in reported:
                        _prepare_navigation_import(raw, member, report, evidence)
                    if blocker is None:
                        try:
                            get_epub_navigation_export_bytes(raw, member, retained_only=True, evidence=evidence)
                        except EpubMarkupRefusal as error:
                            blocker = error
        if report is not None:
            for resource, reason in navigation:
                report.apply_row('navigation_source', resource=resource, reason=reason)
                if reason in ('selected_epub2_navigation', 'selected_epub3_navigation'):
                    # Inserted titles use the navigation codec, not the chapter's.
                    # Keep only the bounded declaration for the report.
                    with zf.open(resource) as stream:
                        navigation_head = (resource, stream.read(EPUB_XML_DECL_MAX_BYTES + 3))
        toc_by_path = {}
        for path, fragment, label in toc_entries:
            toc_by_path.setdefault(path, []).append((fragment, label))

        # 4. Extract text from each spine item in order.
        chapters = []
        images = _InlineImages(zf, resolver)
        unread_images = 0
        changed_images = False
        pages = {}
        skipped_spine = {}
        chapter_sources = []  # (file, added title lines), to name the file to correct
        has_body_text = False
        reader_warnings = {}  # by chapter
        processed_paths = set()
        skipped_paths = {}
        # Text documents declared in the spine, and how many of those are
        # navigation documents. An empty import whose only text document was
        # the navigation document can say so instead of refusing generically.
        text_documents = 0
        navigation_documents = 0
        for spine_index, (item_id, itemref) in enumerate(spine_items):
            item = manifest.get(item_id)
            if item is None:
                if item_id in manifest_item_ids:
                    # The item exists but its href is external (or absent), so
                    # it has no in-archive resource to read.
                    reason = 'has no in-archive href'
                else:
                    reason = 'not found'
                raise EpubMissingSpineResourceError(
                    f'Missing EPUB spine resource at spine index {spine_index}: '
                    f'manifest item {item_id!r} {reason}',
                    spine_index=spine_index, item_id=item_id, resource=None)
            # One canonical media-type value drives both spine admission
            # and the strict-XML dispatch below (RFC 6838 sec. 4.2: MIME
            # type/subtype is case-insensitive). Parameters are stripped
            # from the value, never searched for HTML classification.
            media_type = item['media_type'].split(';', 1)[0].strip().lower()
            declared_href = item['path']
            # The EPUB 3 navigation document is a table of contents, not
            # story text. Read-aloud already skips the whole document, so
            # extraction skips it too (either one skipping only part would
            # make the two disagree about what text the book contains).
            # Only an (X)HTML document can be the navigation document: a
            # non-HTML item that also declares properties="nav" is not a
            # table of contents and follows the non-text spine exception
            # below (it must keep importing, as before #2324/#2325).
            if is_html_document(item['media_type']) and is_navigation_document(item['properties']):
                # Every navigation document is advisory, a missing or
                # ambiguous in-spine (X)HTML nav included (#2455's rule,
                # decided for #2461 r7). A nav carries no narrated text, so an
                # absent member drops the table of contents and the chapters
                # still import, exactly as main imported these books. The
                # spine row is the warning; the navigation_source rows above
                # already name the lost nav.
                try:
                    member, recovered = resolver.resolve(
                        declared_href, spine_index=spine_index)
                except EpubAmbiguousResourceError:
                    member, recovered = None, False
                if member is None:
                    skipped_paths[declared_href] = 'missing_archive_resource'
                    skipped_spine[spine_index] = declared_href, False, 'missing_archive_resource'
                    continue
                navigation_documents += 1
                skipped_paths[member] = 'navigation_document'
                skipped_spine[spine_index] = member, recovered, 'navigation_document'
                continue
            if not is_html_document(item['media_type']):
                # A deliberately non-text entry is never read. Resolve it so a
                # case-recovered image reports `non_html_resource` against the
                # member a navigation target now names, but keep main's import
                # for a missing or ambiguous image: it cannot change the text.
                try:
                    member, recovered = resolver.resolve(
                        declared_href, spine_index=spine_index)
                except EpubAmbiguousResourceError:
                    member, recovered = None, False
                reported_resource = member if member is not None else declared_href
                skipped_paths[reported_resource] = 'non_html_resource'
                skipped_spine[spine_index] = reported_resource, recovered, 'non_html_resource'
                continue
            member, recovered = resolver.resolve(declared_href, spine_index=spine_index)
            if member is None:
                raise EpubMissingSpineResourceError(
                    f'Missing EPUB spine resource at spine index {spine_index}: '
                    f'{declared_href!r} is not in the archive',
                    spine_index=spine_index, item_id=item_id, resource=declared_href)
            validate_retained_member_name(member)
            href = member
            # Counted before the linear decision: this is a declared text
            # document even when it is outside the primary reading order, so a
            # book with a nav plus only non-linear chapters is not misreported
            # as navigation-only.
            text_documents += 1
            if not is_linear_spine_item(itemref):
                # A ``linear="no"`` document is outside the primary reading
                # order. Read-aloud skips it and load_epub skips it, so
                # narration must skip it too (Rule 15): otherwise the script
                # holds text the read-aloud EPUB has no document for. Resolve
                # first, so a missing or ambiguous member still refuses with
                # the same diagnostics as a linear spine item.
                skipped_paths[href] = 'non_linear_spine_item'
                skipped_spine[spine_index] = href, recovered, 'non_linear_spine_item'
                continue
            if stat.S_ISLNK(zf.getinfo(href).external_attr >> 16):
                # The bytes of a link are its target path, not a chapter (#4215).
                raise ValueError(f"EPUB archive entry is a symbolic link: {href!r}")
            html_bytes = zf.read(href)
            targets = toc_by_path.get(href, [])
            anchor_ids = {fragment for fragment, _ in targets if fragment}
            try:
                if media_type != 'application/xhtml+xml' and (
                        html_bytes.count(b'<') > MAX_HTML_DEPTH or b'\x00' in html_bytes[:4]):
                    check_epub_html_limits(get_epub_xhtml_text(html_bytes, resource=href), resource=href)
                html5 = html5_reader.get_chapter(
                    html_bytes, media_type, href, on_warning=partial(reader_warnings.__setitem__, href))
                text, anchor_positions, anchor_counts, xml_stats = get_epub_resource_text_with_anchors(
                    *((html5.xhtml, href, 'application/xhtml+xml') if html5 else (html_bytes, href, media_type)),
                    anchor_ids, from_html5=html5 is not None, image_text=partial(images.read_text, href))
            except ValueError as error:
                # Report and ordinary extraction share this path, so a
                # malformed resource is an actionable error in both. The
                # static reason and bounded spine index come before the
                # user-controlled resource path, so diagnostics truncation
                # (2000 chars) cannot push the reason out of the detail
                # for a very long internal member name. Resource text is
                # never included.
                message = (f'Malformed EPUB resource at spine index '
                           f'{spine_index}: {error}')
                if repr(href) not in str(error):
                    # The shared markup refusals and the #2368 strict
                    # fallback already name the resource; append it only for
                    # a cause that does not, so the name appears once
                    # (review 4 N5).
                    message += f' (resource {href!r})'
                raise ValueError(message) from error
            if html5 is None:
                # Export converts any other text/html chapter to XHTML first.
                check_chapter(html_bytes, href, item['media_type'])
            # The report names a line of the page in the book, not of the XHTML.
            if html5:
                xml_stats.update(hidden_elements=html5.hidden_elements, first_hidden_location=html5.first_hidden_location)
            unread_images += xml_stats['unread_images']
            changed_images = changed_images or xml_stats['changed_images']
            if report is not None:
                recovered_page = get_epub_utf8_recovery(html_bytes)
                xml_stats['encoding_warnings'] = list(_get_epub_encoding_warnings(
                    recovered_page or html_bytes, text, recovered=recovered_page is not None))
            pages[spine_index] = _ChapterText(
                href, recovered, text, anchor_positions, anchor_counts, xml_stats,
                hashlib.sha256(html_bytes).hexdigest() if report is not None else None)

        # Later chapters can supply the only evidence for an earlier initial.
        # Finish titles and report hashes in spine order, without reopening pages.
        joins = _get_initial_joins(pages)
        for spine_index, item_id in enumerate(spine_ids):
            declared_href = manifest[item_id]['path']
            if spine_index in skipped_spine:
                if report is not None:
                    member, recovered, reason = skipped_spine[spine_index]
                    recovery_fields = {}
                    if recovered:
                        report.apply_resource_recovery(
                            context='spine', spine_index=spine_index,
                            item_id=item_id, href=declared_href, member=member)
                        recovery_fields = {'declared_href': declared_href,
                                           'path_resolution': 'normalized_full_path'}
                    report.apply_row('spine', index=spine_index, item_id=item_id,
                                     resource=member, reason=reason, **recovery_fields)
                continue
            page = pages.pop(spine_index)
            href, recovered = page.resource, page.recovered
            targets = toc_by_path.get(href, [])
            text, anchor_positions = _get_joined_paragraphs(page.text, page.anchors, joins.get(spine_index))
            anchor_counts, xml_stats = page.counts, page.stats
            hidden_count = xml_stats['hidden_elements']
            first_hidden_location = xml_stats['first_hidden_location']
            hidden_anchors = xml_stats['hidden_anchors']
            body_characters = len(text.strip())
            has_body_text = has_body_text or bool(normalize_extracted_text(text).strip())
            processed_paths.add(href)
            decisions = (_get_epub_toc_title_decisions(text, anchor_positions, targets,
                                                       hidden_anchors=hidden_anchors)
                         if include_report or include_navigation_only else None)
            insertion_options = {'decisions': decisions} if decisions is not None else {}
            decisions = decisions or []
            body = text
            text = _insert_epub_toc_titles(body, anchor_positions, targets, **insertion_options)
            title_lines = _get_added_title_lines(body, text, decisions)
            text = text.strip()
            if report is not None:
                for reason, count in xml_stats['encoding_warnings']:
                    report.apply_row('encoding_warning', resource=href, spine_index=spine_index,
                                     reason=reason, count=count)
                if recovered:
                    report.apply_resource_recovery(
                        context='spine', spine_index=spine_index, item_id=item_id,
                        href=declared_href, member=href)
                if navigation_head is not None:
                    member, head = navigation_head
                    titles = '\n'.join(row['label'] for row in decisions
                                       if row['reason'] == 'insert_navigation_label')
                    for reason, count in _get_epub_encoding_warnings(head, titles):
                        report.apply_row('encoding_warning', resource=member, spine_index=spine_index,
                                         reason=reason, count=count)
                for decision in decisions:
                    report.apply_row('navigation_target', resource=href, spine_index=spine_index,
                                     coordinate_scope='plain_resource_before_titles_and_normalization',
                                     anchor_occurrences=anchor_counts.get(decision['fragment'], 0),
                                     **decision)
                if hidden_count:
                    report.note_html_hidden_omitted()
                    report.apply_row('hidden_content', resource=href, spine_index=spine_index,
                                     reason='html_hidden_attribute',
                                     omitted_elements=hidden_count,
                                     first_location=first_hidden_location)
                if xml_stats['head_text_line'] is not None:
                    # Text the XHTML head rule dropped (#2561); read-aloud
                    # never maps it either.
                    report.apply_row('omitted_content', resource=href, spine_index=spine_index,
                                     reason='xhtml_head_not_spoken',
                                     head_body_only=xml_stats['head_body_only'],
                                     first_location=f"line {xml_stats['head_text_line']}")
                resolved = list(anchor_positions.values())
                report.apply_row('resource_policy', resource=href,
                                 reason='all_extracted_text_kept_including_before_first_target',
                                 characters_before_first_resolved_anchor=min(resolved) if resolved else None,
                                 duplicate_anchor_policy='first_occurrence',
                                 inserted_navigation_labels=sum(row['reason'] == 'insert_navigation_label' for row in decisions),
                                 body_characters_before_titles=body_characters)
                spine_recovery_fields = (
                    {'declared_href': declared_href, 'path_resolution': 'normalized_full_path'}
                    if recovered else {})
                report.apply_row('spine', index=spine_index, item_id=item_id, resource=href,
                                 reason='included' if body_characters else 'navigation_label_only' if text else 'no_readable_text',
                                 resource_sha256=page.digest,
                                 text_sha256=hashlib.sha256(normalize_extracted_text(text).encode('utf-8')).hexdigest(),
                                 **spine_recovery_fields)
            if text:
                chapters.append(text)
                chapter_sources.append((href, title_lines))

        if blocker is None and (report is not None or include_navigation_only):
            # Read-along export normalizes and parses every manifest XHTML
            # document, including off-spine pages and non-linear pages beside
            # narrated chapters (#4672).
            from epub_package import EpubXmlEncodingError
            from epub_readaloud import (
                _ensure_html5_doctype,
                _get_retained_xml_limit,
                _normalize_retained_xhtml,
                _parse_safe_epub_xml,
                _read_archive_xml_bounded,
            )
            spine_id_set = set(spine_ids)
            for item_id, item in toc_manifest.items():
                if item.get('media_type') != 'application/xhtml+xml':
                    continue
                if is_navigation_document(item.get('properties')):
                    continue
                try:
                    member, _ = resolver.resolve(item['path'])
                except EpubAmbiguousResourceError:
                    continue
                if item_id in spine_id_set:
                    if not (has_body_text and skipped_paths.get(member) == 'non_linear_spine_item'):
                        continue
                if (member is None or member in processed_paths or member in omitted_names
                        or member not in archive_paths):
                    continue
                if stat.S_ISLNK(zf.getinfo(member).external_attr >> 16):
                    continue
                try:
                    raw = _read_archive_xml_bounded(zf, member, _get_retained_xml_limit())
                    normalized = _ensure_html5_doctype(_normalize_retained_xhtml(raw, member))
                    _parse_safe_epub_xml(normalized, member)
                except (ParseError, EpubXmlEncodingError) as error:
                    blocker = ValueError(f'Built EPUB XHTML is malformed: {member} ({error})')
                    break
                except (EpubMarkupRefusal, ValueError) as error:
                    blocker = error
                    break

        if report is not None:
            # main's label parity: a navigation target is "in the manifest"
            # only when an item declares that path exactly. A resolved member
            # must not change the label (it can be another item's exact file).
            manifest_paths = set(get_declared_manifest_paths(manifest))
            for path, fragment, label in toc_entries:
                if path not in processed_paths:
                    report.apply_row('navigation_target', resource=path, fragment=fragment, label=label,
                                     reason=skipped_paths.get(path) or ('missing_archive_resource' if path not in archive_paths
                                         else 'target_not_in_manifest' if path not in manifest_paths else 'target_outside_spine_not_extracted'))
    text = normalize_extracted_text('\n\n'.join(chapters))
    navigation_only = bool(navigation_documents) and not text_documents
    extracted: dict[str, Any] | None = report.get_report(text) if report is not None else None
    if text and not has_body_text and (report is not None or include_navigation_only):
        # The upload refuses a book that has only its contents labels (#4650).
        extracted = {**(extracted or {}), 'navigation_labels_only': True}
    if (blocker or omitted or replacement or missing_target) and (report is not None or include_navigation_only):
        if extracted is None:
            extracted = {}
        if blocker:
            detail = str(blocker)[:512]
            warning = f'Read-along export is unavailable. {detail}'
            if isinstance(blocker, UnsafeEpubMember):
                key = 'script.upload.unsafe-member'
                values = {'member': blocker.member[:480]}
            else:
                key = 'script.upload.readaloud-warning'
                values = {'detail': detail}
        elif replacement:
            members = ', '.join([replacement, *omitted.values()])[:480]
            warning = f'Could not use EPUB navigation files {members}. Read-along export will rebuild navigation from the NCX.'
            key = 'script.upload.rebuilt-nav'
            values = {'members': members}
        elif missing_target:
            warning = f'Read-along export will skip table of contents links to missing files, including {missing_target}.'
            key = 'script.upload.missing-nav-target'
            values = {'href': missing_target}
        elif len(skipped) == 1 and skipped[0][1] == 'unsafe_navigation_replaced_by_ncx':
            member = skipped[0][0][:480]
            warning = f'Skipped unsafe EPUB navigation file {member}. Using the NCX table of contents.'
            key = 'script.upload.replaced-nav'
            values = {'member': member}
        else:
            members = ', '.join(omitted.values())[:480]
            warning = f'Skipped unsafe EPUB navigation files: {members}'
            key = 'script.upload.skipped-navigation'
            values = {'members': members}
        extracted.update(readaloud_warning=warning, readaloud_warning_key=key,
                         readaloud_warning_values=values)
    if encoding_notices:
        warning = ('The EPUB table of contents can be read in two encodings. '
                   'Check the chapter titles before recording.')
        logger.warning(warning)
        if include_navigation_only or include_report:
            if extracted is None:
                extracted = {}
            if extracted.get('readaloud_warning'):
                extracted['readaloud_warning'] += ' ' + warning
                extracted['ambiguous_navigation_encoding'] = True
            else:
                extracted.update(readaloud_warning=warning,
                                 readaloud_warning_key='script.upload.ambiguous-navigation',
                                 readaloud_warning_values={})
    controls = (_get_control_character_warning(
        text, [(file, chapter, titles) for (file, titles), chapter in zip(chapter_sources, chapters, strict=True)],
        navigation[-1][0]) if include_navigation_only or include_report else None)
    if controls:
        extracted = extracted or {}
        other = extracted.get('readaloud_warning')
        other_key = extracted.get('readaloud_warning_key')
        other_values = extracted.get('readaloud_warning_values')
        extracted.update(controls)
        if other:
            extracted['readaloud_warning'] += ' ' + other
            if other_key and other_key != 'script.upload.control-characters':
                extracted['secondary_readaloud_warning'] = {
                    'key': other_key,
                    'values': other_values or {},
                    'text': other,
                }
    inline_notice = bool(unread_images or ((changed_images or joins) and not blocker))
    if inline_notice and (include_navigation_only or include_report):
        extracted = extracted or {}
        inline_parts = []
        if unread_images:
            inline_parts.append(f'Check the text before recording. The EPUB has {unread_images} unreadable inline '
                                f'{"image" if unread_images == 1 else "images"}. Letters or symbols may be missing.')
        if (changed_images or joins) and not blocker:
            inline_parts.append('Read-along export may fail because the imported words differ from the original EPUB '
                                'where it uses pictures or separate capital letters.')
        inline_text = ' '.join(inline_parts)
        extracted['readaloud_warning'] = ' '.join(filter(None, [extracted.get('readaloud_warning'), inline_text]))
        if controls:
            extracted['inline_text_warning'] = inline_text
        else:
            extracted.pop('ambiguous_navigation_encoding', None)
            extracted.update(readaloud_warning_key='script.upload.inline-text',
                             readaloud_warning_values={'count': unread_images})
    if reader_warnings and (include_navigation_only or include_report):
        resource, warning = next(iter(reader_warnings.items()))
        if len(reader_warnings) > 1:
            warning += f' ({len(reader_warnings)} chapters)'
        if extracted is None:
            extracted = {}
        if not (controls or inline_notice):
            extracted['readaloud_warning'] = ' '.join(filter(None, [extracted.get('readaloud_warning'), warning]))
        # The page writes this sentence in its own language, after any other.
        extracted['html_reader_warning'] = {
            'count': len(reader_warnings), 'resource': resource[:480],
            'command': html5_reader.install_command}
    if include_navigation_only:
        return text, extracted, navigation_only
    if extracted is not None:
        return text, extracted
    return text
