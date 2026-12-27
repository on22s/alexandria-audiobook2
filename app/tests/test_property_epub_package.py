"""Property tests for EPUB package bounds, preflight ratios, and heading pruning (#4166)."""
from collections import Counter
import difflib
import io
import stat
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET
import zipfile

from hypothesis import example, given, strategies as st

import alexandria_alignment
import nanahoshi_epub_navigation_text
import epub_package
from epub_package import (EpubNavigationEvidence, EpubResourceResolver,
                          _TITLE_PRESENT_RATIO, _normalize_toc_label,
                          get_epub_package, preflight_retained_members)
from tests import hypothesis_profile  # noqa: F401  (loads the bounded profile)

_CJK_ALPHABET = '甲乙丙丁戊己庚辛'
_NON_ASCII_STR = st.text(alphabet=_CJK_ALPHABET, min_size=1, max_size=16)


def _reference_heading_choice(headings_by_ch, anchors_by_ch, pairs):
    """Unpruned reference implementation of EpubNavigationEvidence.get_heading_choice."""
    exact = set()
    best = {'utf-8': 0.0, 'declared': 0.0}
    for path, ch_pairs in pairs.items():
        headings = {_normalize_toc_label(h) for h in headings_by_ch[path]}
        anchors = {fid: _normalize_toc_label(txt) for fid, txt in anchors_by_ch[path].items()}
        for choice, raw_label, fragment in ch_pairs:
            label = _normalize_toc_label(raw_label)
            if label.isascii():
                continue
            if label in headings or label == anchors.get(fragment):
                exact.add(choice)
            elif not exact and len(label) <= 500:
                label_text = ''.join(c for c in label if not c.isascii())
                pool = set(headings)
                if fragment in anchors:
                    pool.add(anchors[fragment])
                for heading in pool:
                    if len(heading) > 500:
                        continue
                    heading_text = ''.join(c for c in heading if not c.isascii())
                    if heading_text:
                        ratio = difflib.SequenceMatcher(None, label_text, heading_text).ratio()
                        if ratio >= _TITLE_PRESENT_RATIO:
                            best[choice] = max(best[choice], ratio)
    if exact:
        return next(iter(exact)) if len(exact) == 1 else None
    if best['utf-8'] > best['declared']:
        return 'utf-8'
    if best['declared'] > best['utf-8']:
        return 'declared'
    return None


@st.composite
def _preflight_member_specs(draw):
    """Generate member metadata tuples (name, file_size, compress_size, flag_bits, ctype, mode)."""
    count = draw(st.integers(min_value=1, max_value=6))
    specs = []
    for idx in range(count):
        name = draw(st.sampled_from((f'OEBPS/ch{idx}.xhtml', f'OEBPS/part{idx}.bin', 'OEBPS/dup.xhtml')))
        file_size = draw(st.one_of(
            st.integers(min_value=-5, max_value=2_000),
            st.sampled_from((0, 1_000, 1_001, 20 * 1024**2, 100 * 1024**2)),
        ))
        compress_size = draw(st.one_of(
            st.integers(min_value=-2, max_value=20),
            st.sampled_from((0, 1, 20_388, 100 * 1024**2)),
        ))
        flag_bits = draw(st.sampled_from((0, 0, 0, 0x800, 0x1, 0x40, 0x41)))
        ctype = draw(st.sampled_from((zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED, zipfile.ZIP_DEFLATED, 99)))
        mode = draw(st.sampled_from((0, 0, stat.S_IFREG | 0o644, stat.S_IFDIR | 0o755,
                                     stat.S_IFLNK | 0o777, stat.S_IFIFO | 0o600)))
        specs.append((name, file_size, compress_size, flag_bits, ctype, mode))
    return specs


class EpubPackagePropertyTests(unittest.TestCase):
    """Universal invariants for #4166 bounds, preflight, and fuzzy heading pruning."""

    @example(depth=65, ncx=True)
    @example(depth=62, ncx=False)
    @example(depth=63, ncx=False)
    @given(depth=st.integers(0, 85), ncx=st.booleans())
    def test_legacy_label_recovery_starts_only_within_the_contents_depth_limit(self, depth, ncx):
        label = '<em>' * depth + 'Ÿ' + '</em>' * depth
        if ncx:
            member = 'toc.ncx'
            page = (f'<ncx><navMap><navPoint><navLabel><text>{label}</text></navLabel>'
                    '<content src="c.xhtml"/></navPoint></navMap></ncx>')
            levels = 5 + depth
        else:
            member = 'nav.xhtml'
            page = ('<html xmlns:epub="http://www.idpf.org/2007/ops"><body><nav epub:type="toc">'
                    f'<a href="c.xhtml">{label}</a></nav></body></html>')
            levels = 2 + depth
        raw = ('<?xml version="1.0" encoding="windows-1251"?>' + page).encode()
        # Without an entity declaration, neither XML reading can supply labels at any depth.
        malformed = raw.replace('Ÿ'.encode(), b'&nbsp;')
        self.assertEqual((None, []), alexandria_alignment.get_epub_navigation_import_bytes(malformed, member))
        prepared, warnings = alexandria_alignment.get_epub_navigation_import_bytes(raw, member)
        if levels > 64:
            self.assertEqual((None, []), (prepared, warnings))
        else:
            self.assertIsNotNone(prepared)
            self.assertIn('Её'.encode(), prepared)
            self.assertEqual([{'resource': member, 'reason': 'ambiguous_navigation_encoding'}], warnings)

    @example(title='One', after='About this publication.')
    @given(title=_NON_ASCII_STR, after=_NON_ASCII_STR)
    def test_only_text_inside_the_toc_counts_towards_its_budget(self, title, after):
        # Five elements fit with the title. Text following </em> is part
        # of the label, but text following </nav> belongs to the page.
        for inside, outside in (('', after), (after, '')):
            page = ('<html xmlns:epub="http://www.idpf.org/2007/ops"><body>'
                    f'<nav epub:type="toc"><ol><li><a href="c.xhtml"><em>{title}</em>{inside}</a>'
                    f'</li></ol></nav>{outside}</body></html>')
            data = io.BytesIO()
            with zipfile.ZipFile(data, 'w') as archive:
                archive.writestr('nav.xhtml', page)
            with zipfile.ZipFile(data) as archive, patch.object(
                    nanahoshi_epub_navigation_text, '_MAX_NAVIGATION_TEXT_WORK', 5 + len(title)):
                entries, _ = epub_package._get_epub3_toc_entries(
                    archive, {'nav': {'path': 'nav.xhtml', 'properties': 'nav'}})
            self.assertEqual(None if inside else [('c.xhtml', None, title)], entries)

    @example(depth=2000, title='a' * 20, hidden=False)
    @example(depth=9, title='甲', hidden=True)
    @example(depth=8, title='乙', hidden=False)
    @given(depth=st.integers(1, 40), title=_NON_ASCII_STR, hidden=st.booleans())
    def test_nested_link_limit_preserves_shallow_labels_or_skips_whole_toc(self, depth, title, hidden):
        suffix = '<em aria-hidden="true">omit</em>' if hidden else ''
        links = (f'<a href="c1.xhtml">{title}{suffix}' * depth + '</a>' * depth)
        nav = ('<nav xmlns:epub="http://www.idpf.org/2007/ops" epub:type="toc">'
               f'<a href="part.xhtml">Part</a>{links}</nav>')
        data = io.BytesIO()
        with zipfile.ZipFile(data, 'w') as archive:
            archive.writestr('nav.xhtml', nav)
        with zipfile.ZipFile(data) as archive:
            entries, decisions = epub_package._get_epub3_toc_entries(
                archive, {'nav': {'path': 'nav.xhtml', 'properties': 'nav'}})
        if depth > 8:
            self.assertIsNone(entries)
            self.assertEqual([('nav.xhtml', 'missing_or_malformed_navigation')], decisions)
        else:
            self.assertEqual([('part.xhtml', None, 'Part')]
                             + [('c1.xhtml', None, title * n) for n in range(depth, 0, -1)], entries)

    @example(label_text='甲乙丙', target_text='甲乙丙丁戊', current_best=0.0)
    @example(label_text='甲乙丙丁戊', target_text='甲乙丙', current_best=0.0)
    @example(label_text='甲乙丙丁', target_text='甲乙丙戊', current_best=0.75)
    @given(
        label_text=_NON_ASCII_STR,
        target_text=_NON_ASCII_STR,
        current_best=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    )
    def test_can_improve_fuzzy_heading_never_prunes_improving_pair(
        self, label_text, target_text, current_best
    ):
        exact = difflib.SequenceMatcher(None, label_text, target_text).ratio()
        label_entry = (label_text, len(label_text), Counter(label_text), frozenset(label_text))
        target_entry = (target_text, len(target_text), Counter(target_text), frozenset(target_text))
        allowed = epub_package._can_improve_fuzzy_heading(label_entry, target_entry, current_best)
        if exact >= _TITLE_PRESENT_RATIO and exact > current_best:
            self.assertTrue(allowed)

    @example(
        layout_depth=0,
        headings=['甲乙丙'],
        anchors={},
        pairs=[('甲乙丙丁戊', '己庚辛甲乙', None)],
    )
    @example(
        layout_depth=0,
        headings=['甲乙丙丁戊'],
        anchors={},
        pairs=[('甲乙丙', '己庚辛甲乙', None)],
    )
    @example(
        layout_depth=0,
        headings=['己庚'],
        anchors={'a1': '甲乙丙丁戊'},
        pairs=[('Ch 1 甲乙丙丁', 'Ch 1 己庚辛甲', 'a1')],
    )
    @example(
        layout_depth=80,
        headings=['尴尬'],
        anchors={},
        pairs=[('尴尬', '灏村艾', None)],
    )
    @given(
        layout_depth=st.integers(0, 100),
        headings=st.lists(_NON_ASCII_STR, min_size=1, max_size=4),
        anchors=st.dictionaries(st.sampled_from(('a1', 'a2')), _NON_ASCII_STR, max_size=2),
        pairs=st.lists(
            st.tuples(
                _NON_ASCII_STR,
                _NON_ASCII_STR,
                st.sampled_from((None, 'a1', 'a2')),
            ),
            min_size=1,
            max_size=4,
        ),
    )
    def test_heading_choice_matches_unpruned_reference_within_budget(
        self, layout_depth, headings, anchors, pairs
    ):
        # Inline markup inside a heading or a linked element never changes its text.
        inline, end = '<b>' * layout_depth, '</b>' * layout_depth
        body_parts = [f'<h2>{inline}{h}{end}</h2>' for h in headings]
        body_parts.extend(f'<p id="{fid}">{inline}{txt}{end}</p>' for fid, txt in anchors.items())
        body_parts.append('<aside>' + '<div>' * layout_depth + 'Edition' + '</div>' * layout_depth + '</aside>')
        page = (
            '<?xml version="1.0" encoding="utf-8"?>'
            f'<html xmlns="http://www.w3.org/1999/xhtml"><body>{"".join(body_parts)}</body></html>'
        ).encode('utf-8')
        pages = {'OEBPS/ch1.xhtml': page}
        spine = ET.fromstring('<spine><itemref idref="c0"/></spine>')
        manifest = {'c0': {'path': 'OEBPS/ch1.xhtml', 'media_type': 'application/xhtml+xml'}}
        resolver = EpubResourceResolver(list(pages), list(pages), package_path='OEBPS/content.opf')
        evidence = EpubNavigationEvidence(
            read_member=lambda path: pages[path],
            resolver=resolver,
            manifest=manifest,
            spine=spine,
        )
        nav_pairs = []
        ref_pairs = []
        for u_label, d_label, frag in pairs:
            href = f'ch1.xhtml#{frag}' if frag else 'ch1.xhtml'
            nav_pairs.append(((u_label, href, True), (d_label, href, True)))
            ref_pairs.append(('utf-8', u_label, frag))
            ref_pairs.append(('declared', d_label, frag))
        expected = _reference_heading_choice(
            {'OEBPS/ch1.xhtml': headings},
            {'OEBPS/ch1.xhtml': anchors},
            {'OEBPS/ch1.xhtml': ref_pairs},
        )
        actual = evidence.get_heading_choice('OEBPS/nav.xhtml', nav_pairs)
        self.assertEqual(expected, actual)

    @example(specs=[('OEBPS/bomb.xhtml', 20 * 1024**2, 20_388, 0, zipfile.ZIP_DEFLATED, 0)])
    @example(specs=[('OEBPS/strong.xhtml', 100, 100, 0x40, zipfile.ZIP_DEFLATED, 0)])
    @example(specs=[('OEBPS/c99.xhtml', 100, 100, 0, 99, 0)])
    @example(specs=[('OEBPS/neg.xhtml', 100, -1, 0, zipfile.ZIP_DEFLATED, 0)])
    @example(specs=[
        (f'OEBPS/p{i}.bin', 100 * 1024**2, 100 * 1024**2, 0, zipfile.ZIP_STORED, 0)
        for i in range(3)
    ])
    @given(specs=_preflight_member_specs())
    def test_preflight_retained_members_enforces_ratio_cumulative_and_entry_invariants(self, specs):
        infos = []
        for name, file_size, compress_size, flag_bits, ctype, mode in specs:
            zi = zipfile.ZipInfo(name)
            zi.file_size = file_size
            zi.compress_size = compress_size
            zi.flag_bits = flag_bits
            zi.compress_type = ctype
            zi.external_attr = mode << 16
            infos.append(zi)

        names = [s[0] for s in specs]
        has_dup = len(names) != len(set(names))
        has_neg = any(fs < 0 or cs < 0 for _, fs, cs, _, _, _ in specs)
        over_total = (not has_neg) and sum(fs for _, fs, _, _, _, _ in specs) > alexandria_alignment.EPUB_MAX_EXPANDED_BYTES
        over_ratio = any(
            fs > 0 and fs > max(1, cs) * alexandria_alignment.EPUB_MAX_EXPANSION_RATIO
            for _, fs, cs, _, _, _ in specs
        )
        bad_flag = any(fb & 0x41 for _, _, _, fb, _, _ in specs)
        bad_ctype = any(ct not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED) for _, _, _, _, ct, _ in specs)
        bad_mode = any(stat.S_IFMT(m) not in (0, stat.S_IFREG, stat.S_IFDIR) for _, _, _, _, _, m in specs)
        should_refuse = has_dup or has_neg or over_total or over_ratio or bad_flag or bad_ctype or bad_mode

        if should_refuse:
            with self.assertRaises(ValueError):
                preflight_retained_members(infos)
        else:
            self.assertEqual([], preflight_retained_members(infos))

    @example(payload_len=600, flag_bits=0, ctype=zipfile.ZIP_DEFLATED, mode=0)
    @example(payload_len=64, flag_bits=0x1, ctype=zipfile.ZIP_DEFLATED, mode=0)
    @example(payload_len=64, flag_bits=0x40, ctype=zipfile.ZIP_DEFLATED, mode=0)
    @example(payload_len=64, flag_bits=0, ctype=99, mode=0)
    @example(payload_len=64, flag_bits=0, ctype=zipfile.ZIP_STORED, mode=stat.S_IFLNK | 0o777)
    @given(
        payload_len=st.integers(min_value=16, max_value=700),
        flag_bits=st.sampled_from((0, 0, 0x800, 0x1, 0x40)),
        ctype=st.sampled_from((zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED, 99)),
        mode=st.sampled_from((0, stat.S_IFREG | 0o644, stat.S_IFLNK | 0o777, stat.S_IFDIR | 0o755)),
    )
    def test_get_epub_package_default_enforces_bound_and_member_safety(
        self, payload_len, flag_bits, ctype, mode
    ):
        container = (
            b'<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            b'<rootfiles><rootfile full-path="OEBPS/book.opf"/></rootfiles></container>'
        )
        prefix = b'<package><!-- '
        suffix = b' --></package>'
        pad = max(0, payload_len - len(prefix) - len(suffix))
        package = prefix + b'x' * pad + suffix
        buf = io.BytesIO()
        actual_ctype = zipfile.ZIP_DEFLATED if ctype == 99 else ctype
        with zipfile.ZipFile(buf, 'w') as zf:
            zf.writestr('META-INF/container.xml', container)
            zi = zipfile.ZipInfo('OEBPS/book.opf')
            zi.compress_type = actual_ctype
            if mode:
                zi.external_attr = mode << 16
            zf.writestr(zi, package)
        raw = bytearray(buf.getvalue())
        if flag_bits or ctype == 99:
            lpos = raw.find(b'PK\x03\x04', raw.find(b'PK\x03\x04') + 1)
            cpos = raw.find(b'PK\x01\x02', raw.find(b'PK\x01\x02') + 1)
            if flag_bits:
                raw[lpos + 6] |= flag_bits & 0xFF
                raw[lpos + 7] |= (flag_bits >> 8) & 0xFF
                raw[cpos + 8] |= flag_bits & 0xFF
                raw[cpos + 9] |= (flag_bits >> 8) & 0xFF
            if ctype == 99:
                enc = (99).to_bytes(2, 'little')
                raw[lpos + 8:lpos + 10] = enc
                raw[cpos + 10:cpos + 12] = enc

        cap = 512
        should_refuse = (
            len(package) > cap
            or bool(flag_bits & 0x41)
            or ctype == 99
            or stat.S_IFMT(mode) not in (0, stat.S_IFREG)
        )
        with patch.object(epub_package, 'MAX_PACKAGE_XML_BYTES', cap, create=True):
            with zipfile.ZipFile(io.BytesIO(bytes(raw))) as zf:
                if should_refuse:
                    with self.assertRaises(ValueError):
                        get_epub_package(zf)
                else:
                    opf_path, _ = get_epub_package(zf)
                    self.assertEqual('OEBPS/book.opf', opf_path)


if __name__ == '__main__':
    unittest.main()
