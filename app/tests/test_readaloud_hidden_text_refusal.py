"""The read-along refusal for a script that still holds text the EPUB hides.

An import made before #2326 or #3304 read ``hidden`` text. Such a script now holds
words that no reader narrates, so its export refuses. The refusal names the audio
chunks and says what helps. Synthetic text only.
"""
import re
import unittest
from unittest import mock

import epub_readaloud
from epub_readaloud import build_epub_readaloud
from tests.test_epub_readaloud_title_prefix import (
    XHTML_NS, _aligned_rows, _build, _chapter, _make_epub, _script_entries)
from tests.test_support import keep_html5_helper

setUpModule = keep_html5_helper  # hundreds of books
MEDIA_TYPES = ('application/xhtml+xml', 'text/html')
NEW_SCRIPT = ('If an older version of the app imported this book, '
              'you can also import it again and generate a new script.')


def _whole(first, last=None):
    which, those = ((f'chunk {first}', 'that chunk') if last is None
                    else (f'chunks {first} to {last}', 'those chunks'))
    return (f' The EPUB hides the words in audio {which}, so the export leaves them out. '
            f'Delete {those}. {NEW_SCRIPT}')


def _part(words, first, last=None):
    which, those, whose = ((f'chunk {first}', 'that chunk', 'its') if last is None
                           else (f'chunks {first} to {last}', 'those chunks', 'their'))
    return (f' The EPUB hides {words!r} in audio {which}, so the export leaves it out. '
            f'Take it out of {those} and generate {whose} audio again. {NEW_SCRIPT}')


def _book(chapters, media_type):
    """``chapters`` are body contents, or whole documents."""
    return _make_epub({f'ch{number}.xhtml': body if body.startswith('<html') else _chapter(body)
                       for number, body in enumerate(chapters, 1)},
                      [('ch1.xhtml', 'Zq')], media_type=media_type)


def _get_refusal(raw, chunks, *, qwen):
    try:
        _build(raw, chunks, qwen=qwen)
    except ValueError as error:
        return str(error)
    return None


def _split_note(refusal):
    details, _, note = refusal.partition(' The EPUB hides ')
    return details, note and f' The EPUB hides {note}'


def _follow(note, chunks):
    """Do what the note says: delete the chunks, or take the words out of them."""
    numbers = re.search(r'in audio chunks? (\d+)(?: to (\d+))?', note)
    first, last = int(numbers[1]), int(numbers[2] or numbers[1])
    if ' Delete ' in note:
        return chunks[:first - 1] + chunks[last:]
    hidden = re.match(r" The EPUB hides '([^']*)'", note)[1].split()
    kept = []
    for chunk in chunks[first - 1:last]:
        words = chunk.split()
        plain = [re.sub(r'\W', '', word).lower() for word in words]
        # The words end the first chunk, begin the last one, or stand inside one.
        for size in range(min(len(hidden), len(words)), 0, -1):
            at = next((at for at in range(len(words) - size + 1) if plain[at:at + size] == hidden[:size]), None)
            if at is not None:
                del words[at:at + size]
                hidden = hidden[size:]
                break
        kept.append(' '.join(words))
    return chunks[:first - 1] + [chunk for chunk in kept if chunk] + chunks[last:]


SIX = '<p>One.</p><p hidden="">Secret words of six more here.</p><p>Two.</p>'
HIDDEN_TEXT_ROWS = [
    # what, the chapters, the script, the note
    ('a whole chunk', ['<p>One.</p><p hidden="">Secret words.</p><p>Two.</p>'],
     ['One.', 'Secret words.', 'Two.'], _whole(2)),
    ('the first chunk', ['<p hidden="">Secret.</p><p>One.</p><p>Two.</p>'],
     ['Secret.', 'One.', 'Two.'], _whole(1)),
    ('the last chunk', ['<p>One.</p><p>Two.</p><p hidden="">Secret.</p>'],
     ['One.', 'Two.', 'Secret.'], _whole(3)),
    ('two chunks', [SIX], ['One.', 'Secret words', 'of six more here.', 'Two.'], _whole(2, 3)),
    ('two elements', ['<p>One.</p><p hidden="">Secret.</p><div aria-hidden="true">Words.</div><p>Two.</p>'],
     ['One.', 'Secret.', 'Words.', 'Two.'], _whole(2, 3)),
    ('hidden inside hidden', ['<p>One.</p><div hidden=""><p>Secret</p><p hidden="">words.</p></div><p>Two.</p>'],
     ['One.', 'Secret words.', 'Two.'], _whole(2)),
    ('aria-hidden', ['<p>One.</p><p aria-hidden="true">Secret.</p><p>Two.</p>'],
     ['One.', 'Secret.', 'Two.'], _whole(2)),
    ('a hidden graphic', ['<p>One.</p><svg xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
                          '<text>Secret</text></svg><p>Two.</p>'],
     ['One.', 'Secret', 'Two.'], _whole(2)),
    ('a hidden reading', ['<p>One.</p><p hidden=""><ruby>字<rt>じ</rt></ruby></p><p>Two.</p>'],
     ['One.', 'じ', 'Two.'], _whole(2)),
    ('a title of another vocabulary', [
        '<p>One.</p><p hidden=""><x:title xmlns:x="urn:x">Secret</x:title> words.</p><p>Two.</p>'],
     ['One.', 'Secret words.', 'Two.'], _whole(2)),
    ('a chunk that starts with it', ['<p>One.</p><p hidden="">Secret.</p><p>Two.</p>'],
     ['One.', 'Secret. Two.'], _part('secret', 2)),
    ('a chunk that ends with it', ['<p>One.</p><p hidden="">Secret.</p><p>Two.</p>'],
     ['One. Secret.', 'Two.'], _part('secret', 1)),
    ('a chunk with it inside', ['<p>One.</p><p hidden="">Secret.</p><p>Two.</p>'],
     ['One. Secret. Two.'], _part('secret', 1)),
    ('a phrase in a paragraph', ['<p>One <b hidden="">secret</b> two.</p><p>Three.</p>'],
     ['One secret two.', 'Three.'], _part('secret', 1)),
    ('the second phrase of two', ['<p>One <b hidden="">secret</b> two <i hidden="">words</i> three.</p>'],
     ['One two words three.'], _part('words', 1)),
    ('a phrase before another element', ['<p>One <b hidden="">secret</b><i>two</i>.</p><p>Three.</p>'],
     ['One secret two.', 'Three.'], _part('secret', 1)),
    ('beside a title of another vocabulary', [
        '<p>One <x:title xmlns:x="urn:x">old</x:title> <b hidden="">secret</b> two.</p>'],
     ['One old secret two.'], _part('secret', 1)),
    ('beside a word with a hidden letter', ['<p>Al<b hidden="">x</b>pha one.</p><p hidden="">Secret.</p><p>Two.</p>'],
     ['Alpha one. Secret. Two.'], _part('secret', 1)),
    ('two mixed chunks', [SIX], ['One. Secret words', 'of six more here. Two.'],
     _part('secret words of six more here', 1, 2)),
    ('a cut table', ['<table><tr><td>One</td><td hidden="">secret</td><td>two</td></tr></table>'],
     ['One secret', 'two'], _part('secret', 1)),
    # A hidden copy of the text beside it. Without the repeated words the first
    # difference comes later than the hidden text.
    ('a copy of the next words', ['<h1 hidden="">Part One</h1><p>Part One</p><p>Two.</p>'],
     ['Part One', 'Part One', 'Two.'], _whole(1)),
    ('a copy of the last words', ['<p>Part One</p><h1 hidden="">Part One</h1><p>Two.</p>'],
     ['Part One', 'Part One', 'Two.'], _whole(2)),
    ('a copy on both sides, where the nearest is named',
     ['<h1 hidden="">Part One</h1><p>Part One</p><h1 hidden="">Part One</h1><p>Two.</p>'],
     ['Part One', 'Part One', 'Two.'], _whole(2)),
    ('text that starts like the next words', ['<p>One.</p><p hidden="">Two secrets.</p><p>Two.</p>'],
     ['One.', 'Two secrets.', 'Two.'], _whole(2)),
    # Files of their own.
    ('the end of a file', ['<p>One.</p><p hidden="">Secret.</p>', '<p>Two.</p>'],
     ['One.', 'Secret.', 'Two.'], _whole(2)),
    ('a hidden file', ['<p>One.</p>', '<p hidden="">Secret.</p>', '<p>Two.</p>'],
     ['One.', 'Secret.', 'Two.'], _whole(2)),
    ('three files', ['<p>One.</p><p hidden="">A b.</p>', '<p hidden="">C d.</p>', '<p hidden="">E f.</p><p>Two.</p>'],
     ['One.', 'A b.', 'C d.', 'E f.', 'Two.'], _whole(2, 4)),
    ('the last file', ['<p>One.</p>', '<p>Two.</p>', '<p hidden="">Secret.</p>'],
     ['One.', 'Two.', 'Secret.'], _whole(3)),
    ('the end of a file in a mixed chunk', ['<p>One.</p><p hidden="">Secret.</p>', '<p>Two.</p>'],
     ['One. Secret.', 'Two.'], _part('secret', 1)),
    ('a file with a hidden body', [
        '<p>One.</p>', f'<html xmlns="{XHTML_NS}"><head><title>T</title></head><body hidden=""><p>Secret.</p></body></html>',
        '<p>Two.</p>'], ['One.', 'Secret.', 'Two.'], _whole(2)),
    ('a file with a hidden root', [
        '<p>One.</p>', f'<html xmlns="{XHTML_NS}" hidden=""><head><title>T</title></head><body><p>Secret.</p></body></html>',
        '<p>Two.</p>'], ['One.', 'Secret.', 'Two.'], _whole(2)),
    ('a file without a body', [
        f'<html xmlns="{XHTML_NS}"><head><title>T</title></head>One <b hidden="">secret</b> two.</html>'],
     ['One secret two.'], _part('secret', 1)),
    ('the end of the book in a mixed chunk', ['<p>One.</p><p>Two.</p><p hidden="">Secret.</p>'],
     ['One.', 'Two. Secret.'], _part('secret', 2)),
    # A user who removed only some of the chunks still needs the rest named.
    ('its first chunk alone', [f'<p>Zero.</p>{SIX}'], ['Zero.', 'One.', 'Secret words', 'Two.'], _whole(3)),
    ('its first words in a later mixed chunk', [f'<p>Zero.</p>{SIX}'], ['Zero.', 'One. Secret words', 'Two.'],
     _part('secret words', 2)),
    ('its first chunk at the end of the book', ['<p>One.</p><p hidden="">Secret words of six more here.</p>'],
     ['One.', 'Secret words'], _whole(2)),
    ('its second chunk alone', [SIX], ['One.', 'of six more here.', 'Two.'], _whole(2)),
    ('its outer chunks', [SIX], ['One.', 'Secret words', 'more here.', 'Two.'], _whole(2, 3)),
    ('its first words in a mixed chunk', [SIX], ['One. Secret words', 'Two.'], _part('secret words', 1)),
    ('a chunk without words between two', [
        '<p>One.</p><p hidden="">A b.</p><p hidden="">***</p><p hidden="">C d.</p><p>Two.</p>'],
     ['One.', 'b.', '***', 'C d.', 'Two.'], _whole(2, 4)),
    ('its last words in a mixed chunk', [SIX], ['One.', 'more here. Two.'], _part('more here', 2)),
]
# These need the rules of HTML, which the readers use for every media type but XHTML's own.
HTML_ROWS = [
    ('attributes in capitals', ['<p>One.</p><p HIDDEN="">Secret.</p><p ARIA-HIDDEN="true">Words.</p><p>Two.</p>'],
     ['One.', 'Secret.', 'Words.', 'Two.'], _whole(2, 3)),
    ('beside a silent label', [
        f'<html xmlns="{XHTML_NS}"><head><title>T</title><body><p>One <svg><title>no</title></svg>'
        '<b hidden="">secret</b> two.</p></body></head></html>'], ['One secret two.'], _part('secret', 1)),
    ('beside the label of a graphic', [
        '<svg><foreignObject><p>One <title>old</title> <b hidden="">secret</b> two.</p></foreignObject></svg>'],
     ['One old secret two.'], _part('secret', 1)),
]


class HiddenTextRefusalTests(unittest.TestCase):
    def test_a_refusal_for_hidden_text_names_the_chunks_and_the_advice_works(self):
        rows = [(row, media_type) for row in HIDDEN_TEXT_ROWS for media_type in MEDIA_TYPES]
        rows += [(row, media_type) for row in HTML_ROWS for media_type in ('text/html', 'application/other-html')]
        for (what, chapters, chunks, note), media_type in rows:
            raw = _book(chapters, media_type)
            for qwen in (False, True):
                with self.subTest(what, media_type=media_type, qwen=qwen):
                    refusal = _get_refusal(raw, chunks, qwen=qwen)
                    self.assertIsNotNone(refusal, 'the export must still refuse')
                    self.assertEqual(note, _split_note(refusal)[1], refusal)
                    # A chunk-timed export cannot split a chunk between files.
                    left = _follow(note, chunks)
                    self.assertIsNone(_get_refusal(raw, left, qwen=True), left)

    def test_a_refusal_for_other_words_has_no_note(self):
        secret = '<p>One.</p><p hidden="">Secret.</p><p>Two.</p>'
        deep = '<div>' * 3000 + 'Secret.' + '</div>' * 3000
        for what, body, chunks in (
                ('nothing hidden', '<p>One.</p><p>Two.</p>', ['One.', 'Secret.', 'Two.']),
                ('another word', secret, ['One.', 'Other.', 'Two.']),
                ('a missing chunk', secret, ['One.']),
                ('hidden at another place', '<p hidden="">Secret.</p><p>One.</p><p>Two.</p>',
                 ['One.', 'Secret.', 'Two.']),
                ('hidden after that place', '<p>One.</p><p>Two.</p><p hidden="">Secret.</p>',
                 ['One.', 'Secret.', 'Two.']),
                ('a part of it before other words', SIX, ['One.', 'of six more here.', 'Three.']),
                ('its words in another order', SIX, ['One.', 'more here.', 'Secret words', 'Two.']),
                ('a copy that the script holds once', '<h1 hidden="">Part One</h1><p>Part One</p><p>Two.</p>',
                 ['Part One', 'Three.']),
                ('a hidden element without words', '<p>One.</p><p hidden="">***</p><p>Two.</p>',
                 ['One.', 'Other.', 'Two.']),
                ('a hidden script', '<p>One.</p><script hidden="">secret</script><p>Two.</p>',
                 ['One.', 'Secret.', 'Two.']),
                ('hidden inside a script', '<p>One.</p><script><b hidden="">secret</b></script><p>Two.</p>',
                 ['One.', 'Secret.', 'Two.']),
                ('hidden words after the next ones', '<p>One <b hidden="">secret</b> two.</p><p>Three.</p>',
                 ['One two secret.', 'Three.']),
                ('another word before hidden text', '<p>One two.</p><p hidden="">Secret.</p><p>Three.</p>',
                 ['One too.', 'Secret.', 'Three.']),
                # Longer repeats than the hidden text itself would make the search quadratic.
                ('a hidden word that the text repeats twice', '<p hidden="">Ha.</p><p>Ha.</p><p>Ha.</p><p>Two.</p>',
                 ['Ha.', 'Ha.', 'Ha.', 'Two.']),
                ('another last chunk', '<p>One.</p><p hidden="">Secret.</p>', ['One.', 'Other.']),
                ('hidden text nested too deep to read', f'<p>One.</p><div hidden="">{deep}</div><p>Two.</p>',
                 ['One.', 'Secret.', 'Two.']),
                ('a wholly hidden book', '<p hidden="">Secret.</p>', ['Secret.'])):
            for media_type in MEDIA_TYPES:
                with self.subTest(what, media_type=media_type):
                    refusal = _get_refusal(_book([body], media_type), chunks, qwen=True)
                    self.assertIsNotNone(refusal)
                    self.assertNotIn('hides', refusal)

    def test_the_note_follows_the_whole_refusal(self):
        end = ['<p>One.</p><p hidden="">Secret.</p>', '<p>Two.</p>']
        rows = (
            (['<p>One.</p><p hidden="">Secret.</p><p>Two.</p>'], ['One.', 'Secret.', 'Two.'], True,
             "No unambiguous synchronization for spine text: 'Two.' (no exact contiguous normalized "
             "coverage; partial hint 0.67; first difference: EPUB 'two', spoken 'secret', at audio "
             "chunk 2 in book order)" + _whole(2)),
            (['<ul><li>One</li><li hidden="">secret</li><li>two</li></ul>'], ['One', 'secret', 'two'], True,
             "No unambiguous synchronization for spine text: 'two' (no exact contiguous normalized "
             "coverage; partial hint 0.67; first difference: EPUB 'two', spoken 'secret', at audio "
             "chunk 2 in book order) Split the chunk between list items." + _whole(2)),
            (['<p>One.</p><p hidden="">Two secrets.</p><p>Two.</p><p>Three.</p>'],
             ['One.', 'Two secrets.', 'Two.', 'Three.'], True,
             "One script chunk spans multiple spine segments (first spine text 'Two.' continues beyond "
             "one segment); supported mapping is one segment per contiguous chunk range — re-split the "
             "chunk or re-align the script." + _whole(2)),
            (end, ['One. Secret.', 'Two.'], True,
             "A script chunk continues past the end of the previous EPUB file, but the next file does "
             "not start with its remaining words (next file starts 'Two.')." + _part('secret', 1)),
            (end, ['One. Secret.', 'Two.'], False,
             "A script chunk continues from one EPUB file into the next (a chapter split across files, "
             "at 'OEBPS/ch1.xhtml'). Chunk-timed mode has no timing inside a chunk to split its audio "
             "between the files; build in Qwen mode, which times each file from aligned words."
             + _part('secret', 1)),
            (end[:1], ['One. Secret.'], True,
             'The book ends inside a script chunk that has more words than the EPUB text; failing closed.'
             + _part('secret', 1)),
            (['<p>One.</p>', '<p>Two.</p><p hidden="">Secret words.</p>'],
             ['One.', 'Two.', 'Secret.', 'Words.'], True,
             'Script entries outside spine coverage ([0..1] mapped of 4); failing closed. The first '
             "uncovered entry is audio chunk 3 in book order: 'Secret.'." + _whole(3, 4)),
        )
        for chapters, chunks, qwen, refusal in rows:
            for media_type in MEDIA_TYPES:
                with self.subTest(refusal[:50], qwen=qwen, media_type=media_type):
                    self.assertEqual(refusal, _get_refusal(_book(chapters, media_type), chunks, qwen=qwen))

    def test_a_chunk_timed_refusal_does_not_read_the_next_file_for_the_note(self):
        # The chunk covers two files, so this mode refuses it with or without the hidden words.
        raw = _book(['<p>One.</p>', '<p hidden="">Secret.</p><p>Two.</p>'], 'application/xhtml+xml')
        self.assertIn('build in Qwen mode', _get_refusal(raw, ['One. Two.'], qwen=False))
        details, note = _split_note(_get_refusal(raw, ['One. Secret. Two.'], qwen=False))
        self.assertIn('build in Qwen mode', details)
        self.assertEqual('', note)
        self.assertEqual(_part('secret', 1), _split_note(_get_refusal(raw, ['One. Secret. Two.'], qwen=True))[1])

    def test_a_refusal_reads_again_only_the_chapters_around_the_mismatch(self):
        chapters = ['<p>One.</p>', '<p>Two.</p>', '<p>Three.</p>', '<p hidden="">Secret.</p>', '<p>Four.</p>']
        raw = _book(chapters, 'text/html')
        with mock.patch.object(epub_readaloud, 'get_xhtml_segments',
                               wraps=epub_readaloud.get_xhtml_segments) as read:
            refusal = _get_refusal(raw, ['One.', 'Two.', 'Three.', 'Secret.', 'Four.'], qwen=True)
        self.assertEqual(_whole(4), _split_note(refusal)[1])
        # The book as a browser reads it, then the same book as the older code reads it.
        self.assertEqual([1, 2, 3, 4, 5, 3, 4, 5] * 2, [int(re.search(r'ch(\d)', call.args[1])[1]) for call in read.mock_calls])

    def test_the_note_quotes_both_ends_of_a_long_text(self):
        words = [f'word{letter}' for letter in 'abcdefghijklm']
        for size, quoted in ((12, ' '.join(words[:12])),
                             (13, 'worda wordb wordc wordd worde wordf ... wordh wordi wordj wordk wordl wordm')):
            raw = _book([f'<p>One.</p><p hidden="">{" ".join(words[:size])}</p><p>Two.</p>'], 'text/html')
            with self.subTest(size=size):
                refusal = _get_refusal(raw, [f'One. {" ".join(words[:size])}', 'Two.'], qwen=True)
                self.assertEqual(_part(quoted, 1), _split_note(refusal)[1])

    def test_the_note_counts_chunks_as_the_script_does(self):
        # Rows without audio are not exported, so positions and row numbers differ.
        for chunks, numbers, note in (
                (['One.', 'Secret words', 'of six more here.', 'Two.'], (3, 5, 8, 9), _whole(6, 9)),
                (['One.', 'Secret words of six more here.', 'Two.'], (3, 5, 8), _whole(6))):
            entries = _script_entries(chunks)
            for entry, index in zip(entries, numbers, strict=True):
                entry['index'] = index
            with self.subTest(note=note), self.assertRaises(ValueError) as caught:
                build_epub_readaloud(
                    retained_epub_bytes=_book([SIX], 'text/html'), audio_bytes=b'\xff\xfbmp3',
                    audio_filename='audiobook.mp3', script_entries=entries, aligned_rows=_aligned_rows(chunks))
            self.assertEqual(note, _split_note(str(caught.exception))[1])


if __name__ == '__main__':
    unittest.main()
