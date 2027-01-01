"""The text checks of a chunk take time in step with its length (#3807, #3926).

A badly converted file can hold long runs of spaces or dots, or many quotation
marks that never close. Some checks then tried every way to share such a run
between two parts of a pattern. A quote that starts with 70 dots kept a book
busy for hours.

The loops are checked by counting steps. A pattern has no steps to count, so its
CPU time at growing lengths is compared, never with a number of seconds and never
by the clock on the wall, which other programs change (#4791). The guards
that make a pattern fast must not change its matches: each guarded pattern is
compared with its plain form.
"""
import re
import sys
import unittest
from unittest.mock import Mock

from hypothesis import example, given, strategies as st

import generate_script
import pass_quality as pq
from tests import hypothesis_profile  # noqa: F401  (registers the profile)
from tests.pass_quality_family import PASS_QUALITY_FAMILY
from tests.refactor_patch_helpers import patch_family
from tests.test_support import get_cpu_seconds

SPACE_RUNS = (' ', '\n', ' \n', '\u3000')


def get_best_time(call, text, calls=1):
    """-> the least CPU time of up to five runs of `calls` calls: another process can only make a run longer."""
    best, spent = None, 0.0
    for _ in range(5):
        took = get_cpu_seconds(lambda: [call(text) for _ in range(calls)])
        best, spent = took if best is None else min(best, took), spent + took
        if spent > 0.05:
            break
    return best


def _get_clock_floor():
    """-> CPU-time cushion for coarse thread clocks such as Windows's 15.6 ms tick (#4523, #4791)."""
    return 0.05 if sys.platform == 'win32' else 1e-4


def _get_measured_calls(call, text, target, max_calls=100_000):
    """-> a call count whose CPU time reaches `target`, without dividing by a zero clock reading (#4791)."""
    calls = 1
    while calls < max_calls and get_best_time(call, text, calls) < target:
        calls = min(calls * 2, max_calls)
    return calls


class GrowthCase(unittest.TestCase):
    def check_growth(self, call, make, start=250):
        """Twice the text may take twice the time. Six times that is still accepted.

        Four times the time for twice the text passes that limit after three or
        four doublings, and the loop stops there. So a failure is quick as well.
        Another process can slow a measurement down, so only three in a row count.
        """
        floor = _get_clock_floor()
        for factor in (4, 8, 16):
            short_text, long_text = make(start), make(start * factor)
            readings = []
            while not readings or readings[-1][1] >= 6 * factor * readings[-1][0] + floor:
                self.assertLess(len(readings), 3, f'{start * factor} characters against {start}: {readings}')
                readings.append((get_best_time(call, short_text), get_best_time(call, long_text)))


class PatternGrowthTests(GrowthCase):
    """Each pattern on its own slow text: a run of spaces that no match can follow."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.GRAMMARS = tuple({id(g): g for g in pq._AUTO_READING_GRAMMARS.values()}.values())
        cls.CLAUSES = tuple({id(c): c for c in [*pq._AUTO_REPORTING_CLAUSES.values(), *pq._AUTO_DISPLAY_CLAUSES.values()]}.values())

    def check_runs(self, patterns, before, after='x', how='search', units=SPACE_RUNS, start=250):
        for name, pattern in patterns.items():
            for unit in units:
                with self.subTest(pattern=name, before=before, unit=unit):
                    self.check_growth(getattr(pattern, how), lambda n, unit=unit: before + unit * (n // len(unit)) + after, start)

    def test_an_optional_mark_after_a_lead(self):
        for before, names in {'He said': ('_DIALOGUE_QUOTE_PREFIX', '_AUTO_SPEECH_LEAD', '_AUTO_GROUNDED_LEAD'),
                              'He repeated': ('_MIMICRY_PRONOUN_PREFIX',),
                              'He called': ('_CALLED_QUOTE_PREFIX', '_ACTIVE_CALLED_QUOTE_PREFIX'),
                              'The sign reads': ('_AUTO_DISPLAY_LEAD', '_AUTO_BARE_READ'),
                              'The sign said': ('_PRINTED_LABEL',)}.items():
            self.check_runs({name: getattr(pq, name) for name in names}, before)
        self.check_runs({'_AUTO_HINT_SPEECH_VERB': pq._AUTO_HINT_SPEECH_VERB}, 'He said', units=(' ', '\t'))
        for before in ('He said', 'The sign reads'):
            self.check_runs({f'clause lead {i}': lead for i, (lead, _) in enumerate(self.CLAUSES)}, before)
        self.check_runs({f'grammar lead {i}': g.lead for i, g in enumerate(self.GRAMMARS)}, 'The sign reads')

    def test_an_optional_mark_before_a_tail(self):
        self.check_runs({name: getattr(pq, name) for name in (
            '_DIALOGUE_QUOTE_SUFFIX', '_AUTO_DISPLAY_TAIL', '_AUTO_SPEECH_TAIL', '_AUTO_GROUNDED_TAIL')}, '')
        self.check_runs({f'clause tail {i}': tail for i, (_, tail) in enumerate(self.CLAUSES)}, '')
        self.check_runs({f'grammar tail {i}': g.tail for i, g in enumerate(self.GRAMMARS)}, '')
        self.check_runs({f'grammar inverted {i}': g.inverted for i, g in enumerate(self.GRAMMARS) if g.inverted}, '')

    def test_the_subject_of_a_reading(self):
        self.check_runs({f'grammar {i}': g.tail for i, g in enumerate(self.GRAMMARS)}, 'the sign')
        self.check_runs({f'grammar {i}': g.tail for i, g in enumerate(self.GRAMMARS)}, 'the')
        self.check_runs({f'grammar {i}': g.inverted for i, g in enumerate(self.GRAMMARS) if g.inverted}, 'reads the sign', ' (')

    def test_marks_at_a_quote(self):
        self.check_runs({'_PAUSE_CANDIDATE': pq._PAUSE_CANDIDATE}, '“')
        self.check_growth(pq._has_internal_clause_break, lambda n: 'a' + '.' * n + 'x')
        self.check_growth(lambda text: pq._TRAILING_QUOTE_PUNCT.sub('', text), lambda n: 'a' + ', ' * n + 'x')

    def test_line_breaks_before_a_notice_or_a_name(self):
        self.check_runs({name: getattr(pq, name) for name in ('_WRITTEN_MIMIC_PREFIX', '_MIMICRY_NAMED_PREFIX')},
                        'a', units=('\n', ' \n', '\n\u3000'), start=100)

    def test_a_glossed_term(self):
        self.check_runs({'_LOCAL_GLOSSED_OBJECT_RE': pq._LOCAL_GLOSSED_OBJECT_RE}, 'Rache')

    def test_a_clause_joint(self):
        joints = {name: getattr(pq, name) for name in (
            '_SOURCE_CONTRAST_RE', '_TRAILING_CONCESSION_RE', '_TRAILING_COORD_RE', '_HEARER_FOR_ADJUNCT_RE')}
        self.check_runs(joints, 'The radio')
        self.check_runs({'_TRAILING_COORD_RE': pq._TRAILING_COORD_RE}, 'He left and', 'x\ny z')
        self.check_runs({'_TRAILING_CONCESSION_RE': pq._TRAILING_CONCESSION_RE}, 'He left although', 'x\ny z')

    def test_a_relative_source(self):
        relative = {'_RELATIVE_SOURCE_CLAUSE_RE': pq._RELATIVE_SOURCE_CLAUSE_RE}
        self.check_runs(relative, 'The tape', 'played on')
        self.check_runs(relative, 'The tape from which', 'x\ny z')
        self.check_growth(pq._RELATIVE_SOURCE_CLAUSE_RE.search, lambda n: 'a, ' * (n // 3) + 'b')

    def test_a_device_clause(self):
        names = ('_SHUTDOWN_PASSIVE', '_SHUTDOWN_ACTIVE', '_DEVICE_STOPPED', '_SPEAKING_STEP', '_DEVICE_IN_PLACE',
                 '_DEVICE_MOVE', '_DEVICE_RESUMED', '_DEVICE_RESTART_ACTIVE')
        self.check_runs({name: getattr(pq, name) for name in names}, 'The radio', how='fullmatch')
        for before, after, name in (('The radio’s', 'x', '_SHUTDOWN_PASSIVE'), ('Tom muted', 'x\ny', '_SHUTDOWN_ACTIVE'),
                                    ('Tom turned off', 'x\ny', '_SHUTDOWN_ACTIVE'), ('Tom turned', 'x', '_SHUTDOWN_ACTIVE'),
                                    ('Tom turned the', 'radio', '_SHUTDOWN_ACTIVE'), ('Tom moved', 'it', '_DEVICE_MOVE'),
                                    ('Tom moved the', 'radio', '_DEVICE_MOVE'), ('Tom restarted', 'x\ny', '_DEVICE_RESTART_ACTIVE'),
                                    ('Tom turned', 'x', '_DEVICE_RESTART_ACTIVE'), ('Tom turned the', 'radio', '_DEVICE_RESTART_ACTIVE'),
                                    ('Tom turned back on', 'x\ny', '_DEVICE_RESTART_ACTIVE')):
            self.check_runs({name: getattr(pq, name)}, before, after, how='fullmatch')

    def test_an_object_on_display(self):
        line = "'Look,' he said, holding 'a card' to Ada."
        self.assertIsNotNone(pq._DISPLAYED_OBJECT.fullmatch(line + '  She read it.'))
        self.check_runs({'_DISPLAYED_OBJECT': pq._DISPLAYED_OBJECT}, line, '\nx', how='fullmatch', units=(' ', '\t'))


class DottedLineTests(GrowthCase):
    """One row of dots had 2,000 times more ways to be read for each 20 dots more."""

    def test_a_row_of_dots_before_a_word(self):
        target = 0.02 if sys.platform == 'win32' else 0.002
        floor = _get_clock_floor()
        for mark in '.・。':
            with self.subTest(mark=mark):
                self.assertTrue(pq._PAUSE_BODY.fullmatch(mark * 40 + '!'))
                # Longer rows would keep the old pattern busy for minutes.
                # One call takes about a microsecond, so enough of them for a clear reading run together.
                short, long = (mark * n + ' name' for n in (16, 28))
                calls = _get_measured_calls(pq._PAUSE_BODY.fullmatch, short, target)
                times = [get_best_time(pq._PAUSE_BODY.fullmatch, text, calls) for text in (short, long)]
                self.assertLess(times[1], 20 * times[0] + floor)

    def test_a_quote_that_starts_with_dots(self):
        def analyze(text):
            return pq.analyze_outer_quote_regions(text, auto_quote_roles=True)

        def make(dots):
            return f'“{"." * dots} what?” he asked.\n\nThe form said “{"." * dots} name” in red.'
        analyze(make(3))
        short, long = get_best_time(analyze, make(22)), get_best_time(analyze, make(44))
        self.assertLess(long, 60 * short + _get_clock_floor())
        for dots in (3, 3000):
            self.assertEqual(['SPOKEN', 'NARRATOR', 'SPOKEN', 'NARRATOR'], [region['type'] for region in analyze(make(dots))['regions']])

    def test_coarse_cpu_clock_stays_safe(self):
        """A 15.6 ms thread clock on Windows never divides by zero on short calls (#4523, #4791)."""
        from types import SimpleNamespace
        from unittest.mock import patch
        import tests.test_support as support

        now = [0.0]
        step = 1 / 64

        def tick():
            return now[0] // step * step

        def linear(text):
            now[0] += 1e-6 * len(text)

        def quadratic(text):
            now[0] += 1e-7 * len(text) * len(text)

        with patch.object(support, 'time', SimpleNamespace(thread_time=tick, process_time=tick)), \
                patch.object(sys, 'platform', 'win32'):
            self.check_growth(linear, 'a'.__mul__, 10)
            self.assertEqual(100_000, _get_measured_calls(lambda _t: None, 'a', 0.02))
            with self.assertRaises(AssertionError):
                self.check_growth(quadratic, 'a'.__mul__, 250)


class CountedText(str):
    """A text that counts how often one of its characters is read."""
    reads = 0

    def __getitem__(self, index):
        CountedText.reads += 1
        return str.__getitem__(self, index)


def clear_caches():
    """Forget the texts that the reader has seen, because it reads a text less often when it has an answer to it (#3996)."""
    seen = set()
    for mod in PASS_QUALITY_FAMILY:
        for found in list(vars(mod).values()):
            obj_id = id(found)
            if obj_id not in seen and hasattr(found, 'cache_clear'):
                seen.add(obj_id)
                found.cache_clear()


def count_calls(call):
    """-> how many functions `call` starts, those written in C included. A slow computer starts just as many."""
    count = 0

    def note(frame, event, function):
        nonlocal count
        count += event in ('call', 'c_call')

    clear_caches()
    before = sys.getprofile()
    sys.setprofile(note)
    try:
        call()
    finally:
        sys.setprofile(before)
    return count


def count_reads(call, text):
    clear_caches()
    CountedText.reads = 0
    call(CountedText(text))
    return CountedText.reads


QUOTE_PARTS = ['“', '”', '„', '"', '«', '»', '「', '」', '『', 'a', ' ', '5', '.\n\n', '\n\n', ' Tom asked.\n\n', '!']


class QuoteWalkTests(unittest.TestCase):
    """The walks that pair quotation marks read a mark a fixed number of times."""
    WALKS = {
        'strict': lambda text: pq._paired_quote_intervals(text, 0, len(text), unpaired=[]),
        'continued': lambda text: pq._paired_quote_intervals(text, 0, len(text), [], []),
        'cut pause': lambda text: pq._paired_quote_intervals(text, 0, len(text), [], [], keep_open_turn=True),
        'nested': pq._split_nested_quote_segments,
    }

    @given(st.lists(st.sampled_from(QUOTE_PARTS), max_size=3).map(''.join),
           st.lists(st.sampled_from(QUOTE_PARTS), min_size=1, max_size=5).map(''.join))
    @example('', '“a ')
    @example('', '„“')
    @example('', '“「a')
    @example('', '”')
    @example('『»6"', '5„55„““')
    @example('', ' “\u3000 Tom asked.\n\n「„')
    def test_twice_the_marks_take_twice_the_reads(self, head, unit):
        for name, walk in self.WALKS.items():
            short, long = (count_reads(walk, head + unit * count) for count in (40, 80))
            self.assertLessEqual(long, 2.6 * short + 200, name)

    def test_a_text_that_was_read_before_counts_the_same(self):
        short, long = ('“„' + '““' * count for count in (40, 80))
        walk = self.WALKS['strict']
        reads = [count_reads(walk, short) for _ in range(2)]
        self.assertEqual(reads[0], reads[1])
        self.assertLessEqual(count_reads(walk, long), 2.6 * reads[1] + 200)

    @given(st.lists(st.sampled_from([*QUOTE_PARTS, '\n\n“', '\n\n„', '\n\n"']), max_size=24).map(''.join), st.booleans(), st.booleans())
    @example('„\n\n"\n\n“”\n\n"', False, False)
    @example('『"\n\n"\n\n"', True, True)
    @example('『\n\n“\n\n“', True, True)
    @example('\n\n„\n\n„"\n\n"', True, True)
    def test_what_a_failed_walk_read_does_not_change_the_rest(self, text, reading, keep):
        # After an unpaired stretch the walk goes on with what it read before.
        # A call that starts there has read nothing yet and must find the same rest.
        def walk(begin, rest_from):
            continued, unpaired = [] if reading else None, []
            pairs = pq._paired_quote_intervals(text, begin, len(text), continued, unpaired, keep_open_turn=keep)
            return ([row for row in pairs if row[0] >= rest_from], [row for row in unpaired if row[0] >= rest_from],
                    [mark for mark in continued or [] if mark >= rest_from])
        with patch_family(PASS_QUALITY_FAMILY, '_get_guillemet_direction', return_value=('«', '»')):
            for _, stop in walk(0, 0)[1]:
                self.assertEqual(walk(stop, stop), walk(0, stop), (text, stop))

    def test_a_mark_that_was_a_closer_before(self):
        # Each `“` closes a `„` for one walk and opens the next walk, because the single quotes hide the `„`.
        short, long = (count_reads(pq._split_nested_quote_segments, '‘„’“ ' * count) for count in (200, 400))
        self.assertLess(long, 3 * short)

    def test_a_run_of_blank_lines_in_a_continued_quote(self):
        short, long = (count_reads(self.WALKS['continued'], '“a' + ' \n\n' * count + '“b”') for count in (100, 200))
        self.assertLess(long, 3 * short)

    def test_an_open_quote_does_not_count_all_blank_lines(self):
        def count(size):
            read, blank_line = [], Mock(wraps=pq._BLANK_LINE)
            blank_line.finditer.side_effect = lambda *args, find=pq._BLANK_LINE.finditer: [read.append(1) or match for match in find(*args)]
            with patch_family(PASS_QUALITY_FAMILY, '_BLANK_LINE', blank_line):
                self.WALKS['cut pause']('“a\n\n“b\n\nc\n\n' * size)
            return len(read)
        self.assertLess(count(80), 3 * count(40))

    def test_a_walk_keeps_nested_pairs(self):
        self.assertEqual([('plain', '« '), ('quote', 'a', '“”'), ('plain', ' b')], pq._split_nested_quote_segments('« “a” b'))
        self.assertEqual([('plain', '« '), ('quote', 'a „b', '“”'), ('plain', ' c'), ('quote', '„d“', '“”'), ('plain', ' ')],
                         pq._split_nested_quote_segments('« ‘a „b’ c“ „d“ ” '))

    def test_single_marks_share_what_they_looked_up(self):
        def count(length):
            with patch_family(PASS_QUALITY_FAMILY, '_walk_single_quote_closer', wraps=pq._walk_single_quote_closer) as walk:
                pq._split_nested_quote_segments('‘' + ('‘s’ “b”' * length)[:length])
            return walk.call_count
        self.assertLess(count(120), 6 * count(60))

    def test_unpaired_stretches_are_merged_in_one_pass(self):
        class Stretch(tuple):
            looked_at = 0

            def __getitem__(self, index):
                Stretch.looked_at += 1
                return tuple.__getitem__(self, index)

            def __iter__(self):
                Stretch.looked_at += 1
                return tuple.__iter__(self)

        def count(size):
            lists = iter([[Stretch((10 * i, 10 * i + 4)) for i in range(size)], [Stretch((10 * i + 2, 10 * i + 8)) for i in range(size)]])
            Stretch.looked_at = 0
            with patch_family(PASS_QUALITY_FAMILY, '_paired_quote_intervals', side_effect=lambda *a, unpaired=None, **k:
                              (a[4] if unpaired is None else unpaired).extend(next(lists))):
                self.assertEqual([(10 * i + 2, 10 * i + 4) for i in range(size)], pq._get_unpaired_quote_stretches('a'))
            return Stretch.looked_at
        self.assertLess(count(80), 3 * count(40))


class ListedQuoteTests(GrowthCase):
    def test_openers_without_a_closer(self):
        self.check_growth(lambda text: pq.classify_lexical_quote_regions(text, {'regions': []}), lambda n: '“' * n)

    def test_a_row_without_a_quote_does_not_read_all_quotes(self):
        def count(size):
            source = ' '.join(f'“word {i}”' for i in range(size))
            regions = [{'type': 'SPOKEN', 'text': f'dash line {i}'} for i in range(size)]
            with patch_family(PASS_QUALITY_FAMILY, 'normalize_text', wraps=pq.normalize_text) as normalize:
                pq.classify_lexical_quote_regions(source, {'regions': regions})
            return normalize.call_count
        self.assertLess(count(80), 3 * count(40))

    def test_a_repeated_term_keeps_its_own_place(self):
        # The second “Fire” is called a word, the first and the third are not.
        source = '“Fire” he yelled. The word “Fire” burned. “Fire” again.'
        regions = [{'type': 'SPOKEN', 'text': 'Fire'}, {'type': 'NARRATOR', 'text': 'he yelled.'},
                   {'type': 'SPOKEN', 'text': 'Fire'}, {'type': 'SPOKEN', 'text': 'Fire'}, {'type': 'SPOKEN', 'text': 'Fire'}]
        roles = [region.get('quote_role') for region in pq.classify_lexical_quote_regions(source, {'regions': regions})['regions']]
        self.assertEqual([None, None, 'LEXICAL_QUOTE', None, None], roles)

    def test_a_quote_before_the_last_match_is_not_used(self):
        # No row has the first “Fire”. The row “Smoke” passes it.
        source = '“Fire” he yelled. “Smoke” she said. The word “Fire” burned.'
        regions = [{'type': 'SPOKEN', 'text': 'Smoke'}, {'type': 'SPOKEN', 'text': 'Fire'}]
        roles = [region.get('quote_role') for region in pq.classify_lexical_quote_regions(source, {'regions': regions})['regions']]
        self.assertEqual([None, 'LEXICAL_QUOTE'], roles)

    def test_straight_terms_in_a_long_paragraph(self):
        def check_all(text):
            return [pq._is_nested_straight_term(text, at, '“') for at in range(0, len(text), 4) if text[at] == '"']
        self.assertEqual([True, True], check_all('"a" "b" '))
        self.assertEqual([False], check_all('"a\n\nb" '))
        self.check_growth(check_all, lambda n: '"a" ' * n)


class ContextGrowthTests(GrowthCase):
    def test_line_breaks_before_a_quote(self):
        self.check_growth(lambda text: pq._get_auto_event_prefix(text, 240, 480), lambda n: 'He ran. ' * 100 + '\n' * n)

    def test_a_last_sentence_of_one_letter_is_found(self):
        self.assertEqual('A  ', pq._get_auto_event_prefix('Many words before. He went. A  ', 7, 0))

    def test_dash_lines_without_a_blank_line(self):
        self.check_growth(lambda text: pq.analyze_outer_quote_regions(text, auto_quote_roles=False), lambda n: '— Oui.\n' * (n // 7), start=500)

    def test_stray_closers(self):
        self.check_growth(lambda text: pq.analyze_outer_quote_regions(text, auto_quote_roles=False), lambda n: 'a ”' * (n // 3))

    def test_a_device_named_after_a_run_of_spaces(self):
        self.check_growth(lambda text: pq._get_device_antecedent(text, 0, [], None), lambda n: 'he read' + ' ' * n + 'x y')

    def test_a_reply_that_stops_in_a_code_block(self):
        self.assertEqual('[{"a": 1}]', generate_script.clean_json_string('```json \n\n [{"a": 1}]\n```'))
        self.check_growth(generate_script.clean_json_string, lambda n: '```json' + '\n' * n + '[{"a": 1}', start=1000)

    def test_a_radio_sentence_through_the_step_one_check(self):
        def check(gap):
            text = f'The radio clicked{gap}quietly.\n"Hello there," she said.'
            result = pq.validate_segment_quality(text, [{'type': 'NARRATOR', 'text': text}])
            return [finding['code'] for finding in result['findings']]
        self.assertEqual(['mixed_quote_region'], check(' '))
        self.assertEqual(['mixed_quote_region'], check(' ' * 400))
        self.check_growth(lambda text: pq._get_playback_transition(text, ''), lambda n: 'The radio clicked' + ' ' * n + 'quietly')


# A guard only skips tries that cannot succeed. Guard -> the plain form that has the same matches.
PLAIN = [(pq._WORDS_TO_GAP, '.+?'), (pq._TO_GAP, ''), (r'(?P<before>\S.*|[^\S\n](?=\n*\s\S))(?:\n\s*|\s)', r'(?P<before>.+)\s+'),
         (pq._REST_OF_LINE, '.+'), (r'(?m:^)(?P<before>.+?)(?:,\s*|(?<!\s)\s+)', r'(?P<before>.+?)(?:,\s*|\s+)'),
         (r'(?:(?<!\s)|(?=\s\S))', ''), (r'(?:(?<!\s)|(?!\s))', ''), (r'(?:(?!\s)[\w’' + r"'\s-]+?|\s)", r"[\w’'\s-]+?"),
         (r'(?:,\s*|(?<!\s)\s+|)', r',?\s*'), (r'(?:,|(?<!\s))\s+', r',?\s+'), (r'(?<![.!?…。！？,;:，、\s])', ''),
         (r'(?!\.)', ''), (r'(?![.．])', ''), ('(?!・)', ''), ('(?!。)', ''),
         (r'(?:(?:[—–―-]|[?!？！]+)\s*)?(?:[…⋯‥]|[.．]\s*[.．]', r'(?:[—–―-]|[?!？！]+)?\s*(?:[…⋯‥]|[.．]\s*[.．]'),
         *((rf'\s*(?:{mark}\s*)?', rf'\s*{mark}?\s*') for mark in ('[,;:]', '[:,=]', '[:,]', '[:=]', '[,:]', ','))]
# `~` is a gap. Hypothesis fills it with spaces, line breaks, a comma or a word.
SENTENCES = {
    '_SHUTDOWN_PASSIVE': ['The radio~was~already~switched~off', 'The radio~’s~been~muted', 'It~has~been~stopped'],
    '_SHUTDOWN_ACTIVE': ['Tom~has~muted~the radio', 'Tom~turned~off~the radio', 'Tom~turned~the~radio~off', 'Tom~turned~off'],
    '_DEVICE_STOPPED': ['The radio~has~suddenly~stopped~playing'],
    '_SPEAKING_STEP': ['Ada~stepped~forward~to~speak'],
    '_DEVICE_IN_PLACE': ['The radio~in~the~front~room'],
    '_DEVICE_MOVE': ['The radio~was~moved~from~the~hall~into~the~attic', 'Tom~moved~the~radio~back~to~the~hall', 'Tom~moved~into~the~hall'],
    '_DEVICE_RESUMED': ['The radio~did~not~start~playing~again', 'The radio~was~switched~back~on'],
    '_DEVICE_RESTART_ACTIVE': ['Tom~may~have~restarted~the~radio', 'Tom~turned~the~radio~back~on', 'Tom~turned~back~on~the radio', 'Tom~turned~back~on'],
    '_RELATIVE_SOURCE_CLAUSE_RE': ['The tape~from~which~she~read', 'a~b~the tape~,~by~whom~it was~read'],
    '_TRAILING_COORD_RE': ['She left~,~and~the radio~played', 'He sat~,~then~it~stopped'],
    '_TRAILING_CONCESSION_RE': ['She left~,~even~though~it~played'],
    '_HEARER_FOR_ADJUNCT_RE': ['It played~,~for~the~guests~to~hear'],
    '_SOURCE_CONTRAST_RE': ['He left~,~but~she~,~so~they~yet~but~stayed'],
    '_PAUSE_CANDIDATE': ['He said “~—~…~” and', '‘~?!~.~.~’'],
    '_PAUSE_BODY': ['~—~....~', '~..~.~', '~...…...!~', '~・・・。。~'],
    '_TRAILING_QUOTE_PUNCT': ['Stop~.~,~!~', 'Wait~...~what~?'],
    '_CALLED_QUOTE_PREFIX': ['He~called~,~', 'He~called~:~'],
    '_DIALOGUE_QUOTE_SUFFIX': ['~,~said~the~old~man', '~he~quietly~said'],
    '_AUTO_SPEECH_TAIL': ['~,~said~Tom~.', '~Tom~said~,'],
    '_AUTO_BARE_READ': ['It~read~:~', 'It~reads~,~'],
}
GAPS = st.text(alphabet=' \n\t\u3000\u2029', max_size=4) | st.sampled_from([' ', ' ', ' , ', ',', ' x ', '. '])


def get_plain_form(pattern):
    text = pattern.pattern
    for guard, plain in PLAIN:
        text = text.replace(guard, plain)
    return re.compile(text, pattern.flags)


def get_matches(pattern, text, how):
    found = [pattern.fullmatch(text)] if how == 'fullmatch' else pattern.finditer(text)
    return [match and (match.span(), match.groupdict()) for match in found]


class SameMatchTests(unittest.TestCase):
    FULLMATCH = ('_SHUTDOWN_PASSIVE', '_SHUTDOWN_ACTIVE', '_DEVICE_STOPPED', '_SPEAKING_STEP', '_DEVICE_IN_PLACE', '_DEVICE_MOVE',
                 '_DEVICE_RESUMED', '_DEVICE_RESTART_ACTIVE', '_PAUSE_BODY')

    def check(self, name, text):
        pattern = getattr(pq, name)
        plain = get_plain_form(pattern)
        self.assertNotEqual(plain.pattern, pattern.pattern, name)
        how = 'fullmatch' if name in self.FULLMATCH else 'search'
        if name == '_RELATIVE_SOURCE_CLAUSE_RE':
            text = text.strip()  # as its caller does
        self.assertEqual(get_matches(plain, text, how), get_matches(pattern, text, how), (name, text))

    @given(st.data())
    def test_a_guarded_pattern_has_the_matches_of_its_plain_form(self, data):
        for name, sentences in SENTENCES.items():
            sentence = data.draw(st.sampled_from(sentences))
            self.check(name, ''.join(part + data.draw(GAPS) for part in sentence.split('~')))

    def test_the_sample_sentences_match(self):
        # Three of them have no object. They match only if a run of spaces leaves one for it.
        for name, sentences in SENTENCES.items():
            find = getattr(getattr(pq, name), 'fullmatch' if name in self.FULLMATCH else 'search')
            for sentence in sentences:
                self.assertTrue(find(sentence.replace('~', ' ')) or find(sentence.replace('~', '   ')), sentence)

    def test_the_first_space_can_be_the_whole_subject(self):
        for name, text in (('_DEVICE_STOPPED', '   stopped'), ('_SHUTDOWN_ACTIVE', '  muted it'), ('_DEVICE_IN_PLACE', ' \n in the hall')):
            self.check(name, text)
            self.assertIsNotNone(getattr(pq, name).fullmatch(text))

    def test_a_run_without_a_word_leaves_a_space_for_the_object(self):
        for name, text, group in (('_DEVICE_MOVE', 'Tom moved   into the hall', 'object'), ('_SHUTDOWN_ACTIVE', 'Tom turned   off', 'before'),
                                  ('_DEVICE_RESTART_ACTIVE', 'Tom turned   back on', 'before'), ('_SHUTDOWN_ACTIVE', 'Tom muted  ', 'object')):
            self.check(name, text)
            self.assertEqual(' ', getattr(pq, name).fullmatch(text)[group])

    @given(st.text(alphabet=' \n\u3000a', max_size=6), st.sampled_from(['', ',']), st.text(alphabet=' \n\u3000', min_size=1, max_size=200),
           st.integers(0, 122), st.sampled_from(['', '\n', ' ', ' \n', ' said so']))
    @example('', ',', ' ' * 150, 120, '\n')
    @example('', ',', '\n', 120, '\n')
    @example('', ',', ' ', 121, '')
    def test_a_reporting_verb_near_the_end(self, lead, comma, spaces, length, end):
        for verb in pq._REPORTING_VERBS[3:-1].split('|'):
            text = 'He said that. ' * 20 + lead + verb + comma + spaces + 'I see' * 30
            text = text[:len(text) - 150 + length] + end
            plain, found = pq._REPORTING_VERB_TAIL.search(text), pq._get_reporting_verb_tail(text)
            self.assertEqual(plain and plain.span(1), found and found.span(1), text[250:])

    def test_a_notice_after_a_line_break(self):
        # Only the start of this match moved, and the callers ask only if there is one.
        for gap in ('\n', '  \n', '\n \n  ', '. '):
            for name, words in (('_WRITTEN_MIMIC_PREFIX', 'Posters repeated '), ('_MIMICRY_NAMED_PREFIX', 'Tom repeated ')):
                self.assertIsNotNone(getattr(pq, name).search('it rained' + gap + words), (name, gap))
                self.assertIsNone(getattr(pq, name).search('it rained ' + words), name)


class KeptResultTests(unittest.TestCase):
    """Short texts with the answers that the checks gave before they were made faster."""

    def test_a_walk_over_a_few_marks(self):
        # text, places of marks that belong to the words -> pairs, stretches without a pair
        for text, content, pairs, unpaired in (
                ('"', {0}, [], []),
                ('„““', {1}, [], [(0, 1), (2, 3)]),
                ('„„”', (), [(1, 2)], [(0, 1)]),
                ('“„»""«', (), [(2, 5)], [(0, 1), (1, 2)]),
                ('\n\n“\n\n"\n\n"«»', (), [], [(2, 5), (5, 11)]),
                ('“\n\n“a\n\n\n\n\n\n“', (), [], [(0, 3), (3, 11), (11, 12)]),
                ('\n\n\n\n"\n\n"', (), [], [(4, 8)])):
            with self.subTest(text=text):
                found = []
                self.assertEqual(pairs, pq._paired_quote_intervals(
                    text, 0, len(text), [], found, keep_open_turn=True, content_marks=content))
                self.assertEqual(unpaired, found)

    def test_inches_inside_a_quote(self):
        for text, parts in (('“6"”', [('quote', '6"', '“”')]),
                            ('““6"”', [('plain', '“'), ('quote', '6"', '“”')]),
                            ('„„6"“', [('plain', '„'), ('quote', '6"', '“”')])):
            self.assertEqual(parts, pq._split_nested_quote_segments(text), text)

    def test_an_english_quote_inside_german_speech(self):
        text = '„Er rief “Hi” laut“'
        self.assertEqual([True, False], [pq._is_nested_english_opener(text, at) for at, char in enumerate(text) if char == '“'])

    def test_a_straight_quote_right_after_a_blank_line(self):
        for text, nested in (('„a\u2029"b"', True), ('„a "b"', True), ('„a "b\u2029c"', False)):
            self.assertIs(nested, pq._is_nested_straight_term(text, text.index('"'), '„'), text)

    def test_a_stray_closer_after_a_verb(self):
        for text, tag in (('said a”', 'said'), ('He said Go away.”', 'He said')):
            regions = pq.analyze_outer_quote_regions(text, auto_quote_roles=False)['regions']
            self.assertEqual([('NARRATOR', tag), ('SPOKEN', text[len(tag) + 1:-1])], [(row['type'], row['text']) for row in regions])

    def test_an_opener_without_a_closer_is_no_term(self):
        for text, role in (('called "a', None), ('called "a"', 'LEXICAL_QUOTE')):
            regions = pq.classify_lexical_quote_regions(text, {'regions': [{'type': 'SPOKEN', 'text': 'a'}]})['regions']
            self.assertEqual([role], [row.get('quote_role') for row in regions], text)

    def test_a_clause_ends_at_its_first_mark(self):
        radio = {'det': 'the', 'tokens': ('radio',)}
        for check, text, answer in (
                (pq._extract_clause_subject_np, 'The radio in the hall. It stopped', radio),
                (pq._extract_clause_subject_np, 'The radio stopped, and the tape played', radio),
                (pq._extract_governing_np, 'the radio, a gift', radio),
                (pq._extract_postposed_appositive_np, 'the radio, which played', radio),
                (pq._classify_explicit_quote_source_arg, 'the radio; the old man', {'kind': 'media', 'np': radio})):
            self.assertEqual(answer, check(text, ''), text)


if __name__ == '__main__':
    unittest.main()
