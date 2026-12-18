"""The scanned UI modules must never show the user a bare English literal.

What this verifies, precisely: in every file listed in SOURCES
(``app-core.js``, ``app-training.js``, ``app-voicelab.js``), the first argument of
``showToast``, ``showActionError``, ``getActionErrorMessage`` and
``confirmIfRemote``, the extra shown arguments in EXTRA_SHOWN_ARGS (the recovery
text of ``showActionError`` / ``getActionErrorMessage`` and the subject of
``copyToClipboard``), and every ``.textContent =`` / ``.innerText =`` assignment
are not written as raw string literals. Other arguments are not scanned; add an
entry to EXTRA_SHOWN_ARGS when another argument reaches the screen. User-facing English lives in
``t('<key>', '<English>', {...})`` so that ``app/static/i18n/ui.*.json`` can
translate it; a raw literal is shown to every locale exactly as typed.

#2017 wrote this for app-core.js. #2019 found the same bug in the Training tab
and converted its eighteen failure paths, so the scanner is parametrised by
file (SOURCES) rather than copied: one scanner, one rule set, every file that
adopts it listed there. #2018 added app-voicelab.js the same way, and the
clipboard-subject check, which found two subjects #2017 had missed. The
alternative is a second and then a third copy that drift apart (Rule 15).

What it does not cover: HTML assembled with ``.innerHTML =`` (a template that
calls ``t()`` inside is invisible to a text scan) and labels set through other
helpers. Those shapes were converted in the same change, but a guard over them
would have to re-implement the template grammar to stay honest, so it is out of
scope here. In app-core.js those two shapes held 175 of the 258 literals #2017
measured.

The allowlist is the honest part. It is empty: #2017 converted every literal it
found, and the last two (inside ``autoConfigureSettings()``) were converted by
#2016 when that branch merged. Every entry must name its reason, and a test
below fails when an entry stops being needed, so an exemption cannot be left
behind as dead weight once the code it excused is translated.
"""
import re
import unittest
from pathlib import Path

JS = Path(__file__).resolve().parent.parent / 'static' / 'js'
CORE = JS / 'app-core.js'
TRAINING = JS / 'app-training.js'
VOICELAB = JS / 'app-voicelab.js'
# Every file this guard covers. A file added here is scanned by every test
# below; that is the whole point of keeping the scanner parametrised.
SOURCES = {'app-core.js': CORE, 'app-training.js': TRAINING, 'app-voicelab.js': VOICELAB}

HELPERS = ('showToast', 'showActionError', 'getActionErrorMessage', 'confirmIfRemote')
TEXT_TARGETS = ('textContent', 'innerText')

ALLOWED = {
    # Empty by design: every user-visible literal in the scanned shapes goes
    # through t(). Add an entry only with the reason the English must stay raw.
}

PROSE = re.compile(r'[A-Za-z]{2,}')
TRANSLATED = re.compile(r'\bt\(')
INTERPOLATION = re.compile(r'\$\{[^}]*\}')
# A ternary arm handed straight to a message sink (#2019: `refused ? 'Dataset
# upload refused' : 'Upload error'`). The quote after the arm's '?' or ':'.
ARM = re.compile(r'[?:]\s*([\'"`])')
TAG = re.compile(r'<[^>]*>')
ENTITY = re.compile(r'&[a-zA-Z]{2,8};')
NEWLINE = chr(10)
QUOTES = "'" + '"' + '`'
REGEX_PREVIOUS = set('(,=:[!&|?{};+-*%~^<>')


def _mask_template(text, index, mask):
    """Mark a template literal, descending into each ${...} interpolation."""
    n = len(text)
    mask[index] = False
    index += 1
    while index < n:
        char = text[index]
        if char == '\\':
            mask[index] = False
            if index + 1 < n:
                mask[index + 1] = False
            index += 2
            continue
        if char == '`':
            mask[index] = False
            return index + 1
        if char == '$' and index + 1 < n and text[index + 1] == '{':
            mask[index] = False
            mask[index + 1] = False
            index = _mask_code(text, index + 2, mask, True)
            if index < n and text[index] == '}':
                mask[index] = False
                index += 1
            continue
        mask[index] = False
        index += 1
    return index


def _mask_code(text, index, mask, stop_at_brace):
    """Walk one code region, clearing every comment, string and regex literal.

    This is the whole reason the scanner is not four lines of regex: a missed
    desync (a nested backtick, a quote inside a regex class) silently drops
    every literal after it, which is exactly the Shape-of-error Rule 21 warns
    about. Returns the index of the closing brace when stop_at_brace is set.
    """
    n = len(text)
    depth = 0
    previous = ''
    while index < n:
        char = text[index]
        if char == '/' and index + 1 < n and text[index + 1] == '/':
            while index < n and text[index] != NEWLINE:
                mask[index] = False
                index += 1
            continue
        if char == '/' and index + 1 < n and text[index + 1] == '*':
            end = text.find('*/', index + 2)
            end = n if end < 0 else end + 2
            while index < end:
                if text[index] != NEWLINE:
                    mask[index] = False
                index += 1
            continue
        if char in "'" + '"':
            quote = char
            mask[index] = False
            index += 1
            while index < n:
                if text[index] == '\\':
                    mask[index] = False
                    if index + 1 < n:
                        mask[index + 1] = False
                    index += 2
                    continue
                mask[index] = False
                if text[index] == quote:
                    index += 1
                    break
                index += 1
            previous = 'x'
            continue
        if char == '`':
            index = _mask_template(text, index, mask)
            previous = 'x'
            continue
        if char == '/' and (previous == '' or previous in REGEX_PREVIOUS):
            mask[index] = True
            index += 1
            in_class = False
            while index < n:
                inner = text[index]
                if inner == '\\':
                    mask[index] = False
                    if index + 1 < n:
                        mask[index + 1] = False
                    index += 2
                    continue
                mask[index] = False
                if inner == '[':
                    in_class = True
                elif inner == ']':
                    in_class = False
                elif inner == '/' and not in_class:
                    index += 1
                    break
                elif inner == NEWLINE:
                    break
                index += 1
            previous = '/'
            continue
        if char in '([{':
            depth += 1
        elif char in ')]}':
            if char == '}' and stop_at_brace and depth == 0:
                return index
            depth -= 1
        if not char.isspace():
            previous = char
        index += 1
    return index


def code_mask(text):
    """True at every character that is real JS code (not comment or string)."""
    mask = [True] * len(text)
    _mask_code(text, 0, mask, False)
    return mask


def read_literal(text, index):
    """Read a JS string or template literal starting at index. Returns (raw, end)."""
    quote = text[index]
    position = index + 1
    chunks = []
    while position < len(text):
        char = text[position]
        if char == '\\':
            chunks.append(text[position:position + 2])
            position += 2
            continue
        if char == quote:
            return ''.join(chunks), position + 1
        chunks.append(char)
        position += 1
    return None, position


def visible_text(raw):
    """A literal's text with inline markup and entities removed."""
    return ENTITY.sub('', TAG.sub('', raw))


def has_prose(raw):
    """True when a literal carries words, not just a symbol or a value.

    An interpolation is a VALUE, not copy, so it is replaced by one non-word
    character before the prose test: `'${epoch}/${maxEpoch}'` is a progress
    ratio and has no words to translate, while `'${count} files'` and
    `'Reload ${name} first.'` still carry their own English and are reported.
    """
    text = visible_text(INTERPOLATION.sub('*', raw)).strip()
    if not text:
        return False
    if re.fullmatch(r'[a-z0-9_/#.-]+', text) and '..' not in text and not text.endswith('.'):
        return False
    return PROSE.search(text) is not None


def _translated_template(source, index, raw):
    """A template literal whose wording already comes from t(<key>, <English>)."""
    return source[index] == '`' and TRANSLATED.search(raw) is not None


# Helpers whose RECOVERY argument (the third, after the error object) is also
# shown to the user; the scan checks it as well as the first argument (#2017).
RECOVERY_HELPERS = ('showActionError', 'getActionErrorMessage')

# Every helper argument beyond the first that reaches the screen: name ->
# (argument index, label). copyToClipboard's subject renders as
# '<subject> copied to the clipboard.' (#2018).
EXTRA_SHOWN_ARGS = {name: (2, 'recovery') for name in RECOVERY_HELPERS}
EXTRA_SHOWN_ARGS['copyToClipboard'] = (1, 'subject')
EXTRA_SHOWN_ARGS['append'] = (1, 'option label')


def argument_starts(text, index):
    """Start offsets of each top-level argument of the call whose '(' ends at index."""
    starts = [index]
    depth = 0
    position = index
    while position < len(text):
        char = text[position]
        if char in QUOTES:
            _raw, position = read_literal(text, position)
            continue
        if char in '([{':
            depth += 1
        elif char in ')]}':
            if depth == 0:
                return starts
            depth -= 1
        elif char == ',' and depth == 0:
            starts.append(position + 1)
        position += 1
    return starts


def argument_end(text, index):
    """Offset of the ',', ';' or ')' that ends the expression at index.

    ';' matters for the .textContent assignments, which are statements rather
    than call arguments: stopping only at ')' let one assignment's scan run on
    into the next statement and read that statement's ternary as its own.
    """
    depth = 0
    position = index
    while position < len(text):
        char = text[position]
        if char in QUOTES:
            _raw, position = read_literal(text, position)
            continue
        if char in '([{':
            depth += 1
        elif char in ')]}':
            if depth == 0:
                return position
            depth -= 1
        elif char in ',;' and depth == 0:
            return position
        position += 1
    return position


def top_level_arms(text, start, end):
    """Quote offsets after a '?' or ':' at the argument's own nesting level.

    Only depth zero counts, so a translated call that builds the message still
    passes: inside ``t('k', 'v', {tone: flag ? 'Error' : 'Info'})`` the '?' sits
    one level in and its arms are values of the message, not the message.
    """
    depth = 0
    position = start
    while position < end:
        char = text[position]
        if char in QUOTES:
            _raw, position = read_literal(text, position)
            continue
        if char in '([{':
            depth += 1
        elif char in ')]}':
            depth -= 1
        elif char in '?:' and depth == 0:
            arm = ARM.match(text, position)
            if arm is not None:
                yield arm.start(1)
                # Step over the whole arm literal, not just its opening quote:
                # resuming inside it would read the closing quote as an opener
                # and swallow the ':' that introduces the other arm.
                _raw, position = read_literal(text, arm.start(1))
                continue
        position += 1


def arm_findings(source, start, site):
    """Bare English in the top-level arms of a message argument."""
    index = start
    while index < len(source) and source[index].isspace():
        index += 1
    if index >= len(source) or source[index] in QUOTES:
        return []
    findings = []
    for quote in top_level_arms(source, index, argument_end(source, index)):
        raw, _end = read_literal(source, quote)
        if raw is not None and has_prose(raw) and not _translated_template(source, quote, raw):
            findings.append((line_of(source, quote), site + ' arm', raw))
    return findings


def line_of(text, index):
    return text.count(NEWLINE, 0, index) + 1


def scan(source):
    """Every (line, site, literal) in source that shows bare English text."""
    mask = code_mask(source)
    findings = []
    for name in HELPERS:
        for match in re.finditer(r'(?<![\w.])' + name + r'\s*\(', source):
            if not mask[match.start()]:
                continue
            index = match.end()
            while index < len(source) and source[index].isspace():
                index += 1
            if index >= len(source) or source[index] not in QUOTES:
                continue
            raw, _end = read_literal(source, index)
            if raw is not None and has_prose(raw) and not _translated_template(source, index, raw):
                findings.append((line_of(source, match.start()), name, raw))
    for name, (position, label) in EXTRA_SHOWN_ARGS.items():
        for match in re.finditer(r'(?<![\w.])' + name + r'\s*\(', source):
            if not mask[match.start()]:
                continue
            starts = argument_starts(source, match.end())
            if len(starts) <= position:
                continue
            index = starts[position]
            while index < len(source) and source[index].isspace():
                index += 1
            if index >= len(source) or source[index] not in QUOTES:
                continue
            raw, _end = read_literal(source, index)
            if raw is not None and has_prose(raw) and not _translated_template(source, index, raw):
                findings.append((line_of(source, match.start()), name + ' ' + label, raw))
    # A message argument that is not itself a literal can still hold one: the
    # ternary `refused ? 'Dataset upload refused' : 'Upload error'` was exactly
    # that shape in app-training.js (#2019), and the first-token check above
    # would have passed it. Both arms are checked.
    for name in HELPERS:
        for match in re.finditer(r'(?<![\w.])' + name + r'\s*\(', source):
            if not mask[match.start()]:
                continue
            starts = argument_starts(source, match.end())
            if starts:
                findings.extend(arm_findings(source, starts[0], name))
    for name, (position, label) in EXTRA_SHOWN_ARGS.items():
        for match in re.finditer(r'(?<![\w.])' + name + r'\s*\(', source):
            if not mask[match.start()]:
                continue
            starts = argument_starts(source, match.end())
            if len(starts) > position:
                findings.extend(arm_findings(source, starts[position], name + ' ' + label))
    for target in TEXT_TARGETS:
        for match in re.finditer(r'\.\s*' + target + r'\s*=(?!=)\s*', source):
            if not mask[match.start()]:
                continue
            index = match.end()
            findings.extend(arm_findings(source, index, '.' + target))
            if index >= len(source) or source[index] not in QUOTES:
                continue
            raw, _end = read_literal(source, index)
            if raw is not None and has_prose(raw) and not _translated_template(source, index, raw):
                findings.append((line_of(source, match.start()), '.' + target, raw))
    return sorted(set(findings))


def source_of(path):
    return path.read_text(encoding='utf-8')


class ScannerFixtureTests(unittest.TestCase):
    """Rule 21: the scanner is checked on sources whose answer is known."""

    def test_a_bare_literal_in_each_helper_is_reported(self):
        source = ("showToast('Saved the thing.');\n"
                  "showActionError('Hardware detection failed', e, 'Recovery text.');\n"
                  "getActionErrorMessage('Could not save', e, 'Recovery.');\n"
                  "confirmIfRemote('Send this book?', 'It costs money.');\n")
        found = [(site, raw) for _line, site, raw in scan(source)]
        self.assertIn(('showToast', 'Saved the thing.'), found)
        self.assertIn(('showActionError', 'Hardware detection failed'), found)
        self.assertIn(('getActionErrorMessage', 'Could not save'), found)
        self.assertIn(('confirmIfRemote', 'Send this book?'), found)
        self.assertIn(('showActionError recovery', 'Recovery text.'), found)
        self.assertIn(('getActionErrorMessage recovery', 'Recovery.'), found)
        self.assertEqual(6, len(found))

    def test_a_bare_clipboard_subject_is_reported(self):
        source = ("copyToClipboard(text, 'Persona prompt');\n"
                  "copyToClipboard(text, t('core.copy.subject-prompt', 'Prompt'));\n"
                  "copyToClipboard(text);\n")
        found = [(site, raw) for _line, site, raw in scan(source)]
        self.assertEqual([('copyToClipboard subject', 'Persona prompt')], found)

    def test_a_bare_option_append_label_is_reported(self):
        source = ("append('', '-- None --');\n"
                  "append('', '-- No speaker selected --');\n"
                  "append(current, current === self ? `${current} (invalid self-alias)` : `${current} (custom)`);\n"
                  "append(name, t('voice.card.alias-none', '-- None --'));\n"
                  "formData.append('file', file);\n"
                  "params.append('chapters', 'value');\n")
        found = [(site, raw) for _line, site, raw in scan(source)]
        self.assertIn(('append option label', '-- None --'), found)
        self.assertIn(('append option label', '-- No speaker selected --'), found)
        self.assertIn(('append option label arm', '${current} (invalid self-alias)'), found)
        self.assertIn(('append option label arm', '${current} (custom)'), found)
        self.assertEqual(4, len(found))

    def test_a_bare_recovery_argument_is_reported_even_when_the_action_is_translated(self):
        source = ("showActionError(t('core.save.failed', 'Could not save'), err, 'Try again later.');\n"
                  "getActionErrorMessage(t('core.load.failed', 'Could not load'), err, `Reload ${name} first.`);\n"
                  "showActionError(t('a', 'A'), fn(x, y), t('b', 'Translated recovery.'));\n"
                  "showActionError(t('a', 'A'), err);\n")
        found = [(site, raw) for _line, site, raw in scan(source)]
        self.assertEqual([('showActionError recovery', 'Try again later.'),
                          ('getActionErrorMessage recovery', 'Reload ${name} first.')], found)

    def test_translated_and_passed_through_text_is_not_reported(self):
        source = ("showToast(t('core.saved', 'Saved the thing.'));\n"
                  "showActionError(getActionErrorMessage(t('k', 'Could not save'), e, t('k2', 'Try again.')));\n"
                  "showToast(error.message);\n"
                  "confirmIfRemote(t('core.remote.title', 'Send this book?'));\n"
                  "showToast(`<b>${t('k', 'Reused existing copy')}</b>`);\n")
        self.assertEqual([], scan(source))

    def test_an_untranslated_template_with_interpolation_is_reported(self):
        found = scan("showToast(`Reused existing copy: ${file}`);\n")
        self.assertEqual(['Reused existing copy: ${file}'], [raw for _line, _site, raw in found])

    def test_a_text_content_assignment_is_reported(self):
        found = scan("el.textContent = 'Loaded: file.txt';\n")
        self.assertEqual(['.textContent'], [site for _line, site, _raw in found])
        self.assertEqual([], scan("el.textContent = t('setup.config.loaded', 'Loaded: {file}', {file});\n"))
        self.assertEqual([], scan("el.textContent = '';\n"))
        self.assertEqual([], scan("el.textContent = String(count);\n"))

    def test_html_markup_alone_is_not_prose_but_a_label_beside_it_is(self):
        self.assertEqual([], scan("el.textContent = '<i class=\"fas fa-check\"></i>';\n"))
        found = scan("el.textContent = '<i class=\"fas fa-magic\"></i>Auto-Configure';\n")
        self.assertEqual(['<i class="fas fa-magic"></i>Auto-Configure'],
                         [raw for _line, _site, raw in found])

    def test_comments_and_nested_templates_do_not_desync_the_scan(self):
        source = ("// showToast('only in a comment');\n"
                  "const note = \"showToast('only in a string')\";\n"
                  "const row = `<a class=\"${flag ? 'b' : `c-${d}`}\">${t('k', 'Label')}</a>`;\n"
                  "showToast('Real literal after the nested template.');\n")
        found = [raw for _line, _site, raw in scan(source)]
        self.assertEqual(['Real literal after the nested template.'], found)

    def test_both_arms_of_a_literal_ternary_are_reported(self):
        found = [(site, raw) for _line, site, raw in scan(
            "showActionError(refused ? 'Dataset upload refused' : 'Upload error', e, recovery());\n")]
        self.assertEqual([('showActionError arm', 'Dataset upload refused'),
                          ('showActionError arm', 'Upload error')], found)
        self.assertEqual([], scan(
            "showActionError(refused ? t('up.refused', 'Dataset upload refused') "
            ": t('up.error', 'Upload error'), e, recovery());\n"))

    def test_a_ternary_arm_inside_a_translated_message_is_a_value(self):
        self.assertEqual([], scan(
            "showToast(t('k.tone', 'Saved {tone}.', {tone: failed ? 'Error' : 'Info'}));\n"))

    def test_an_interpolation_is_a_value_not_prose(self):
        self.assertEqual([], scan("progress.innerText = `${epoch}/${maxEpoch}`;\n"))
        self.assertEqual(['${count} files'], [raw for _line, _site, raw in scan(
            "progress.innerText = `${count} files`;\n")])


class SourceLiteralTests(unittest.TestCase):
    def test_the_scanned_files_show_no_bare_english_messages(self):
        for name, path in SOURCES.items():
            with self.subTest(file=name):
                findings = scan(source_of(path))
                unexplained = [row for row in findings if row[2] not in ALLOWED]
                self.assertEqual([], unexplained,
                                 name + ' shows raw English instead of t(<key>, <English>): '
                                 + repr(unexplained[:20]))

    def test_the_guard_actually_reads_app_training_js(self):
        """#2019: a converted training site put back must fail app-training.js's scan."""
        source = source_of(TRAINING)
        keyed = "t('training.train.cancel-failed', 'Failed to cancel training')"
        self.assertIn(keyed, source)
        self.assertEqual([('showActionError', 'Failed to cancel training')],
                         [(site, raw) for _line, site, raw in
                          scan(source.replace(keyed, "'Failed to cancel training'"))])

    def test_every_allowlist_entry_is_still_needed_and_says_why(self):
        findings = set()
        for path in SOURCES.values():
            findings |= {raw for _line, _site, raw in scan(source_of(path))}
        for literal, reason in ALLOWED.items():
            with self.subTest(literal=literal):
                self.assertTrue(reason.strip(), 'an allowlist entry must state its reason')
                self.assertIn(literal, findings,
                              'this allowlist entry is no longer needed; delete it')

    def test_dropdown_option_templates_and_setup_prompt_help_have_no_bare_english(self):
        """#3424: Setup prompt help and dropdown option templates must stay localized."""
        html = (JS.parent / 'index.html').read_text(encoding='utf-8')
        match = re.search(r'<div class="form-text"><span data-i18n="setup\.prompts\.user-prompt\.help">.*?</div>', html)
        self.assertIsNotNone(match, 'setup.prompts.user-prompt.help block not found')
        bare = re.sub(r'<span\b[^>]*\bdata-i18n="[^"]+"[^>]*>.*?</span>', '', match.group(0))
        bare = re.sub(r'<code>.*?</code>', '', bare)
        bare = re.sub(r'<[^>]+>', '', bare).strip()
        self.assertEqual('', bare, 'untranslated text remains in setup.prompts.user-prompt.help: ' + repr(bare))
        core = source_of(CORE)
        for label in ('(invalid self-alias)', '-- No speaker selected --', '(custom)'):
            start = core.index('function renderInitialAliasOptions(')
            end = core.index('function onVoiceRosterInteraction(', start)
            block = core[start:end]
            for line in block.splitlines():
                if label in line and 't(' not in line:
                    self.fail('untranslated dropdown label in voice roster helper: ' + line.strip())
        speaker_start = core.index('function buildSpeakerSelect(')
        speaker_end = core.index('function buildHtmlChoice(', speaker_start)
        for line in core[speaker_start:speaker_end].splitlines():
            if ('(custom)' in line or '-- No speaker selected --' in line) and 't(' not in line:
                self.fail('untranslated dropdown label in buildSpeakerSelect: ' + line.strip())
        self.assertNotIn("saved.value + ' (custom)'", core)


if __name__ == '__main__':
    unittest.main()
