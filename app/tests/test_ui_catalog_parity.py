"""Every translated UI catalog must carry exactly the source's keys and meaning.

The English text lives in index.html, literal t() calls and keyed server contracts; ui.en.json is
harvested from that source by tools/i18n/extract_ui_catalog.py. These tests are
the gate between the two: key set equality in both directions, placeholder and
protected-token parity, no untranslated copy, the safety review rule, and the
catalog file itself matching a fresh harvest.

Rule 21 is the reason half of this file exists: every rule the real catalogs are
checked against is also run against a deliberately broken fixture that the
checker MUST reject. A checker that silently stopped discriminating would
otherwise pass the real catalogs forever.
"""
import importlib.util
import json
from pathlib import Path
import re
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent.parent
I18N = Path(__file__).resolve().parent.parent / 'static' / 'i18n'
ENGLISH_PATH = I18N / 'ui.en.json'
LOCALES = ('zh-CN', 'ja', 'es-419')

KEY = re.compile(r'^[a-z][a-z0-9_-]*(\.[a-z0-9_-]+)+$')
PLACEHOLDER = re.compile(r'\{[a-zA-Z][a-zA-Z0-9_]*\}')
PROTECTED = {
    'backticked identifier': re.compile(r'`[^`\n]+`'),
    'API path': re.compile(r'/api/[^\s";)]+'),
    'environment name': re.compile(r'\benv:[A-Za-z_][A-Za-z0-9_]*'),
    # A dot after one standalone letter is an abbreviation (e.g., i.e.), not
    # an extension: forcing it to match made translations keep English 'e.g.'.
    'file extension': re.compile(r'(?<!\b[A-Za-z])\.[A-Za-z0-9]{1,5}\b'),
}
# Terms this UI keeps in English by design; a value equal to its English source
# is allowed only when the whole value is one of these. A help `*.source` value
# names a repository artifact, PR or RECIPES.md section, which the glossary
# forbids translating, so those are exempt in validate().
KEEP_ENGLISH = frozenset({'GPU', 'LoRA', 'M4B', 'WAV', 'MP3', 'API', 'Alexandria',
                          'Whisper', 'CUDA', 'ROCm', 'Qwen3-TTS', 'Editor', 'LLM',
                          'Audio',
                          # Protocol and table abbreviations, and two Spanish words
                          # that are spelled exactly as the English source
                          # ("Error", "manual"): real words, not untranslated stubs.
                          'HTTP', 'Error', 'manual', 'Apple MLX',
                          # Format-only message VALUES (placeholders and
                          # punctuation), so a Spanish rendering is necessarily
                          # the same string. Listed so "identical to English"
                          # keeps meaning "an untranslated stub", not "a template
                          # with no words to translate".
                          '{label} ({count})', '{speaker}{uid}: {text}',
                          '{name}: {voice}{style}', '{uid}: {assignments}',
                          '{speaker} · {type}', '{verdict}: {reason}',
                          '{label}: {reason}', '{first}; {rest}',
                          # #2061 keyboard glyphs name the same physical keys in
                          # every locale, so they are format, not untranslated copy.
                          '↑ ↓', 'R', 'E'})
STATIC = Path(__file__).resolve().parent.parent / 'static'
TAG = re.compile(r'</?([a-z]+)[^>]*>')


def html_keys():
    """The keys allowed to carry inline markup, read from the markup itself.

    Design section 3.3 caps this list at ten and gives it one purpose: keep a
    <strong>/<code>/<em> span that a translator must not drop. Reading the list
    from the source means adding a key there is a reviewable, one-line change.
    """
    keys = set()
    for page in ('index.html', 'readalong-player.html'):
        path = STATIC / page
        if path.exists():
            keys.update(re.findall(r'data-i18n-html="([^"]+)"', path.read_text(encoding='utf-8')))
    return frozenset(keys)


HTML_KEYS = html_keys()


def load(locale):
    return json.loads((I18N / f'ui.{locale}.json').read_text(encoding='utf-8'))


def messages_of(payload):
    return {key: value for key, value in payload.items() if key != '_meta'}


def validate(payload, english, locale):
    """Return every reason this catalog must not ship. Empty list means valid."""
    errors = []
    meta = payload.get('_meta')
    if not isinstance(meta, dict):
        return [f'{locale}: missing _meta']
    if meta.get('locale') != locale:
        errors.append(f'{locale}: _meta.locale is {meta.get("locale")!r}')
    status = meta.get('review_status')
    if not isinstance(status, dict):
        errors.append(f'{locale}: _meta.review_status is not an object')
        status = {}
    if status.get('all') not in {'human-reviewed', 'machine-draft'}:
        errors.append(f'{locale}: _meta.review_status.all must say whether the locale is reviewed')
    messages = messages_of(payload)
    for key in sorted(set(messages) - set(english)):
        errors.append(f'{locale}: {key} does not exist in the English source')
    for key in sorted(set(english) - set(messages)):
        errors.append(f'{locale}: {key} is missing')
    for key in sorted(set(messages) & set(english)):
        value, source = messages[key], english[key]
        if not KEY.match(key):
            errors.append(f'{locale}: {key} is not a dotted lowercase key')
        if not isinstance(value, str):
            errors.append(f'{locale}: {key} is not a string')
            continue
        if not value.strip() or value != value.strip():
            errors.append(f'{locale}: {key} is empty or padded with whitespace')
        if '${' in value:
            errors.append(f'{locale}: {key} contains template interpolation')
        # Literal bracket examples in plain text must stay exact. They do not
        # authorize markup or add any key to the innerHTML allowlist.
        example = {'setup.strategy.tp-bracket-role-angle.label': '< >',
                   'help.field.tp-bracket-roles.what': '<…>'}.get(key)
        if example and value.count(example) != 1:
            errors.append(f'{locale}: {key} changed its bracket example')
        if '<' in (value.replace(example, '') if example else value) and key not in HTML_KEYS:
            errors.append(f'{locale}: {key} contains markup outside the HTML allowlist')
        if key in HTML_KEYS and sorted(TAG.findall(value)) != sorted(TAG.findall(source)):
            errors.append(f'{locale}: {key} changed the inline markup tags')
        if sorted(PLACEHOLDER.findall(value)) != sorted(PLACEHOLDER.findall(source)):
            errors.append(f'{locale}: {key} placeholder set differs from English')
        for label, pattern in PROTECTED.items():
            if sorted(pattern.findall(value)) != sorted(pattern.findall(source)):
                errors.append(f'{locale}: {key} changed a protected {label}')
        if value == source and not key.endswith('.source') and value.strip(' .:') not in KEEP_ENGLISH:
            errors.append(f'{locale}: {key} is untranslated English')
        if key.endswith('.one') and locale in {'zh-CN', 'ja'}:
            counterpart = messages.get(key[:-4] + '.many')
            if counterpart is not None and value != counterpart:
                errors.append(f'{locale}: {key} must equal its .many text (no plural inflection)')
        if locale == 'zh-CN' and ('「' in value or '」' in value):
            errors.append(f'{locale}: {key} uses corner quotes instead of “”')
    safety = [key for key in messages if key.startswith('safety.')]
    if safety and status.get('safety') != 'human-reviewed' and status.get('all') == 'human-reviewed':
        errors.append(f'{locale}: safety text is unreviewed but the locale is offered as reviewed')
    return errors


def catalog(locale, messages, all_status='machine-draft', safety_status='not-reviewed'):
    payload = {'_meta': {'locale': locale, 'generated_from': 'fixture', 'reviewers': [],
                         'review_status': {'all': all_status, 'safety': safety_status}}}
    payload.update(messages)
    return payload


ENGLISH_FIXTURE = {
    'setup.finder.label': 'Find a setting',
    'setup.finder.one': '{count} matching setting.',
    'setup.finder.many': '{count} matching settings.',
    'setup.finder.opened': 'Showing the original setting. Save Configuration to apply any edits.',
    'safety.delete_take': 'Delete {count} takes? This cannot be undone. See `TAKE_HISTORY.md`.',
}
ZH_FIXTURE = {
    'setup.finder.label': '查找设置',
    'setup.finder.one': '匹配到 {count} 项设置。',
    'setup.finder.many': '匹配到 {count} 项设置。',
    'setup.finder.opened': '已定位到原始设置。如需应用修改，请点击 Save Configuration。',
    'safety.delete_take': '删除 {count} 条录音？此操作无法撤销。见 `TAKE_HISTORY.md`。',
}


class CheckerFixtureTests(unittest.TestCase):
    """Rule 21: the checker is checked on cases whose answer is known."""

    def assertRejected(self, payload, english, locale, needle):
        errors = validate(payload, english, locale)
        self.assertTrue(errors, 'the checker accepted a deliberately broken catalog')
        self.assertTrue(any(needle in error for error in errors), errors)

    def test_a_valid_fixture_is_accepted_so_the_rejections_mean_something(self):
        self.assertEqual([], validate(catalog('zh-CN', ZH_FIXTURE, safety_status='human-reviewed'),
                                      ENGLISH_FIXTURE, 'zh-CN'))

    def test_a_missing_key_is_rejected(self):
        broken = dict(ZH_FIXTURE)
        broken.pop('setup.finder.label')
        self.assertRejected(catalog('zh-CN', broken), ENGLISH_FIXTURE, 'zh-CN', 'is missing')

    def test_an_extra_key_is_rejected(self):
        broken = dict(ZH_FIXTURE, **{'setup.finder.future': '未来'})
        self.assertRejected(catalog('zh-CN', broken), ENGLISH_FIXTURE, 'zh-CN', 'does not exist')

    def test_a_dropped_placeholder_is_rejected(self):
        broken = dict(ZH_FIXTURE, **{'setup.finder.one': '匹配到某项设置。'})
        self.assertRejected(catalog('zh-CN', broken), ENGLISH_FIXTURE, 'zh-CN', 'placeholder set differs')

    def test_an_added_placeholder_is_rejected(self):
        broken = dict(ZH_FIXTURE, **{'setup.finder.one': '匹配到 {count} 项设置（共 {total} 项）。'})
        self.assertRejected(catalog('zh-CN', broken), ENGLISH_FIXTURE, 'zh-CN', 'placeholder set differs')

    def test_an_english_copy_is_rejected(self):
        broken = dict(ZH_FIXTURE, **{'setup.finder.label': 'Find a setting'})
        self.assertRejected(catalog('zh-CN', broken), ENGLISH_FIXTURE, 'zh-CN', 'untranslated English')

    def test_a_help_source_may_stay_english_but_a_message_may_not(self):
        source = dict(ENGLISH_FIXTURE, **{'help.field.x.source': 'RECIPES.md → Prompt',
                                          'help.field.x.what': 'Explain it.'})
        payload = dict(ZH_FIXTURE, **{'help.field.x.source': 'RECIPES.md → Prompt',
                                      'help.field.x.what': '解释它。'})
        self.assertEqual([], validate(catalog('zh-CN', payload), source, 'zh-CN'))
        payload['help.field.x.what'] = 'Explain it.'
        self.assertRejected(catalog('zh-CN', payload), source, 'zh-CN', 'untranslated English')

    def test_markup_in_a_plain_text_value_is_rejected(self):
        broken = dict(ZH_FIXTURE, **{'setup.finder.label': '<b>查找设置</b>'})
        self.assertRejected(catalog('zh-CN', broken), ENGLISH_FIXTURE, 'zh-CN', 'contains markup')

    def test_literal_angle_examples_never_allow_tags(self):
        for key, example in (('setup.strategy.tp-bracket-role-angle.label', '< >'),
                             ('help.field.tp-bracket-roles.what', '<…>')):
            source = {key: 'Angle ' + example}
            good = {key: '尖括号 ' + example}
            self.assertEqual([], validate(catalog('zh-CN', good), source, 'zh-CN'))
            for broken in ('<b>尖括号</b>' + example, '<i>尖括号</i>'):
                self.assertRejected(catalog('zh-CN', {key: broken}), source, 'zh-CN', 'contains markup')

    def test_an_html_key_must_keep_its_tags(self):
        key = 'setup.strategy.tp-segmentation.help'
        self.assertIn(key, HTML_KEYS)
        source = {key: '<strong>Quote marks first</strong> uses <code>x</code>.'}
        good = {key: '<strong>引号优先</strong> 使用 <code>x</code>。'}
        self.assertEqual([], validate(catalog('zh-CN', good), source, 'zh-CN'))
        dropped = {key: '<strong>引号优先</strong> 使用 x。'}
        self.assertRejected(catalog('zh-CN', dropped), source, 'zh-CN', 'changed the inline markup tags')
        swapped = {key: '<b>引号优先</b> 使用 <code>x</code>。'}
        self.assertRejected(catalog('zh-CN', swapped), source, 'zh-CN', 'changed the inline markup tags')

    def test_a_key_with_uppercase_or_spaces_is_rejected(self):
        source = dict(ENGLISH_FIXTURE, **{'help.field.Bad Key.what': 'English'})
        broken = dict(ZH_FIXTURE, **{'help.field.Bad Key.what': '中文'})
        self.assertRejected(catalog('zh-CN', broken), source, 'zh-CN', 'not a dotted lowercase key')

    def test_chinese_plural_forms_that_differ_are_rejected(self):
        broken = dict(ZH_FIXTURE, **{'setup.finder.many': '匹配到 {count} 项设置们。'})
        self.assertRejected(catalog('zh-CN', broken), ENGLISH_FIXTURE, 'zh-CN', 'must equal its .many')

    def test_chinese_corner_quotes_are_rejected(self):
        for mark in ('「', '」'):
            with self.subTest(mark=mark):
                broken = dict(ZH_FIXTURE, **{'setup.finder.label': f'查找{mark}设置'})
                self.assertRejected(catalog('zh-CN', broken), ENGLISH_FIXTURE, 'zh-CN', 'corner quotes')

    def test_empty_padded_and_interpolated_values_are_rejected(self):
        for value, needle in (('  ', 'empty or padded'), (' 查找设置', 'empty or padded'),
                              ('匹配 ${count}', 'template interpolation')):
            with self.subTest(value=value):
                broken = dict(ZH_FIXTURE, **{'setup.finder.label': value})
                self.assertRejected(catalog('zh-CN', broken), ENGLISH_FIXTURE, 'zh-CN', needle)

    def test_a_translated_protected_token_is_rejected(self):
        broken = dict(ZH_FIXTURE, **{'safety.delete_take':
                                     '删除 {count} 条录音？此操作无法撤销。见 `录音历史.md`。'})
        self.assertRejected(catalog('zh-CN', broken, safety_status='human-reviewed'),
                            ENGLISH_FIXTURE, 'zh-CN', 'protected backticked identifier')

    def test_a_translated_api_path_is_rejected(self):
        source = dict(ENGLISH_FIXTURE, **{'error.preview': 'Call /api/config/preview again.'})
        broken = dict(ZH_FIXTURE, **{'error.preview': '请再次调用 /api/config/预览。'})
        self.assertRejected(catalog('zh-CN', broken), source, 'zh-CN', 'protected API path')

    def test_unreviewed_safety_text_in_a_reviewed_locale_is_rejected(self):
        self.assertRejected(catalog('zh-CN', ZH_FIXTURE, all_status='human-reviewed',
                                    safety_status='not-reviewed'),
                            ENGLISH_FIXTURE, 'zh-CN', 'safety text is unreviewed')

    def test_unreviewed_safety_text_in_a_draft_locale_is_allowed_but_visible(self):
        payload = catalog('zh-CN', ZH_FIXTURE)
        self.assertEqual([], validate(payload, ENGLISH_FIXTURE, 'zh-CN'))
        self.assertNotEqual(payload['_meta']['review_status']['all'], 'human-reviewed')

    def test_a_wrong_or_missing_review_status_is_rejected(self):
        payload = catalog('zh-CN', ZH_FIXTURE)
        payload['_meta']['review_status']['all'] = 'probably-fine'
        self.assertRejected(payload, ENGLISH_FIXTURE, 'zh-CN', 'review_status.all')
        payload = catalog('zh-CN', ZH_FIXTURE)
        payload['_meta']['locale'] = 'zh-TW'
        self.assertRejected(payload, ENGLISH_FIXTURE, 'zh-CN', '_meta.locale')


class CapabilityCatalogHarvestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location(
            'extract_ui_catalog', ROOT / 'tools' / 'i18n' / 'extract_ui_catalog.py')
        cls.extractor = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.extractor)

    def test_voice_storage_harvest_follows_the_book_fault(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'voice_storage.py'
            path.write_text('raise AppError(fault.status_code, fault.detail, key=fault.key)')
            (path.parent / 'book_state_transaction.py').write_text(
                "BOOK_STATE_BUSY_DETAIL = 'Synthetic retry.'\nBOOK_STATE_BUSY_KEY = 'test.book.retry'\n"
                "EXPORT_RECORD_DETAIL = 'Synthetic {files}.'\nEXPORT_RECORD_KEY = 'test.book.record'\n"
                "EXPORT_WAITING_DETAIL = 'Waiting {files}.'\nEXPORT_WAITING_KEY = 'test.book.waiting'")
            messages = {}
            self.extractor.harvest_server(path, messages)
            self.assertEqual({'test.book.retry': 'Synthetic retry.', 'test.book.record': 'Synthetic {files}.',
                              'test.book.waiting': 'Waiting {files}.'},
                             messages)

    def test_changed_server_text_is_harvested_without_a_javascript_copy(self):
        descriptor = {'description_key': 'test.server.description', 'description': 'Updated backend description.',
                      'language_note_key': 'test.server.note', 'language_note': 'Updated language note.'}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'tts_capabilities.py'
            path.write_text('_BACKENDS = ' + repr({'external': descriptor}), encoding='utf-8')
            messages = {}
            self.extractor.harvest_tts_capabilities(path, messages)
        self.assertEqual({'test.server.description': descriptor['description'],
                          'test.server.note': descriptor['language_note']}, messages)

    def test_incomplete_or_dynamic_server_messages_are_rejected(self):
        descriptor = {'description_key': 'test.server.description', 'description': 'Description.',
                      'language_note_key': 'test.server.note', 'language_note': 'Language note.'}
        sources = ['_BACKENDS = build_backends()', '_BACKENDS = {}']
        for field in descriptor:
            broken = dict(descriptor)
            broken[field] = ''
            sources.append('_BACKENDS = ' + repr({'external': broken}))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'tts_capabilities.py'
            for source in sources:
                with self.subTest(source=source):
                    path.write_text(source, encoding='utf-8')
                    with self.assertRaises(self.extractor.HarvestError):
                        self.extractor.harvest_tts_capabilities(path, {})

    def test_only_exact_server_capability_pairs_allow_dynamic_translation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'app-tts-capabilities.js'
            path.write_text("t(capability.description_key, capability.description);"
                            "t(capability.language_note_key, capability.language_note);"
                            "t('test.literal', 'Literal English');", encoding='utf-8')
            messages = {}
            self.extractor.harvest_js(path, messages)
            self.assertEqual({'test.literal': 'Literal English'}, messages)
            for source in ('t(capability.description_key, capability.language_note);',
                           't(arbitrary.key, arbitrary.text);'):
                with self.subTest(source=source):
                    path.write_text(source, encoding='utf-8')
                    with self.assertRaises(self.extractor.HarvestError):
                        self.extractor.harvest_js(path, {})
            path = Path(directory) / 'another-renderer.js'
            path.write_text('t(capability.description_key, capability.description);', encoding='utf-8')
            with self.assertRaises(self.extractor.HarvestError):
                self.extractor.harvest_js(path, {})

    def test_empty_whitespace_and_boolean_i18n_attributes_are_rejected(self):
        # #3558 (Rule 8): empty, whitespace-only, or boolean data-i18n / data-i18n-html must fail loud with file and line.
        cases = (
            'line1\n<div data-i18n="">Example</div>',
            'line1\n<div data-i18n="   ">Example</div>',
            'line1\n<div data-i18n>Example</div>',
            'line1\n<div data-i18n-html="">Example</div>',
            'line1\n<div data-i18n-html="  \t ">Example</div>',
            'line1\n<div data-i18n-html>Example</div>',
            'line1\n<div data-i18n="" data-i18n="valid.key">Example</div>',
        )
        for markup in cases:
            with self.subTest(markup=markup):
                parser = self.extractor.MarkupHarvester('app/static/index.html', markup)
                with self.assertRaisesRegex(self.extractor.HarvestError, r'app/static/index\.html:2:.*data-i18n'):
                    parser.feed(markup)

    def test_valid_i18n_and_i18n_html_attributes_are_harvested(self):
        markup = (
            '<div data-i18n="valid.text">Hello world</div>'
            '<p data-i18n-html="valid.html">Read <strong>this</strong>.</p>'
        )
        parser = self.extractor.MarkupHarvester('app/static/index.html', markup)
        parser.feed(markup)
        self.assertEqual(
            {'valid.text': 'Hello world', 'valid.html': 'Read <strong>this</strong>.'},
            parser.messages,
        )


class RealCatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.english = messages_of(json.loads(ENGLISH_PATH.read_text(encoding='utf-8')))
        cls.catalogs = {locale: load(locale) for locale in LOCALES}

    def test_japanese_help_keeps_the_four_examples_together(self):
        self.assertIn('[…]、<…>、《…》、【…】', self.catalogs['ja']['help.field.tp-bracket-roles.what'])

    def test_zh_cn_persona_reference_help_and_label_use_the_same_term(self):
        messages = self.catalogs['zh-CN']
        self.assertIn('人设', messages['setup.prompts.persona-reference-chars.label'])
        self.assertIn('人设', messages['help.field.persona-reference-chars.what'])

    def test_zh_cn_catalog_has_no_corner_quotes(self):
        raw = (I18N / 'ui.zh-CN.json').read_text(encoding='utf-8')
        self.assertNotIn('「', raw)
        self.assertNotIn('」', raw)

    def test_the_english_catalog_matches_a_fresh_harvest_of_the_source(self):
        spec = importlib.util.spec_from_file_location(
            'extract_ui_catalog', ROOT / 'tools' / 'i18n' / 'extract_ui_catalog.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertEqual(module.render(module.harvest(ROOT)), ENGLISH_PATH.read_text(encoding='utf-8'),
                         'ui.en.json is stale; run: python tools/i18n/extract_ui_catalog.py')

    def test_every_locale_carries_exactly_the_english_key_set(self):
        for locale, payload in self.catalogs.items():
            with self.subTest(locale=locale):
                self.assertEqual(set(self.english), set(messages_of(payload)))

    def test_every_real_catalog_passes_every_rule(self):
        for locale, payload in self.catalogs.items():
            with self.subTest(locale=locale):
                self.assertEqual([], validate(payload, self.english, locale))

    def test_the_auto_configure_flow_keys_are_used_and_translated(self):
        """#2016: the Setup header button and its status text are keyed everywhere."""
        keys = ('setup.header.auto-configure', 'setup.auto-config.detecting',
                'setup.auto-config.settings-changed', 'setup.auto-config.suggested',
                'setup.auto-config.suggested-external', 'setup.auto-config.failed',
                'setup.auto-config.failed-recovery')
        from tests.frontend_source import read_core_source
        core = read_core_source(STATIC)
        for key in keys:
            with self.subTest(key=key):
                self.assertIn(f"'{key}'", core, 'the Auto-Configure flow must use this key')
                self.assertIn(key, self.english)
                for locale, payload in self.catalogs.items():
                    messages = messages_of(payload)
                    self.assertIn(key, messages, f'{locale} is missing {key}')
                    self.assertNotEqual(self.english[key], messages[key],
                                        f'{locale} left {key} untranslated')

    def test_the_cast_changed_recovery_keys_are_used_and_translated(self):
        """A fenced run's Start Over explanation is keyed in every locale."""
        keys = ('script.recovery.cast-changed-title',
                'script.recovery.cast-changed-detail',
                'script.recovery.cast-changed-guidance',
                'script.recovery.cast-changed-start-over')
        from tests.frontend_source import read_core_source
        core = read_core_source(STATIC)
        for key in keys:
            with self.subTest(key=key):
                self.assertIn(f"'{key}'", core, 'the fenced recovery panel must use this key')
                self.assertIn(key, self.english)
                for locale, payload in self.catalogs.items():
                    messages = messages_of(payload)
                    self.assertIn(key, messages, f'{locale} is missing {key}')
                    self.assertNotEqual(self.english[key], messages[key],
                                        f'{locale} left {key} untranslated')

    def test_no_locale_claims_a_review_it_does_not_have(self):
        for locale, payload in self.catalogs.items():
            with self.subTest(locale=locale):
                self.assertEqual('machine-draft', payload['_meta']['review_status']['all'])
                self.assertEqual([], payload['_meta']['reviewers'])

    def test_the_catalogs_are_utf8_json_without_a_bom(self):
        for locale in LOCALES:
            with self.subTest(locale=locale):
                raw = (I18N / f'ui.{locale}.json').read_bytes()
                self.assertFalse(raw.startswith(b'\xef\xbb\xbf'))
                self.assertIn('"locale": "' + locale + '"', raw.decode('utf-8'))

    def test_the_html_allowlist_is_small_and_named(self):
        """Design section 3.3: at most ten keys may keep inline markup."""
        self.assertLessEqual(len(HTML_KEYS), 10)
        self.assertEqual({'setup.generation.banned-tokens.help',
                          'setup.llm.llm-key-help.help',
                          'setup.llm.llm-reasoning-effort.help',
                          'setup.llm.llm-ssh.help',
                          'setup.prompts.prompt-preset-select.help',
                          'setup.strategy.three-steps.help',
                          'setup.strategy.tp-pass1-format.help',
                          'setup.strategy.tp-segmentation.help',
                          'setup.tts.tts-external-urls.help',
                          'editor.markup.intro'}, set(HTML_KEYS))



class FileExtensionTokenTests(unittest.TestCase):
    def test_abbreviations_are_not_extensions_but_real_extensions_are(self):
        rule = PROTECTED['file extension']
        self.assertEqual([], rule.findall('Ollama, e.g. LM Studio, i.e. local'))
        self.assertEqual(['.json'], rule.findall('catalog.json'))
        self.assertEqual(['.wav', '.mp3'], rule.findall('ref.wav and out.mp3'))

if __name__ == '__main__':
    unittest.main()
