"""Verify pinned UI dependencies and fonts through the real static-file server."""
import base64
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import subprocess
import unittest

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.testclient import TestClient

STATIC = Path(__file__).resolve().parent.parent / 'static'


class Resources(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.resources = []
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == 'script' and attrs.get('src'):
            self.resources.append((attrs['src'], attrs.get('integrity')))
        if tag == 'link' and attrs.get('rel') == 'stylesheet':
            self.resources.append((attrs['href'], attrs.get('integrity')))


class LocalUiAssetTests(unittest.TestCase):
    def test_page_dependencies_are_local_and_integrity_matches_served_bytes(self):
        resources = Resources((STATIC / 'index.html').read_text()).resources
        # Pin every original asset, reject duplicates/unknown additions, and
        # allow the reviewed feature scripts to merge independently.
        base_assets = {
            '/static/js/app-core.js?v=__APP_BUILD__',
            '/static/js/app-eris-setup.js?v=__APP_BUILD__',
            '/static/js/app-eris-book-state.js?v=__APP_BUILD__',
            '/static/js/app-eris-script-source.js?v=__APP_BUILD__',
            '/static/js/app-eris-script-pickers.js?v=__APP_BUILD__',
            '/static/js/app-eris-script-generate.js?v=__APP_BUILD__',
            '/static/js/app-eris-script-runs.js?v=__APP_BUILD__',
            '/static/js/app-eris-script-batch.js?v=__APP_BUILD__',
            '/static/js/app-eris-review.js?v=__APP_BUILD__',
            '/static/js/app-eris-cast-list.js?v=__APP_BUILD__',
            '/static/js/app-eris-personas.js?v=__APP_BUILD__',
            '/static/js/app-eris-voice-roster.js?v=__APP_BUILD__',
            '/static/js/app-eris-voice-cards.js?v=__APP_BUILD__',
            '/static/js/app-eris-voice-actions.js?v=__APP_BUILD__',
            '/static/js/app-eris-voice-suggestions.js?v=__APP_BUILD__',
            '/static/js/app-eris-cast-series.js?v=__APP_BUILD__',
            '/static/js/app-eris-voice-states.js?v=__APP_BUILD__',
            '/static/js/app-eris-voice-save.js?v=__APP_BUILD__',
            '/static/js/app-eris-progress-bars.js?v=__APP_BUILD__',
            '/static/js/app-eris-editor-integrity.js?v=__APP_BUILD__',
            '/static/js/app-eris-editor.js?v=__APP_BUILD__',
            '/static/js/app-eris-playback.js?v=__APP_BUILD__',
            '/static/js/app-eris-export.js?v=__APP_BUILD__',
            '/static/js/app-eris-task-polling.js?v=__APP_BUILD__',
            '/static/js/app-help.js?v=__APP_BUILD__',
            '/static/js/app-i18n.js?v=__APP_BUILD__',
            '/static/js/app-reports.js?v=__APP_BUILD__',
            '/static/js/app-script-recovery.js?v=__APP_BUILD__',
            '/static/js/app-scripts.js?v=__APP_BUILD__',
            '/static/js/app-speaker-review.js?v=__APP_BUILD__',
            '/static/js/app-training.js?v=__APP_BUILD__',
            '/static/js/app-voicelab.js?v=__APP_BUILD__',
            '/static/js/app-kishirika-dataset.js?v=__APP_BUILD__',
            '/static/js/app-kishirika-system-stats.js?v=__APP_BUILD__',
            '/static/js/app-kishirika-preparer.js?v=__APP_BUILD__',
            '/static/js/app-workbench.js?v=__APP_BUILD__',
            '/static/vendor/bootstrap-5.3.0/bootstrap.bundle.min.js',
            '/static/vendor/bootstrap-5.3.0/bootstrap.min.css',
            '/static/vendor/dompurify-3.5.2/purify.min.js',
            '/static/vendor/font-awesome-6.0.0/css/all.min.css',
            '/static/vendor/marked-18.4.4/marked.umd.js',
        }
        feature_assets = {'/static/js/app-advanced-intros.js?v=__APP_BUILD__',
                          '/static/js/app-casting-labels.js?v=__APP_BUILD__',
                          '/static/css/advanced-intros.css?v=__APP_BUILD__',
                          '/static/js/app-word-timing.js?v=__APP_BUILD__', '/static/js/app-audio-channels.js?v=__APP_BUILD__', '/static/js/app-tts-diagnostics.js?v=__APP_BUILD__',
                          '/static/js/app-mastering.js?v=__APP_BUILD__', '/static/js/app-settings.js?v=__APP_BUILD__',
                          '/static/js/app-export-quality.js?v=__APP_BUILD__',
                          '/static/js/app-audiobookshelf.js?v=__APP_BUILD__',
                          '/static/js/app-editor-repair.js?v=__APP_BUILD__',
                          '/static/js/app-workspace.js?v=__APP_BUILD__',
                          '/static/js/app-readalong.js?v=__APP_BUILD__',
                          '/static/js/app-project-scope.js?v=__APP_BUILD__',
                          '/static/js/app-character-roster.js?v=__APP_BUILD__',
                          '/static/js/app-casting.js?v=__APP_BUILD__',
                          '/static/js/app-casting-research.js?v=__APP_BUILD__',
                          '/static/css/casting.css?v=__APP_BUILD__',
                          '/static/css/navbar-theme.css?v=__APP_BUILD__',
                          '/static/css/pc98-theme.css?v=__APP_BUILD__',
                          '/static/css/phone-layout.css?v=__APP_BUILD__',
                          '/static/css/pixel-art.css?v=__APP_BUILD__',
                          '/static/css/progress-bars.css?v=__APP_BUILD__',
                          '/static/css/micro-interactions.css?v=__APP_BUILD__',
                          '/static/js/app-micro-interactions.js?v=__APP_BUILD__',
                          '/static/js/app-phone-layout.js?v=__APP_BUILD__',
                          '/static/js/app-publication.js?v=__APP_BUILD__',
                          '/static/js/app-publication-validation.js?v=__APP_BUILD__',
                          '/static/js/app-pronunciation.js?v=__APP_BUILD__',
                          '/static/js/app-editor-review.js?v=__APP_BUILD__',
                          '/static/js/app-ui-followups.js?v=__APP_BUILD__',
            '/static/js/app-persona-parts.js?v=__APP_BUILD__',
                          '/static/js/app-narration-markup.js?v=__APP_BUILD__',
                          '/static/js/app-take-history.js?v=__APP_BUILD__',
                          '/static/js/app-sound-assets.js?v=__APP_BUILD__',
                          '/static/js/app-sound-cues.js?v=__APP_BUILD__',
                          '/static/js/app-sound-renditions.js?v=__APP_BUILD__',
                          '/static/js/app-sound-mixes.js?v=__APP_BUILD__',
                          '/static/js/app-sound-mix-cover.js?v=__APP_BUILD__',
                          '/static/js/app-tts-capabilities.js?v=__APP_BUILD__',
                          '/static/js/app-synthesis-windows.js?v=__APP_BUILD__',
                          '/static/js/app-speech-verification.js?v=__APP_BUILD__',
                          '/static/js/app-guides.js?v=__APP_BUILD__',
                          '/static/js/app-translated-edition.js?v=__APP_BUILD__',
                          '/static/js/app-single-voice.js?v=__APP_BUILD__',
                          '/static/js/app-calibre.js?v=__APP_BUILD__'}
        urls = [url for url, _ in resources]
        self.assertEqual(len(urls), len(set(urls)))
        self.assertTrue(base_assets.issubset(urls))
        self.assertFalse(set(urls) - base_assets - feature_assets)
        self.assertLess(urls.index('/static/js/app-script-recovery.js?v=__APP_BUILD__'),
                        urls.index('/static/js/app-core.js?v=__APP_BUILD__'))
        self.assertIn(('/static/js/app-speaker-review.js?v=__APP_BUILD__', None), resources)
        self.assertIn(('/static/js/app-help.js?v=__APP_BUILD__', None), resources)
        self.assertIn(('/static/js/app-readalong.js?v=__APP_BUILD__', None), resources)
        self.assertIn(('/static/js/app-settings.js?v=__APP_BUILD__', None), resources)
        self.assertIn(('/static/js/app-ui-followups.js?v=__APP_BUILD__', None), resources)
        self.assertIn(('/static/css/phone-layout.css?v=__APP_BUILD__', None), resources)
        self.assertIn(('/static/css/pixel-art.css?v=__APP_BUILD__', None), resources)
        self.assertIn(('/static/css/progress-bars.css?v=__APP_BUILD__', None), resources)
        self.assertIn(('/static/css/micro-interactions.css?v=__APP_BUILD__', None), resources)
        self.assertIn(('/static/js/app-micro-interactions.js?v=__APP_BUILD__', None), resources)
        self.assertIn(('/static/js/app-phone-layout.js?v=__APP_BUILD__', None), resources)
        self.assertIn(('/static/js/app-publication.js?v=__APP_BUILD__', None), resources)
        self.assertIn(('/static/js/app-take-history.js?v=__APP_BUILD__', None), resources)
        self.assertIn(('/static/js/app-sound-assets.js?v=__APP_BUILD__', None), resources)
        self.assertIn(('/static/js/app-sound-cues.js?v=__APP_BUILD__', None), resources)
        self.assertIn(('/static/js/app-sound-renditions.js?v=__APP_BUILD__', None), resources)
        app = FastAPI()
        app.mount('/static', StaticFiles(directory=STATIC), name='static')
        with TestClient(app) as client:
            for url, integrity in resources:
                with self.subTest(url=url):
                    self.assertTrue(url.startswith('/static/'), url)
                    response = client.get(url)
                    self.assertEqual(200, response.status_code)
                    self.assertTrue(response.content)
                    if integrity:
                        actual = base64.b64encode(hashlib.sha384(response.content).digest()).decode()
                        self.assertEqual('sha384-' + actual, integrity)
            self.assertEqual(404, client.get('/static/vendor/missing-font.woff2').status_code)

    def test_notices_name_each_library_of_the_page_with_its_version_and_licence(self):
        notices = (STATIC.parents[1] / 'THIRD_PARTY_NOTICES.md').read_text(encoding='utf-8')
        listed = dict(re.findall(r'(?m)^\| \[[^|]+\| ([\d.]+) \|.*\| `app/static/vendor/([^`]+)` \|$', notices))
        listed = {licence: version for version, licence in listed.items()}
        loaded = {url.split('/')[3] for url, _ in Resources((STATIC / 'index.html').read_text()).resources
                  if url.startswith('/static/vendor/')}
        self.assertEqual({name: name.rpartition('-')[2] for name in loaded},
                         {licence.split('/')[0]: version for licence, version in listed.items()})
        for licence in listed:
            self.assertTrue((STATIC / 'vendor' / licence).is_file(), licence)

    def test_all_referenced_fonts_and_pinned_provenance_files_are_delivered(self):
        vendor = STATIC / 'vendor'
        manifest = json.loads((vendor / 'provenance.json').read_text())['assets']
        self.assertEqual(58, len(manifest))
        app = FastAPI()
        app.mount('/static', StaticFiles(directory=STATIC), name='static')
        with TestClient(app) as client:
            for row in manifest:
                with self.subTest(file=row['file']):
                    response = client.get('/static/vendor/' + row['file'])
                    self.assertEqual(200, response.status_code)
                    self.assertEqual(row['bytes'], len(response.content))
                    self.assertEqual(row['sha256'], hashlib.sha256(response.content).hexdigest())
            css = vendor / 'font-awesome-6.0.0/css/all.min.css'
            fonts = set(re.findall(r'url\(["\']?(\.\./webfonts/[^)"\']+)', css.read_text()))
            self.assertEqual(8, len(fonts))
            for font in fonts:
                path = (css.parent / font).resolve()
                self.assertTrue(path.is_relative_to(vendor.resolve()))
                response = client.get('/static/' + path.relative_to(STATIC).as_posix())
                self.assertEqual(200, response.status_code)
                self.assertTrue(response.content)

    def test_vendored_marked_fixes_tab_tables_image_alt_and_quadratic_hangs(self):
        resources = Resources((STATIC / 'index.html').read_text()).resources
        marked_urls = [url for url, _ in resources if url.startswith('/static/vendor/marked-')]
        self.assertEqual(1, len(marked_urls))
        marked_path = STATIC / marked_urls[0].removeprefix('/static/')
        script = r"""
const fs = require('fs'), vm = require('vm'), assert = require('assert');
const code = fs.readFileSync(process.argv[1], 'utf8');
const ctx = vm.createContext({
  Math, RegExp, String, Array, Object, Number, Boolean, Error, TypeError,
  RangeError, JSON, Map, Set, Symbol, Promise, parseInt, parseFloat, isNaN,
  encodeURI, decodeURI, encodeURIComponent, decodeURIComponent,
});
ctx.self = ctx; ctx.window = ctx; ctx.globalThis = ctx;
vm.runInContext(code, ctx, { timeout: 2000 });
const parse = (md, timeout = 500) => {
  ctx.__md = md;
  return vm.runInContext('marked.parse(__md)', ctx, { timeout });
};
const tabTable = parse('| A | B |\n|---|\t---|\n| 1 | 2 |\n');
assert.ok(tabTable.includes('<table>') && tabTable.includes('<td>1</td>'), tabTable);
const imgAlt = parse('![**bold** _italic_ `code`](https://example.com/p.png)\n');
assert.ok(imgAlt.includes('alt="bold italic code"'), imgAlt);
const fenceTab = parse('```\nhello\n```\t\t\nAfter.\n');
assert.ok(fenceTab.includes('<p>After.</p>'), fenceTab);
const unmatchedEm = parse('*a '.repeat(8000) + '\n', 500);
assert.ok(unmatchedEm.startsWith('<p>*a '), unmatchedEm.slice(0, 40));
const longAt = parse('a'.repeat(50000) + '@\n', 500);
assert.ok(longAt.includes('@</p>'), longAt.slice(-40));
"""
        proc = subprocess.run(['node', '-e', script, str(marked_path)],
                              capture_output=True, text=True, timeout=15)
        self.assertEqual(0, proc.returncode, proc.stderr or proc.stdout)
