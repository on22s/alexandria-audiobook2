"""The animated pictures of static/css/pixel-art.css (#3997), checked in installed Chromium.

The rendered cases use the real index.html, Bootstrap and the page styles without scripts. Each case
changes the page the way the app does (a Cancel button appears, a message arrives) and reads which
picture the stylesheet then shows. Set AA2_TEST_BROWSER if no browser is on PATH.
"""
import hashlib
import html
import importlib.util
import io
import json
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import unittest

from PIL import Image

from tests.test_dropdown_layers import find_browser

ROOT = Path(__file__).resolve().parents[2]
STATIC = ROOT / 'app/static'
CSS = (STATIC / 'css/pixel-art.css').read_text(encoding='utf-8')
INDEX = (STATIC / 'index.html').read_text(encoding='utf-8')
RULES = re.sub(r'/\*.*?\*/', '', CSS, flags=re.S)
SHEET = re.compile(r'--sheet: url\("/static/(vendor/pixel-grove-0e55412/([a-z_]+)\.png)"\); --frames: (\d+);')
FOLDER = STATIC / 'vendor/pixel-grove-0e55412'
LIMIT = 150_000
THEMES = ['light', 'night', 'super-night', 'cyberpunk', 'bread', 'leek', 'pc98', 'pc98-dark']

SHOW = "$('{}').style.display = '';"
SCRIPT = "$('#script-progress').hidden = false;"
PAUSED = "$('{0}').style.display = ''; $('{0}').className = 'btn btn-outline-success';"
MESSAGE = "$('{}').innerHTML = '<span class=\"{}\">x</span>';"
PREPARER = "$('#preparer-progress-section').style.display = 'block';"
VOICELAB = "$('#vl-progress').style.display = '';"
TRAINING = "$('#lora-progress-section').style.display = 'block';"
DATASET = "for (let e = $('#dsb-progress-wrap'); e.id !== 'dataset-builder-tab'; e = e.parentElement) { e.style.display = ''; }"
BOOK = "$('#audio-player-container').style.display = 'block';"
MERGE = SHOW.format('#btn-cancel-merge')

# (place, what the page shows, what the app does to the page, expected picture)
# Expected: picture, number of loops (0 is still), name of the movement; None is no picture at all,
# 'hidden' keeps the empty box so that nothing moves next to a message.
CASES = [
    ('home', 'a book is open', '', None),
    ('home', 'no book', "$('#workspace-empty').hidden = false;", ('bookshelf', '3')),
    ('home', 'no book, status could not be read', "$('#workspace-empty').hidden = false;"
     + MESSAGE.format('#workspace-feedback', 'ui-safety-primary'), 'hidden'),
    ('upload', 'nothing runs', '', ('storybook', '3')),
    ('upload', 'the upload failed', MESSAGE.format('#upload-status', 'text-danger'), 'hidden'),
    ('upload', 'the book is being uploaded', MESSAGE.format('#upload-status', 'text-info'), ('storybook', '3')),
    ('upload', 'the script is made', SCRIPT, 'hidden'),
    ('upload', 'the book was loaded', MESSAGE.format('#upload-status', 'text-success'), ('storybook', '3')),
    ('upload', 'the book was loaded with a warning', "$('#upload-status').innerHTML = '<span class=\"text-success\">x</span><br><span class=\"text-warning\">x</span>';", 'hidden'),
    ('upload', 'a refusal without a colour', "$('#upload-status').textContent = 'x';", 'hidden'),
    ('upload', 'saved progress could not be checked', "$('#script-ingest-feedback').dataset.state = 'unavailable';", 'hidden'),
    ('script', 'nothing runs', '', None),
    ('script', 'the script is made', SCRIPT + SHOW.format('#btn-cancel-script'), ('typewriter', 'infinite')),
    ('script', 'the review runs', SCRIPT + SHOW.format('#btn-cancel-review'), ('deep_thinking', 'infinite')),
    ('script', 'nicknames are searched', SCRIPT + SHOW.format('#btn-cancel-nick'), ('detective', 'infinite')),
    ('script', 'the cast list is made', SCRIPT + SHOW.format('#btn-cancel-cast-list'), ('detective', 'infinite')),
    *[('script', f'{button} shows Resume', SCRIPT + SHOW.format('#btn-cancel-review') + PAUSED.format(button), ('sleepstatus', 'infinite'))
      for button in ('#btn-pause-script', '#btn-pause-nick', '#btn-pause-review')],
    ('script', 'a hidden button still says Resume', SCRIPT + PAUSED.format('#btn-pause-nick')
     + "$('#btn-pause-nick').style.display = 'none';", ('typewriter', 'infinite')),
    ('script', 'an older message is red', SCRIPT + MESSAGE.format('#upload-status', 'text-danger'), ('typewriter', 'infinite')),
    ('script', 'waits for a pasted reply', SCRIPT + "$('#manual-llm-panel').hidden = false; $('#manual-llm-submit').disabled = false;",
     ('typewriter', '0')),
    ('script', 'an old draft keeps the reply panel open', SCRIPT + "$('#manual-llm-panel').hidden = false; $('#manual-llm-submit').disabled = true;",
     ('typewriter', 'infinite')),
    ('voices', 'the list has voices', "$('#voices-list').innerHTML = '<div class=\"card\">x</div>';", ('masquerade', '0')),
    ('voices', 'the list is empty', "$('#voices-list').innerHTML = '<div class=\"alert alert-info\">x</div>';", ('masquerade', '3')),
    ('voices', 'personas are made', SHOW.format('#btn-cancel-personas'), ('masquerade', 'infinite')),
    ('voices', 'an unsaved draft waits', MESSAGE.format('#voice-save-drafts', 'alert'), None),
    ('voices', 'the voices were not saved', "$('#voice-save-status').innerHTML = '<i class=\"fas fa-times text-danger\"></i>x';", 'hidden'),
    ('voices', 'the voices were saved', MESSAGE.format('#voice-save-status', 'text-success'), ('masquerade', '0')),
    ('voices', 'the app files changed', "$('#stale-build-banner').style.display = 'block';", 'hidden'),
    ('voices', 'an error pops up', "$('#toast-container').innerHTML = '<div class=\"toast show bg-danger\">x</div>';", 'hidden'),
    ('voices', 'good news pops up', "$('#toast-container').innerHTML = '<div class=\"toast show bg-success\">x</div>';", ('masquerade', '0')),
    ('designer', 'nothing runs', '', ('synthesizer', '3')),
    ('designer', 'a preview is made', "$('#design-status').innerHTML = '<i class=\"fas fa-spinner fa-spin\"></i>x';", ('synthesizer', 'infinite')),
    ('designer', 'the preview failed', MESSAGE.format('#design-status', 'text-danger'), 'hidden'),
    ('designer', 'the voice was not saved', "$('#design-save-status').dataset.state = 'failed';", 'hidden'),
    ('designer', 'the voice is saved now', "$('#design-save-status').dataset.state = 'saving';", ('synthesizer', '3')),
    ('casting', 'nothing to show', '', ('recordshelf', '3')),
    ('casting', 'voices are shown', "$('#casting-results').innerHTML = '<div class=\"row\"><p>x</p></div>';", None),
    ('casting', 'the library could not be loaded', "$('#casting-load-status').textContent = 'x';", None),
    ('preparer', 'never started', '', None),
    ('preparer', 'runs', PREPARER + SHOW.format('#btn-prep-cancel'), ('cuttrack', 'infinite')),
    ('preparer', 'cancelled', PREPARER + MESSAGE.format('#prep-status-msg', 'text-warning'), ('cuttrack', '0')),
    ('preparer', 'failed', PREPARER + MESSAGE.format('#prep-status-msg', 'text-danger'), 'hidden'),
    ('preparer', 'finished', PREPARER + MESSAGE.format('#prep-status-msg', 'text-success'), ('questcomplete', '3', 'pixel-art-done')),
    ('voicelab', 'nothing runs', '', None),
    ('voicelab', 'runs', VOICELAB, ('gramophone', 'infinite')),
    ('voicelab', 'runs, an older stage has a warning badge', VOICELAB
     + "$('#vl-health-body').innerHTML = '<div><span class=\"badge bg-warning\">x</span></div><div><i class=\"fas fa-spinner\"></i>x</div>';",
     ('gramophone', 'infinite')),
    ('voicelab', 'paused', VOICELAB
     + "$('#vl-health-body').innerHTML = '<div><i class=\"fas fa-spinner\"></i>x <span class=\"badge bg-warning\">x</span></div>';",
     ('sleepstatus', 'infinite')),
    ('training', 'nothing runs', '', None),
    ('training', 'runs', TRAINING + SHOW.format('#btn-lora-cancel') + "$('#lora-progress-bar .tp-fill').className = 'tp-fill bg-info';",
     ('steamtrain', 'infinite')),
    ('training', 'stopped', TRAINING + "$('#lora-progress-bar .tp-fill').className = 'tp-fill bg-warning';", ('steamtrain', '0')),
    ('training', 'failed', TRAINING + "$('#lora-progress-bar .tp-fill').className = 'tp-fill bg-danger';", 'hidden'),
    ('training', 'finished', TRAINING + "$('#lora-progress-bar .tp-fill').className = 'tp-fill bg-success';",
     ('questcomplete', '3', 'pixel-art-done')),
    ('training', 'finished, the list of adapters could not be read', TRAINING + "$('#lora-progress-bar .tp-fill').className = 'tp-fill bg-success';"
     + "$('#lora-models-refresh-status').textContent = 'x';", 'hidden'),
    ('dataset', 'partly made, nothing runs', DATASET + "$('#dsb-btn-cancel').style.display = 'none';", ('microphone', '0')),
    ('dataset', 'runs', DATASET + SHOW.format('#dsb-btn-cancel'), ('microphone', 'infinite')),
    *[('dataset', f'{status} has a warning', DATASET + MESSAGE.format(status, 'alert'), 'hidden')
      for status in ('#dsb-project-load-status', '#dsb-project-list-status')],
    ('editor', 'nothing runs', '', ('microphone', '0')),
    ('editor', 'audio is made', SHOW.format('#btn-cancel-render'), ('microphone', 'infinite')),
    ('editor', 'audio is made, the page was reloaded', MERGE, ('microphone', 'infinite')),
    ('editor', 'the lines could not be loaded', "$('#chunk-load-status').innerHTML = '<div class=\"alert alert-warning\">x</div>';", 'hidden'),
    ('editor', 'a line was not saved', "$('#editor-integrity-badge').className = 'badge bg-danger';", 'hidden'),
    ('editor', 'lines need a review', "$('#delivery-review-panel').style.display = ''; $('#delivery-review-panel').textContent = 'x';", 'hidden'),
    ('editor', 'the source was changed', "$('#editor-integrity-badge').className = 'badge bg-warning text-dark';", ('microphone', '0')),
    ('result', 'no book yet', '', ('headphones', '3')),
    ('result', 'the first merge', MERGE, ('soundconsole', 'infinite')),
    ('result', 'the book is done', BOOK, ('trophy', '3', 'pixel-art-done')),
    ('result', 'a merge failed next to an older book', BOOK + "$('#audio-logs').textContent = 'x';", ('trophy', '0', 'pixel-art-done')),
    *[('result', f'{status} stopped without a result', BOOK + f"$('{status}').dataset.build = 'stopped';", 'hidden')
      for status in ('#readalong-status', '#readaloud-status')],
    ('result', 'a read-along build is done', BOOK + "$('#readalong-status').dataset.build = 'done';", ('trophy', '3', 'pixel-art-done')),
    ('result', 'the book is merged again', BOOK + MERGE, ('soundconsole', 'infinite', 'pixel-art-done')),
    ('result', 'the book could not be checked', "$('#audio-empty-state').dataset.i18n = 'audio.final.check-failed';", 'hidden'),
    ('result', 'an export failed', BOOK + MESSAGE.format('#chapter-status', 'text-danger'), 'hidden'),
    ('result', 'the cover was refused', BOOK + "$('#m4b-cover-status').className = 'small text-danger';", 'hidden'),
    ('result', 'a merge runs and an error pops up', MERGE + "$('#toast-container').innerHTML = '<div class=\"toast show bg-danger\">x</div>';", 'hidden'),
    ('result', 'an export failed, another one runs', BOOK + MESSAGE.format('#chapter-status', 'text-danger') + SHOW.format('#m4b-cancel-btn'),
     ('audiocassette', 'infinite', 'pixel-art-done')),
    *[('result', f'{button} is there', SHOW.format(button), ('audiocassette', 'infinite'))
      for button in ('#m4b-cancel-btn', '#chapter-cancel-btn', '#abs-cancel-btn')],
    *[('result', f'{button} is there', SHOW.format(button), ('subtitles', 'infinite'))
      for button in ('#readalong-cancel-btn', '#readaloud-cancel-btn')],
    ('result', 'read-along text and an export run', SHOW.format('#readalong-cancel-btn') + SHOW.format('#m4b-cancel-btn'), ('subtitles', 'infinite')),
    ('result', 'a merge and an export run', MERGE + SHOW.format('#m4b-cancel-btn') + SHOW.format('#readaloud-cancel-btn'), ('soundconsole', 'infinite')),
]

CHECKS = r'''
const cases = __CASES__, themes = __THEMES__, whole = document.body.innerHTML;
const $ = selector => { const found = document.querySelectorAll(selector); if (found.length !== 1) { throw new Error(`${selector}: ${found.length} elements`); } return found[0]; };
const openPage = (place, change) => {
    document.body.innerHTML = whole;
    const tab = $(`[data-pixel-art="${place}"]`).closest('.tab-content');
    for (const other of document.querySelectorAll('.tab-content')) { other.style.display = other === tab ? '' : 'none'; }
    new Function('$', change)($);
    return tab;
};
const read = slot => {
    if (!slot.getClientRects().length) { return null; }
    const strip = getComputedStyle(slot, '::before'), box = slot.getBoundingClientRect(), style = getComputedStyle(slot);
    return {picture: (strip.backgroundImage.match(/([a-z_]+)\.png/) || [])[1], loops: strip.animationIterationCount, movement: strip.animationName,
            visible: style.visibility === 'visible', width: box.width, height: box.height, strip: parseFloat(strip.height), events: style.pointerEvents,
            cut: style.overflow, sharp: strip.imageRendering, inside: box.bottom <= slot.parentElement.getBoundingClientRect().bottom + .5};
};
const boxes = root => [...root.querySelectorAll('*:not(.pixel-art)')].map(e => { const r = e.getBoundingClientRect(); return [r.x, r.y, r.width, r.height].join(); });
const result = {width: innerWidth, cases: [], themes: {}, frames: [], plain: [], form: []};
try {
    for (const [place, , change] of cases) {
        const tab = openPage(place, change), slot = $(`[data-pixel-art="${place}"]`);
        result.cases.push({...read(slot), shown: [...document.querySelectorAll('.pixel-art')].filter(e => read(e)?.visible).length, off: read(slot) === null});
    }
    for (const theme of themes) {
        openPage('editor', ''); document.documentElement.dataset.theme = theme;
        result.themes[theme] = read($('[data-pixel-art="editor"]'));
    }
    delete document.documentElement.dataset.theme;
    openPage('designer', '');
    result.form = [$('#design-status').parentElement, $('#design-description').closest('.row')].map(e => e.getBoundingClientRect().width);
    for (const [place, change] of [['home', "$('#workspace-empty').hidden = false;"], ['result', "$('#audio-player-container').style.display = 'block';"]]) {
        openPage(place, change);
        const slot = $(`[data-pixel-art="${place}"]`), [movement] = slot.getAnimations({subtree: true}), {height, strip} = read(slot), count = Math.round(strip / height);
        if (!movement) { continue; }
        movement.pause();
        for (const frame of [0, 1, count - 1, count]) {
            movement.currentTime = (frame + .5) * 1000 / 12;
            result.frames.push([place, count, frame, -new DOMMatrix(getComputedStyle(slot, '::before').transform).m42 / height]);
        }
    }
    const sheet = [...document.styleSheets].find(s => s.ownerNode.id === 'pixel-art'); sheet.disabled = true;
    for (const place of new Set(cases.map(c => c[0]))) {
        const tab = openPage(place, cases.filter(c => c[0] === place && c[3]).at(-1)[2]), before = boxes(tab);
        for (const slot of tab.querySelectorAll('.pixel-art')) { slot.remove(); }
        const after = boxes(tab);
        result.plain.push([place, before.length, before.filter((box, i) => box !== after[i]).length]);
    }
} catch (error) { result.error = String(error.stack || error); }
parent.postMessage(result, '*');
'''


def render_page(reduced_motion=False, widths=(1280, 390)):
    page = re.sub(r'<script\b[^>]*>.*?</script>|<link\b[^>]*>', '', INDEX, flags=re.S | re.I)
    bootstrap = (STATIC / 'vendor/bootstrap-5.3.0/bootstrap.min.css').read_text(encoding='utf-8')
    others = ''.join((STATIC / f'css/{name}.css').read_text(encoding='utf-8') for name in ('phone-layout', 'advanced-intros', 'pc98-theme'))
    page = page.replace('<style>', f'<style>{bootstrap}</style><style>', 1)
    page = page.replace('</head>', f'<style>{others}</style><style id="pixel-art">{CSS}</style></head>', 1)
    checks = CHECKS.replace('__CASES__', json.dumps(CASES)).replace('__THEMES__', json.dumps(THEMES))
    page = page.replace('</body>', f'<script>{checks}</script></body>')
    # An iframe gives the exact width, also below the smallest browser window.
    frames = ''.join(f'<iframe style="border:0;width:{width}px;height:900px" srcdoc="{html.escape(page, quote=True)}"></iframe>' for width in widths)
    collect = ("<script>const all = []; addEventListener('message', e => { all.push(e.data); if (all.length === %d) {"
               "const out = document.createElement('pre'); out.id = 'pixel-art-results'; out.textContent = JSON.stringify(all); document.body.append(out); } });</script>")
    with tempfile.TemporaryDirectory(prefix='pixel-art-page-') as directory:
        fixture = Path(directory) / 'page.html'
        fixture.write_text(f'<!DOCTYPE html><html><body>{collect % len(widths)}{frames}</body></html>', encoding='utf-8')
        done = subprocess.run([
            find_browser(), '--headless=new', '--disable-gpu', '--no-sandbox', '--disable-dev-shm-usage', '--disable-background-networking',
            '--no-first-run', '--no-default-browser-check', f'--user-data-dir={directory}/profile', '--window-size=1400,1000',
            *(['--force-prefers-reduced-motion'] if reduced_motion else []), '--virtual-time-budget=3000', '--dump-dom', fixture.as_uri(),
        ], capture_output=True, encoding='utf-8', errors='replace', timeout=90)
    match = re.search(r'<pre id="pixel-art-results">(.*?)</pre>', done.stdout, re.S)
    if not match:
        raise RuntimeError(f'The browser did not finish ({done.returncode}): {done.stderr[-2000:]}')
    results = json.loads(html.unescape(match[1]))
    for result in results:
        if result.get('error'):
            raise RuntimeError(result['error'])
    return {result['width']: result for result in results}


class RenderedPictureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pages = render_page()
        cls.still = render_page(reduced_motion=True, widths=(1280,))[1280]

    def test_each_state_of_the_page_has_its_picture(self):
        self.assertEqual({1280, 390}, set(self.pages))
        for width, page in self.pages.items():
            self.assertEqual(len(CASES), len(page['cases']))
            for (place, state, _, expected), got in zip(CASES, page['cases'], strict=True):
                with self.subTest(width=width, place=place, state=state):
                    self.assertEqual(expected is None, got['off'], got)
                    if expected == 'hidden':
                        self.assertFalse(got['visible'], got)
                    elif expected:
                        self.assertTrue(got['visible'], got)
                        picture, loops, movement = (*expected, 'pixel-art')[:3]
                        self.assertEqual((picture, loops, movement), (got['picture'], got['loops'], got['movement']))

    def test_one_picture_at_a_time(self):
        for page in self.pages.values():
            for case, got in zip(CASES, page['cases'], strict=True):
                with self.subTest(place=case[0], state=case[1]):
                    self.assertLessEqual(got['shown'], 1)

    def test_a_place_keeps_its_size_when_its_picture_changes(self):
        for width, page in self.pages.items():
            sizes = {}
            for case, got in zip(CASES, page['cases'], strict=True):
                if not got['off']:
                    sizes.setdefault(case[0], set()).add((got['width'], got['height']))
                    self.assertEqual('none', got['events'])
            large = {'casting', 'result'} | ({'home', 'training'} if width > 390 else set())
            self.assertEqual({place: {(128, 128) if place in large else (64, 64)} for place in sizes}, sizes)
            self.assertEqual({case[0] for case in CASES}, set(sizes))

    def test_all_eight_themes_show_the_pictures(self):
        for page in self.pages.values():
            for theme in THEMES:
                with self.subTest(theme=theme):
                    got = page['themes'][theme]
                    self.assertEqual(('microphone', True, 64), (got['picture'], got['visible'], got['width']))

    def test_the_strip_moves_by_whole_frames_and_starts_again(self):
        for page in self.pages.values():
            self.assertEqual(['home'] * 4 + ['result'] * 4, [row[0] for row in page['frames']])
            for place, count, frame, moved in page['frames']:
                with self.subTest(place=place, frame=frame):
                    self.assertAlmostEqual(frame % count, moved, places=3)

    def test_a_picture_shows_one_sharp_frame_and_pushes_nothing_aside(self):
        for width, page in self.pages.items():
            for case, got in zip(CASES, page['cases'], strict=True):
                if not got['off']:
                    with self.subTest(width=width, place=case[0], state=case[1]):
                        self.assertEqual(('hidden', 'pixelated', True), (got['cut'], got['sharp'], got['inside']))
            line, form = page['form']
            self.assertGreaterEqual(form, line)

    def test_reduced_motion_keeps_the_pictures_still(self):
        self.assertEqual([], self.still['frames'])
        for case, got, moving in zip(CASES, self.still['cases'], self.pages[1280]['cases'], strict=True):
            with self.subTest(place=case[0], state=case[1]):
                self.assertEqual((moving['off'], moving.get('visible'), moving.get('picture')), (got['off'], got.get('visible'), got.get('picture')))
                self.assertIn(got.get('movement'), (None, 'none'))

    def test_without_the_stylesheet_the_page_is_as_before(self):
        for page in self.pages.values():
            self.assertEqual({case[0] for case in CASES}, {place for place, _, _ in page['plain']})
            for place, elements, moved in page['plain']:
                with self.subTest(place=place):
                    self.assertGreater(elements, 20)
                    self.assertEqual(0, moved)


class PictureFileTests(unittest.TestCase):
    def test_every_sheet_holds_the_number_of_frames_in_the_stylesheet(self):
        sheets = {path for path, _, _ in SHEET.findall(RULES)}
        self.assertEqual(RULES.count('url('), len(SHEET.findall(RULES)))
        self.assertEqual({f'vendor/{FOLDER.name}/{path.name}' for path in FOLDER.glob('*.png')}, sheets)
        for path, _, frames in SHEET.findall(RULES):
            with self.subTest(sheet=path):
                self.assertEqual((64, 64 * int(frames)), struct.unpack('>II', (STATIC / path).read_bytes()[16:24]))

    def test_all_pictures_stay_small(self):
        files = [STATIC / 'css/pixel-art.css', *FOLDER.iterdir()]
        self.assertLessEqual(sum(path.stat().st_size for path in files), LIMIT)

    def test_nothing_comes_from_the_internet(self):
        self.assertNotRegex(RULES, r'https?:|//|@import')
        self.assertEqual(['https://github.com/goemon-labs/pixel-grove'], re.findall(r'https?://[^\s*]+', CSS))
        for path in FOLDER.glob('*.png'):
            self.assertNotIn(b'http', path.read_bytes())

    def test_sheets_come_from_the_pinned_commit(self):
        rows = {row['file']: row for row in json.loads((STATIC / 'vendor/provenance.json').read_text(encoding='utf-8'))['assets']}
        tool = load_tool()
        self.assertEqual(FOLDER, tool.FOLDER)
        self.assertEqual({'LICENSE', *(f'{key}.png' for key in tool.PICTURES)}, {path.name for path in FOLDER.iterdir()})
        for path in FOLDER.iterdir():
            with self.subTest(file=path.name):
                row = rows[f'{FOLDER.name}/{path.name}']
                source = tool.get_source_path(tool.PICTURES[path.stem][0]) if path.suffix else 'LICENSE'
                self.assertEqual(tool.get_url(source), row['url'])
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), row['sha256'])
        self.assertIn('CC0 1.0 Universal', (FOLDER / 'LICENSE').read_text(encoding='utf-8'))


class SlotTests(unittest.TestCase):
    def test_slots_are_empty_decoration(self):
        slots = re.findall(r'<[^>]*pixel-art[^>]*>[^<]*<[^>]*>', INDEX.replace('/static/css/pixel-art.css', ''))
        self.assertEqual([f'<span class="pixel-art" data-pixel-art="{place}" aria-hidden="true"></span>'
                          for place in re.findall(r'data-pixel-art="(\w+)"', INDEX)], slots)
        self.assertCountEqual({case[0] for case in CASES}, re.findall(r'data-pixel-art="(\w+)"', INDEX))
        self.assertEqual({case[0] for case in CASES}, set(re.findall(r'\[data-pixel-art="(\w+)"\]', RULES)))

    def test_the_page_still_has_every_part_that_the_rules_look_at(self):
        for name in set(re.findall(r'#([a-z][\w-]*)', re.sub(r'\{[^}]*\}', '', RULES))):
            with self.subTest(id=name):
                self.assertEqual(1, INDEX.count(f'id="{name}"'))

    def test_the_app_still_writes_the_signals(self):
        code = '\n'.join(path.read_text(encoding='utf-8') for path in sorted((STATIC / 'js').glob('*.js')))
        for signal in ("btn.classList.add('btn-outline-success')", "wrap.hidden = !running", "status.innerHTML = `<div class=\"alert alert-warning mb-2\">",
                       "player.style.display = response.ok ? 'block' : 'none'", "setUiMessage(empty, 'audio.final.check-failed'",
                       "'failed' ? 'text-danger' : outcome === 'cancelled' ? 'text-warning' : 'text-success'",
                       "document.getElementById('manual-llm-submit').disabled = false", "translated.className = 'ui-safety-primary'",
                       "active.paused ? ` <span class=\"badge bg-warning", "markBuild(channel, busy ? 'running' : 'stopped')", "markBuild(channel, 'done')",
                       "node.dataset.state = scriptIngestFeedback", "status.dataset.state = 'failed'", "statusEl.className = 'small text-danger'",
                       "banner.style.display = 'block'", "type === 'error' ? 'bg-danger'", "badge.className = 'badge bg-danger'",
                       '<i class="fas fa-times text-danger me-1"></i>'):
            with self.subTest(signal=signal):
                self.assertIn(signal, code)

    def test_the_artist_is_credited(self):
        for name in ('README.md', 'README_CN.md', 'README_ES.md', 'README_JA.md', 'THIRD_PARTY_NOTICES.md', 'app/static/css/pixel-art.css'):
            with self.subTest(file=name):
                text = (ROOT / name).read_text(encoding='utf-8')
                credit = text[max(0, text.index('goemon-labs/pixel-grove') - 200):][:600]
                for word in ('Pixel Grove', 'goemon-labs', 'https://github.com/goemon-labs/pixel-grove', 'CC0 1.0'):
                    self.assertIn(word, credit)


def load_tool():
    spec = importlib.util.spec_from_file_location('make_sheets', ROOT / 'tools/pixel_art/make_sheets.py')
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    return tool


class SheetToolTests(unittest.TestCase):
    @staticmethod
    def get_dot(x, y, size=80):
        frame = Image.new('RGBA', (size, size))
        frame.putpixel((x, y), (255, 0, 0, 255))
        return frame

    def test_a_sheet_covers_one_whole_loop(self):
        tool = load_tool()
        frames = [self.get_dot(10 + step % 3, 20) for step in range(2 * tool.LONGEST_LOOP)]
        self.assertEqual(3, len(tool.get_loop('dot', frames)))
        with self.assertRaisesRegex(RuntimeError, 'no loop'):
            tool.get_loop('dot', frames[:-1] + [self.get_dot(50, 50)])

    def test_all_frames_move_by_the_same_offset(self):
        tool = load_tool()
        sheet = tool.get_sheet('dot', [self.get_dot(10, 20), self.get_dot(13, 26)])
        first, second = (sheet.crop((0, top, 64, top + 64)).getbbox() for top in (0, 64))
        self.assertEqual((64, 128), sheet.size)
        self.assertEqual((3, 6), (second[0] - first[0], second[1] - first[1]))
        with self.assertRaisesRegex(RuntimeError, 'do not fit'):
            tool.get_sheet('dot', [self.get_dot(0, 0), self.get_dot(64, 0)])

    def test_png_keeps_every_pixel(self):
        tool = load_tool()
        sheet = tool.get_sheet('dot', [self.get_dot(10, 20), self.get_dot(13, 26)])
        self.assertEqual(sheet.tobytes(), Image.open(io.BytesIO(tool.get_png(sheet))).convert('RGBA').tobytes())

    def test_only_the_named_function_is_cut_out(self):
        code = 'window.pixelBatch("1-16bit", [\nfunction(){\nfunction a(){}\n return dog_16bit;\n},\nfunction(){\nfunction b(){}\n return cat_16bit;\n}\n]);\n'
        tool = load_tool()
        self.assertEqual('function a(){}\n return dog_16bit;', tool.get_sprite_code(code, 'dog').strip())
        self.assertEqual('function b(){}\n return cat_16bit;', tool.get_sprite_code(code, 'cat').strip())
        with self.assertRaisesRegex(RuntimeError, '0 functions'):
            tool.get_sprite_code(code, 'og')


if __name__ == '__main__':
    unittest.main()
