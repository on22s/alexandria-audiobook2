"""The animated pictures of static/css/pixel-art.css (#3997, #3998, #4000), checked in installed Chromium.

The rendered cases use the real index.html, Bootstrap and the page styles. The preference tests
also run the head script and Setup controls. Each picture case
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

from hypothesis import example, given, strategies as st
from PIL import Image

from tests import hypothesis_profile  # noqa: F401 - register the bounded CI profile
from tests.test_dropdown_layers import find_browser
from tests.frontend_source import build_frontend_js_dir

ROOT = Path(__file__).resolve().parents[2]
STATIC = ROOT / 'app/static'
CSS = (STATIC / 'css/pixel-art.css').read_text(encoding='utf-8')
INDEX = (STATIC / 'index.html').read_text(encoding='utf-8')
CORE_JS = ((build_frontend_js_dir() / 'app-core.js')).read_text(encoding='utf-8')
RULES = re.sub(r'/\*.*?\*/', '', CSS, flags=re.S)
SHEET = re.compile(r'--(?:scene-)?sheet: url\("/static/(vendor/pixel-grove-0e55412/([a-z_]+)\.png)"\);\s+--(?:scene-)?frames: (\d+);')
FOLDER = STATIC / 'vendor/pixel-grove-0e55412'
LIMIT = 200_000
THEMES = ['light', 'night', 'super-night', 'leek', 'bread', 'cyberpunk', 'pc98', 'pc98-dark']

# Recommended Set 1: theme -> (mascot key, mascot frames, mascot loops, mascot animation, scene key, scene frames).
THEME_ART = {
    'light':       ('archivist', 60, '1',      'pa-m-light',  'engawa_veranda',       48),
    'night':       ('owl',       64, '0.9375', 'pa-m-night',  'sleeper_train_night',  48),
    'super-night': ('astronaut', 48, '1',      'pa-m-snight', 'campfire_night_vista', 48),
    'leek':        ('scallion',  56, '1',      'pa-m-leek',   'fjord_emerald_bay',    24),
    'bread':       ('bread',     44, '1',      'pa-m-bread',  'rainy_cafe_window',    48),
    'cyberpunk':   ('neonsign',  48, '1',      'pa-m-cyber',  'cyber_city_skyline',   48),
    'pc98':        ('save',      60, '1',      'pa-m-pc98',   'train_window_coast',   48),
    'pc98-dark':   ('terminal',  48, '1',      'pa-m-pc98d',  'datarain',             48),
}
SCENE_KEYS = {row[4] for row in THEME_ART.values()}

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
    ('script', 'the script is made', SCRIPT + SHOW.format('#btn-cancel-script'), ('engawa_veranda', 'infinite')),
    ('script', 'batch script is made', SCRIPT + SHOW.format('#btn-cancel-batch-script'), ('engawa_veranda', 'infinite')),
    ('script', 'the review runs', SCRIPT + SHOW.format('#btn-cancel-review'), ('deep_thinking', 'infinite')),
    ('script', 'nicknames are searched', SCRIPT + SHOW.format('#btn-cancel-nick'), ('detective', 'infinite')),
    ('script', 'the cast list is made', SCRIPT + SHOW.format('#btn-cancel-cast-list'), ('detective', 'infinite')),
    *[('script', f'{button} shows Resume', SCRIPT + SHOW.format('#btn-cancel-review') + PAUSED.format(button), ('sleepstatus', 'infinite'))
      for button in ('#btn-pause-script', '#btn-pause-nick', '#btn-pause-review')],
    ('script', 'script paused while cancel is visible', SCRIPT + SHOW.format('#btn-cancel-script') + PAUSED.format('#btn-pause-script'),
     ('sleepstatus', 'infinite')),
    ('script', 'a hidden button still says Resume', SCRIPT + PAUSED.format('#btn-pause-nick')
     + "$('#btn-pause-nick').style.display = 'none';", ('typewriter', 'infinite')),
    ('script', 'an older message is red', SCRIPT + MESSAGE.format('#upload-status', 'text-danger'), ('typewriter', 'infinite')),
    ('script', 'waits for a pasted reply', SCRIPT + "$('#manual-llm-panel').hidden = false; $('#manual-llm-submit').disabled = false;",
     ('typewriter', '0')),
    ('script', 'waits for a pasted reply while script runs', SCRIPT + SHOW.format('#btn-cancel-script')
     + "$('#manual-llm-panel').hidden = false; $('#manual-llm-submit').disabled = false;",
     ('typewriter', '0')),
    ('script', 'waits for a pasted reply while review runs', SCRIPT + SHOW.format('#btn-cancel-review')
     + "$('#manual-llm-panel').hidden = false; $('#manual-llm-submit').disabled = false;",
     ('deep_thinking', '0')),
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
    ('preparer', 'runs', PREPARER + SHOW.format('#btn-prep-cancel'), ('engawa_veranda', 'infinite')),
    ('preparer', 'cancelled', PREPARER + MESSAGE.format('#prep-status-msg', 'text-warning'), ('cuttrack', '0')),
    ('preparer', 'failed', PREPARER + MESSAGE.format('#prep-status-msg', 'text-danger'), 'hidden'),
    ('preparer', 'finished', PREPARER + MESSAGE.format('#prep-status-msg', 'text-success'), ('questcomplete', '3', 'pixel-art-done')),
    ('preparer', 'finished with cancel still visible', PREPARER + SHOW.format('#btn-prep-cancel') + MESSAGE.format('#prep-status-msg', 'text-success'),
     ('questcomplete', '3', 'pixel-art-done')),
    ('voicelab', 'nothing runs', '', None),
    ('voicelab', 'runs without cancel button', VOICELAB, ('gramophone', 'infinite')),
    ('voicelab', 'runs with cancel button', VOICELAB + SHOW.format('#btn-vl-cancel'), ('engawa_veranda', 'infinite')),
    ('voicelab', 'runs, an older stage has a warning badge', VOICELAB + SHOW.format('#btn-vl-cancel')
     + "$('#vl-health-body').innerHTML = '<div><span class=\"badge bg-warning\">x</span></div><div><i class=\"fas fa-spinner\"></i>x</div>';",
     ('engawa_veranda', 'infinite')),
    ('voicelab', 'paused', VOICELAB + SHOW.format('#btn-vl-cancel')
     + "$('#vl-health-body').innerHTML = '<div><i class=\"fas fa-spinner\"></i>x <span class=\"badge bg-warning\">x</span></div>';",
     ('sleepstatus', 'infinite')),
    ('voicelab', 'paused via resume button', VOICELAB + SHOW.format('#btn-vl-cancel') + PAUSED.format('#btn-vl-pause'),
     ('sleepstatus', 'infinite')),
    ('training', 'nothing runs', '', None),
    ('training', 'runs', TRAINING + SHOW.format('#btn-lora-cancel') + "$('#lora-progress-bar .tp-fill').className = 'tp-fill bg-info';",
     ('engawa_veranda', 'infinite')),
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
    ('editor', 'audio is made', SHOW.format('#btn-cancel-render'), ('engawa_veranda', 'infinite')),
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
const setTheme = theme => {
    if (theme === 'light') { document.documentElement.removeAttribute('data-theme'); }
    else { document.documentElement.setAttribute('data-theme', theme); }
};
const openTab = (tabId, change = '') => {
    document.body.innerHTML = whole;
    const tab = $(`#${tabId}`);
    for (const other of document.querySelectorAll('.tab-content')) { other.style.display = other === tab ? '' : 'none'; }
    if (change) { new Function('$', change)($); }
    return tab;
};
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
    const parentBox = slot.parentElement.getBoundingClientRect();
    return {picture: (strip.backgroundImage.match(/([a-z_]+)\.png/) || [])[1], loops: strip.animationIterationCount, movement: strip.animationName,
            duration: parseFloat(strip.animationDuration), playState: strip.animationPlayState,
            visible: style.visibility === 'visible', width: slot.clientWidth, height: slot.clientHeight,
            boxWidth: box.width, boxHeight: box.height, left: box.left, right: box.right, top: box.top, bottom: box.bottom,
            position: style.position, strip: parseFloat(strip.height), events: style.pointerEvents,
            cut: style.overflow, sharp: strip.imageRendering,
            inside: box.bottom <= parentBox.bottom + .5,
            mainRight: parentBox.right, mainTop: parentBox.top, mainBottom: parentBox.bottom,
            scrollWidth: document.documentElement.scrollWidth};
};
const isMoving = info => Boolean(info && info.visible && info.loops !== '0' && info.movement !== 'none');
const boxes = root => [...root.querySelectorAll('*:not(.pixel-art)')].map(e => { const r = e.getBoundingClientRect(); return [r.x, r.y, r.width, r.height].join(); });
const result = {width: innerWidth, cases: [], themes: {}, themesScene: {}, themeReset: null, mascotCases: {}, hiddenPause: null, frames: [], plain: [], form: []};
try {
    setTheme('light');
    for (const [place, , change] of cases) {
        openPage(place, change);
        const slot = $(`[data-pixel-art="${place}"]`);
        const allSlots = [...document.querySelectorAll('.pixel-art')];
        const visibleTabs = allSlots.filter(e => e.dataset.pixelArt !== 'mascot' && read(e)?.visible).length;
        const movers = allSlots.filter(e => isMoving(read(e))).length;
        result.cases.push({...read(slot), shown: visibleTabs, movers, off: read(slot) === null, mascot: read($('[data-pixel-art="mascot"]'))});
    }
    for (const theme of themes) {
        openTab('setup-tab'); setTheme(theme);
        result.themes[theme] = {
            mascot: read($('[data-pixel-art="mascot"]')),
            editor: (() => { openPage('editor', ''); setTheme(theme); return read($('[data-pixel-art="editor"]')); })(),
        };
        openPage('training', "$('#lora-progress-section').style.display = 'block'; $('#btn-lora-cancel').style.display = ''; $('#lora-progress-bar .tp-fill').className = 'tp-fill bg-info';");
        setTheme(theme);
        result.themesScene[theme] = {
            scene: read($('[data-pixel-art="training"]')),
            mascot: read($('[data-pixel-art="mascot"]')),
            movers: [...document.querySelectorAll('.pixel-art')].filter(e => isMoving(read(e))).length,
        };
    }
    /* Cycling from pc98-dark back to light (removing data-theme) must restore archivist and engawa_veranda. */
    openTab('setup-tab'); setTheme('pc98-dark'); setTheme('light');
    const resetMascot = read($('[data-pixel-art="mascot"]'));
    openPage('training', "$('#lora-progress-section').style.display = 'block'; $('#btn-lora-cancel').style.display = '';");
    setTheme('light');
    result.themeReset = {mascot: resetMascot, scene: read($('[data-pixel-art="training"]'))};

    /* Mascot specific interactions: Setup idle, Voices with/without drafts, Designer, Errors, Stale, Toast. */
    openTab('setup-tab'); setTheme('light');
    result.mascotCases.setupIdle = read($('[data-pixel-art="mascot"]'));
    openTab('voices-tab', "$('#voices-list').innerHTML = '<div class=\"card\">x</div>';");
    result.mascotCases.voicesNormal = read($('[data-pixel-art="mascot"]'));
    openTab('voices-tab', "$('#voice-save-drafts').innerHTML = '<div class=\"alert\">x</div>';");
    result.mascotCases.voicesDrafts = read($('[data-pixel-art="mascot"]'));
    openTab('designer-tab');
    result.mascotCases.designerIdle = read($('[data-pixel-art="mascot"]'));
    openTab('setup-tab', "$('#setup-tab').insertAdjacentHTML('afterbegin', '<div class=\"alert alert-danger\">x</div>');");
    result.mascotCases.setupError = read($('[data-pixel-art="mascot"]'));
    openTab('setup-tab', "$('#stale-build-banner').style.display = 'block';");
    result.mascotCases.staleBanner = read($('[data-pixel-art="mascot"]'));
    openTab('setup-tab', "$('#toast-container').innerHTML = '<div class=\"toast show bg-danger\">x</div>';");
    result.mascotCases.dangerToast = read($('[data-pixel-art="mascot"]'));
    openTab('voices-tab', "$('#cast-panel').innerHTML = '<ul class=\"list-group\"><li class=\"list-group-item\"><button class=\"btn btn-sm btn-link text-danger p-0\"><i class=\"fas fa-times\"></i></button></li></ul>';");
    result.mascotCases.voicesCastDeleteBtn = read($('[data-pixel-art="mascot"]'));
    openTab('reports-tab', "$('#runs-list').innerHTML = '<div class=\"list-group-item\"><div class=\"text-danger text-truncate\">old error</div></div>';");
    result.mascotCases.reportsOldFailedRun = read($('[data-pixel-art="mascot"]'));
    openTab('reports-tab', "$('#runs-list').innerHTML = '<div class=\"list-group-item text-danger small\">Failed to load runs</div>';");
    result.mascotCases.reportsLoadError = read($('[data-pixel-art="mascot"]'));
    openTab('voicelab-tab', "$('#chk-profiler_model').innerHTML = '<i class=\"fas fa-times-circle text-danger\"></i>';");
    result.mascotCases.voicelabMissingCheckIcon = read($('[data-pixel-art="mascot"]'));
    openTab('voicelab-tab', "$('#vl-health-body').innerHTML = '<div class=\"text-danger\">Last failure: yesterday</div>';");
    result.mascotCases.voicelabOldFailure = read($('[data-pixel-art="mascot"]'));
    openTab('voicelab-tab', "$('#vl-health-body').innerHTML = '<div class=\"alert alert-danger\">Recovery required</div>';");
    result.mascotCases.voicelabRecoveryAlert = read($('[data-pixel-art="mascot"]'));

    /* html.pa-hidden pauses both pixel-art and indeterminate textured progress bars. */
    openPage('script', "$('#script-progress').hidden = false; $('#btn-cancel-script').style.display = ''; $('#script-progress-bar').classList.add('tp-indeterminate');");
    setTheme('light');
    const paBefore = read($('[data-pixel-art="script"]')).playState;
    const barBefore = getComputedStyle($('#script-progress-bar'), '::before').animationPlayState;
    document.documentElement.classList.add('pa-hidden');
    const paPaused = read($('[data-pixel-art="script"]')).playState;
    const barPaused = getComputedStyle($('#script-progress-bar'), '::before').animationPlayState;
    document.documentElement.classList.remove('pa-hidden');
    const paAfter = read($('[data-pixel-art="script"]')).playState;
    const barAfter = getComputedStyle($('#script-progress-bar'), '::before').animationPlayState;
    result.hiddenPause = {paBefore, paPaused, paAfter, barBefore, barPaused, barAfter};

    setTheme('light');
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
    const setupTab = openTab('setup-tab'), beforeSetup = boxes(setupTab);
    $('[data-pixel-art="mascot"]').remove();
    const afterSetup = boxes(setupTab);
    result.plain.push(['mascot', beforeSetup.length, beforeSetup.filter((box, i) => box !== afterSetup[i]).length]);
} catch (error) { result.error = String(error.stack || error); }
parent.postMessage(result, '*');
'''


def get_styled_page(*, keep_head_script=False):
    page = re.sub(r'<script\b[^>]*src=[^>]*>.*?</script>|<link\b[^>]*>', '', INDEX, flags=re.S | re.I)
    if not keep_head_script:
        page = re.sub(r'<script>.*?</script>', '', page, flags=re.S | re.I)
    bootstrap = (STATIC / 'vendor/bootstrap-5.3.0/bootstrap.min.css').read_text(encoding='utf-8')
    others = ''.join((STATIC / f'css/{name}.css').read_text(encoding='utf-8') for name in ('phone-layout', 'advanced-intros', 'pc98-theme'))
    page = page.replace('<style>', f'<style>{bootstrap}</style><style>', 1)
    return page.replace('</head>', f'<style>{others}</style><style id="pixel-art">{CSS}</style></head>', 1)


def render_page(reduced_motion=False, widths=(1280, 1120, 1119, 390)):
    page = get_styled_page()
    checks = CHECKS.replace('__CASES__', json.dumps(CASES)).replace('__THEMES__', json.dumps(THEMES))
    page = page.replace('</body>', f'<script>{checks}</script></body>')
    results = render_frames([(width, page) for width in widths], reduced_motion)
    return {result['width']: result for result in results}


def render_frames(pages, reduced_motion=False):
    # An iframe gives the exact width, also below the smallest browser window.
    frames = ''.join(f'<iframe style="border:0;width:{width}px;height:900px" srcdoc="{html.escape(page, quote=True)}"></iframe>' for width, page in pages)
    collect = ("<script>const all = []; addEventListener('message', e => { all.push(e.data); if (all.length === %d) {"
               "const out = document.createElement('pre'); out.id = 'pixel-art-results'; out.textContent = JSON.stringify(all); document.body.append(out); } });</script>")
    with tempfile.TemporaryDirectory(prefix='pixel-art-page-') as directory:
        fixture = Path(directory) / 'page.html'
        fixture.write_text(f'<!DOCTYPE html><html><body>{collect % len(pages)}{frames}</body></html>', encoding='utf-8')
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
    return results


class RenderedPictureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pages = render_page()
        cls.still = render_page(reduced_motion=True, widths=(1280,))[1280]

    def test_each_state_of_the_page_has_its_picture(self):
        self.assertEqual({1280, 1120, 1119, 390}, set(self.pages))
        for width in (1280, 390):
            page = self.pages[width]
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

    def test_at_most_one_tab_picture_and_at_most_one_mover_at_a_time(self):
        for width in (1280, 390):
            page = self.pages[width]
            for case, got in zip(CASES, page['cases'], strict=True):
                with self.subTest(width=width, place=case[0], state=case[1]):
                    self.assertLessEqual(got['shown'], 1)
                    self.assertLessEqual(got['movers'], 1, got)

    def test_each_place_keeps_sharp_integer_pixel_size(self):
        for width in (1280, 390):
            page = self.pages[width]
            seen_places = set()
            for (place, state, _, expected), got in zip(CASES, page['cases'], strict=True):
                if got['off']:
                    continue
                seen_places.add(place)
                with self.subTest(width=width, place=place, state=state):
                    self.assertEqual('none', got['events'])
                    is_scene = isinstance(expected, tuple) and expected[0] in SCENE_KEYS
                    large_desktop = place in {'home', 'training'} or (place in {'script', 'preparer', 'voicelab'} and is_scene)
                    want = 128 if (place in {'casting', 'result'} or (width >= 768 and large_desktop)) else 64
                    self.assertEqual((want, want), (got['width'], got['height']))
            self.assertEqual({case[0] for case in CASES}, seen_places)

    def test_all_eight_themes_show_their_mascot_and_long_job_scene(self):
        for width in (1280, 390):
            page = self.pages[width]
            for theme, (mascot, m_frames, m_loops, m_play, scene, s_frames) in THEME_ART.items():
                with self.subTest(width=width, theme=theme):
                    got = page['themes'][theme]
                    ed = got['editor']
                    self.assertEqual(('microphone', True, 64), (ed['picture'], ed['visible'], ed['width']))
                    m = got['mascot']
                    self.assertEqual((mascot, True, m_loops, m_play, 64, 64, 'none', 'hidden', 'pixelated'),
                                     (m['picture'], m['visible'], m['loops'], m['movement'],
                                      m['width'], m['height'], m['events'], m['cut'], m['sharp']))
                    self.assertEqual(m_frames, round(m['strip'] / m['height']))
                    self.assertAlmostEqual(m_frames / 12.0, m['duration'], places=3)
                    self.assertLessEqual(m['duration'] * float(m['loops']), 5.0 + 1e-6)
                    sc = page['themesScene'][theme]
                    want_scene_size = 128 if width >= 768 else 64
                    self.assertEqual((scene, True, 'infinite', want_scene_size, want_scene_size),
                                     (sc['scene']['picture'], sc['scene']['visible'], sc['scene']['loops'],
                                      sc['scene']['width'], sc['scene']['height']))
                    self.assertEqual(s_frames, round(sc['scene']['strip'] / sc['scene']['height']))
                    self.assertEqual('0', sc['mascot']['loops'])
                    self.assertLessEqual(sc['movers'], 1)
            self.assertEqual(('archivist', 'pa-m-light', True),
                             (page['themeReset']['mascot']['picture'], page['themeReset']['mascot']['movement'],
                              page['themeReset']['mascot']['visible']))
            self.assertEqual(('engawa_veranda', True),
                             (page['themeReset']['scene']['picture'], page['themeReset']['scene']['visible']))

    def test_mascot_bounds_overflow_and_rules(self):
        for width in (1280, 1120):
            m = self.pages[width]['mascotCases']['setupIdle']
            with self.subTest(desktop_width=width):
                self.assertEqual('absolute', m['position'])
                self.assertGreaterEqual(m['left'], m['mainRight'] + 7.5)
                self.assertLessEqual(m['right'], width)
                self.assertLessEqual(m['scrollWidth'], width)
                self.assertAlmostEqual(m['mainTop'], m['top'], delta=1.5)
        for width in (1119, 390):
            m = self.pages[width]['mascotCases']['setupIdle']
            with self.subTest(narrow_width=width):
                self.assertEqual('static', m['position'])
                self.assertTrue(m['inside'], m)
                self.assertLessEqual(m['right'], width)
                self.assertLessEqual(m['scrollWidth'], width)
        mc = self.pages[1280]['mascotCases']
        self.assertEqual((True, '1'), (mc['setupIdle']['visible'], mc['setupIdle']['loops']))
        self.assertEqual((True, '0'), (mc['voicesNormal']['visible'], mc['voicesNormal']['loops']))
        self.assertEqual((True, '1'), (mc['voicesDrafts']['visible'], mc['voicesDrafts']['loops']))
        self.assertEqual((True, '0'), (mc['designerIdle']['visible'], mc['designerIdle']['loops']))
        for key in ('setupError', 'staleBanner', 'dangerToast', 'reportsLoadError', 'voicelabRecoveryAlert'):
            with self.subTest(error_case=key):
                self.assertFalse(mc[key]['visible'], mc[key])
        for key in ('voicesCastDeleteBtn', 'reportsOldFailedRun', 'voicelabMissingCheckIcon', 'voicelabOldFailure'):
            with self.subTest(non_error_text_danger=key):
                self.assertTrue(mc[key]['visible'], mc[key])

    def test_hidden_tab_class_pauses_pixel_art_and_indeterminate_bars(self):
        hp = self.pages[1280]['hiddenPause']
        self.assertEqual(('running', 'paused', 'running'), (hp['paBefore'], hp['paPaused'], hp['paAfter']))
        self.assertEqual(('running', 'paused', 'running'), (hp['barBefore'], hp['barPaused'], hp['barAfter']))

    def test_the_strip_moves_by_whole_frames_and_starts_again(self):
        for width in (1280, 390):
            page = self.pages[width]
            self.assertEqual(['home'] * 4 + ['result'] * 4, [row[0] for row in page['frames']])
            for place, count, frame, moved in page['frames']:
                with self.subTest(width=width, place=place, frame=frame):
                    self.assertAlmostEqual(frame % count, moved, places=3)

    def test_a_picture_shows_one_sharp_frame_and_pushes_nothing_aside(self):
        for width in (1280, 390):
            page = self.pages[width]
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
        m_still = self.still['mascotCases']['setupIdle']
        self.assertTrue(m_still['visible'])
        self.assertEqual('none', m_still['movement'])

    def test_without_the_stylesheet_the_page_is_as_before(self):
        for width in (1280, 390):
            page = self.pages[width]
            self.assertEqual({case[0] for case in CASES} | {'mascot'}, {place for place, _, _ in page['plain']})
            for place, elements, moved in page['plain']:
                with self.subTest(width=width, place=place):
                    self.assertGreater(elements, 20)
                    self.assertEqual(0, moved)


PREFERENCE_BOOT = r'''
const errors = [], writes = [];
addEventListener('error', event => errors.push(event.message));
// Each frame starts a new page with its own browser preferences.
Object.defineProperty(window, 'localStorage', {get() {
    if (mode === 'blocked') { throw new DOMException('Blocked', 'SecurityError'); }
    return {
        getItem(key) {
            if (key === 'alex-theme') { return 'cyberpunk'; }
            return key === 'alex-pixel-art' ? saved : null;
        },
        setItem(key, value) {
            if (mode === 'full') { throw new DOMException('Full', 'QuotaExceededError'); }
            writes.push([key, value]);
        },
    };
}});
'''

PREFERENCE_CHECKS = r'''
const result = {mode, width: innerWidth, beforeBody, errors, writes, views: {}};
try {
    const $ = selector => document.querySelector(selector);
    const tools = $('#setup-phone-tools'), toggle = $('#setup-pixel-toggle');
    if (toggle) {
        $('#setup-tab').style.display = '';
        result.disclosed = tools.open;
        tools.open = true;
        const label = toggle.labels[0], hint = document.getElementById(toggle.getAttribute('aria-describedby'));
        result.control = [tools.contains(toggle), toggle.form === null, toggle.type, toggle.getAttribute('role'),
                          toggle.defaultChecked, toggle.getClientRects().length > 0,
                          label.matches('label.form-check.form-switch'), label.textContent.trim(), hint?.textContent || ''];
        applyUiLocale('qps-ploc');
        result.pseudo = [label.textContent.trim(), hint?.textContent || '', getItemHelpText(toggle)];
        $('#setup-settings-search').value = 'pixel art mascots';
        renderSetupSettingsSearch();
        $('#setup-settings-results button')?.click();
        result.found = document.activeElement === toggle && $('#setup-settings-results').hidden;
        result.status = $('#setup-settings-search-status').textContent;
        applyUiLocale('en');

        $('#script-ingest-feedback').dataset.state = 'accepted';
        const slots = [...document.querySelectorAll('.pixel-art')];
        const snapshot = (tab, cancel) => ({
            checked: toggle.checked, off: document.documentElement.classList.contains('pa-off'),
            visible: slots.filter(e => e.getClientRects().length && getComputedStyle(e).visibility === 'visible')
                          .map(e => e.dataset.pixelArt).sort(),
            stopped: slots.every(e => {
                const slot = getComputedStyle(e), strip = getComputedStyle(e, '::before');
                return slot.visibility === 'hidden' && slot.pointerEvents === 'none' && strip.visibility === 'hidden'
                    && strip.backgroundImage === 'none' && strip.animationName === 'none' && !e.getAnimations({subtree: true}).length;
            }),
            layout: [$('#app-main'), tab, ...tab.querySelectorAll('*:not(.pixel-art)')].map(e => {
                const r = e.getBoundingClientRect();
                return [r.x, r.y, r.width, r.height];
            }),
            cancel: cancel && cancel.getClientRects().length && getComputedStyle(cancel).visibility === 'visible',
            picture: getComputedStyle($('[data-pixel-art="result"]'), '::before').backgroundImage,
            bar: getComputedStyle($('#lora-progress-bar .tp-fill')).animationName,
            state: $('#script-ingest-feedback').dataset.state,
        });
        const exercise = (name, tab, cancel = null) => {
            tab.style.display = '';
            if (cancel) { cancel.style.display = ''; }
            // The settings search asked for styles inside closed <details>. Chromium 156 then reports
            // [0, 0, 0, 0] for the first box there, once (#4440). This read takes that wrong answer.
            snapshot(tab, cancel);
            const start = snapshot(tab, cancel);
            label.click();
            const changed = snapshot(tab, cancel);
            toggle.click();
            result.views[name] = {start, changed, restored: snapshot(tab, cancel)};
            if (cancel) { cancel.style.display = 'none'; }
            tab.style.display = 'none';
        };
        exercise('setup', $('#setup-tab'));
        $('#lora-progress-section').style.display = 'block';
        $('#lora-progress-bar').classList.add('tp-indeterminate');
        exercise('training', $('#training-tab'), $('#btn-lora-cancel'));
        exercise('result', $('#audio-tab'));
        exercise('merge', $('#audio-tab'), $('#btn-cancel-merge'));
        $('#audio-empty-state').hidden = true;
        $('#audio-player-container').style.display = 'block';
        $('#m4b-options').classList.add('show');
        exercise('export', $('#audio-tab'), $('#m4b-cancel-btn'));
        $('#readalong-options').open = true;
        exercise('readalong', $('#audio-tab'), $('#readalong-cancel-btn'));
    }
} catch (error) { result.error = String(error.stack || error); }
parent.postMessage(result, '*');
'''


def render_preferences():
    page = get_styled_page(keep_head_script=True)
    bars = (STATIC / 'css/progress-bars.css').read_text(encoding='utf-8')
    page = page.replace('<style id="pixel-art">', f'<style>{bars}</style><style id="pixel-art">')
    page = page.replace('</head>', '<script>const beforeBody = document.documentElement.classList.contains("pa-off");</script></head>')
    # Run the real Setup script without the unrelated locale selector's network preload.
    scripts = ["document.getElementById('setup-ui-locale').remove();"]
    for file, name in [('core', 'setLocalStorageValue'), ('core', 'openConfigField'), ('kishirika-system-stats', 'applySystemStatusText')]:
        if file == 'core':
            from tests.frontend_source import read_core_source
            source = read_core_source(STATIC)
        else:
            source = (STATIC / f'js/app-{file}.js').read_text(encoding='utf-8')
        start = source.index(f'function {name}(')
        scripts.append(source[start:source.index('\n        }', start) + 10])
    scripts.extend((STATIC / f'js/app-{name}.js').read_text(encoding='utf-8')
                   for name in ('i18n', 'phone-layout', 'help', 'settings'))
    scripts.append(PREFERENCE_CHECKS)
    page = page.replace('</body>', ''.join(f'<script>{script}</script>' for script in scripts) + '</body>')
    frames = []
    for width, mode, saved in [(1280, 'default', None), (390, 'reload', 'false'), (1280, 'blocked', None), (390, 'full', '0')]:
        bootstrap = f'const mode = "{mode}", saved = {json.dumps(saved)};\n{PREFERENCE_BOOT}'
        frames.append((width, page.replace('<head>', f'<head><script>{bootstrap}</script>')))
    return {row['mode']: row for row in render_frames(frames)}


class PixelPreferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pages = render_preferences()

    def test_switch_and_finder_use_the_original_local_control(self):
        for mode, page in self.pages.items():
            with self.subTest(mode=mode):
                self.assertIn('control', page)
                self.assertEqual(mode in ('default', 'blocked'), page['disclosed'])
                self.assertEqual([True, True, 'checkbox', 'switch', True, True, True, 'Show pixel art and theme mascots'],
                                 page['control'][:-1])
                for word in ('theme', 'mascot', 'scenes', 'browser', 'jobs', 'saved books'):
                    self.assertIn(word, page['control'][-1].lower())
                self.assertTrue(all(text.startswith('[') for text in page['pseudo']))
                self.assertTrue(page['found'])
                self.assertEqual('', page['status'])

    def test_switch_hides_and_restores_pictures_without_affecting_progress(self):
        pictures = {'result': 'headphones', 'merge': 'soundconsole', 'export': 'audiocassette', 'readalong': 'subtitles'}
        for mode, page in self.pages.items():
            off = mode in ('reload', 'full')
            with self.subTest(mode=mode):
                self.assertEqual([], page['errors'])
                self.assertEqual(off, page['beforeBody'])
                expected = {'default': ['false', 'true'], 'reload': ['true', 'false']}
                self.assertEqual([['alex-pixel-art', value] for value in expected.get(mode, [])] * len(page['views']), page['writes'])
            for name, view in page['views'].items():
                with self.subTest(mode=mode, view=name):
                    self.assertEqual(view['start'], view['restored'])
                    for state, hidden in [(view['start'], off), (view['changed'], not off)]:
                        self.assertEqual((not hidden, hidden, hidden), (state['checked'], state['off'], state['stopped']))
                        self.assertEqual('accepted', state['state'])
                        if name in ('training', 'merge', 'export', 'readalong'):
                            self.assertTrue(state['cancel'])
                        if name == 'training':
                            self.assertEqual('tp-craft-shuttle', state['bar'])
                        if hidden:
                            self.assertEqual([], state['visible'])
                        elif name in pictures:
                            self.assertIn('result', state['visible'])
                            self.assertIn('/' + pictures[name] + '.png', state['picture'])
                        else:
                            self.assertEqual(['mascot', 'training'] if name == 'training' else ['mascot'], state['visible'])

    def test_switch_preserves_layout_in_setup_training_and_result(self):
        self.assertEqual({390, 1280}, {page['width'] for page in self.pages.values()})
        for mode, page in self.pages.items():
            self.assertEqual({'setup', 'training', 'result', 'merge', 'export', 'readalong'}, set(page['views']))
            for name, view in page['views'].items():
                with self.subTest(mode=mode, width=page['width'], view=name):
                    self.assertEqual(view['start']['layout'], view['changed']['layout'])

    @given(st.one_of(st.none(), st.text()))
    @example('0')
    @example('false')
    @example('False')
    @example('true')
    @example('')
    def test_only_explicit_off_values_hide_art_before_the_body(self, stored):
        head = INDEX.split('</head>')[0]
        script = re.search(r'<script>(.*?)</script>', head, re.S)[1]
        probe = r'''
const stored = JSON.parse(process.argv[1]);
const document = {documentElement: {classList: new Set(), setAttribute() {}}};
const localStorage = {getItem(key) {
    if (key !== 'alex-pixel-art') { throw Error('unavailable'); }
    return stored;
}};
'''
        probe += script + "\nconsole.log(document.documentElement.classList.has('pa-off'));"
        result = subprocess.run(['node', '-e', probe, json.dumps(stored)], capture_output=True, text=True, timeout=15)
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertEqual(str(stored in ('false', '0')).lower(), result.stdout.strip())


class VisibilityHookJsTests(unittest.TestCase):
    def test_app_core_visibilitychange_toggles_pa_hidden(self):
        start = CORE_JS.index('function syncPageHiddenAnimationClass()')
        snippet = CORE_JS[start:]
        script = r"""
const assert = require('assert'), vm = require('vm');
const classes = new Set();
const listeners = {};
const ctx = {
  document: {
    hidden: false,
    documentElement: {
      classList: {
        toggle(name, force) { if (force) { classes.add(name); } else { classes.delete(name); } },
      },
    },
    addEventListener(type, fn) { listeners[type] = fn; },
  },
};
vm.createContext(ctx);
vm.runInContext(process.argv[1], ctx);
assert.strictEqual(typeof listeners.visibilitychange, 'function');
assert.strictEqual(classes.has('pa-hidden'), false);
ctx.document.hidden = true;
listeners.visibilitychange();
assert.strictEqual(classes.has('pa-hidden'), true);
ctx.document.hidden = false;
listeners.visibilitychange();
assert.strictEqual(classes.has('pa-hidden'), false);
const hiddenClasses = new Set();
const hiddenCtx = {
  document: {
    hidden: true,
    documentElement: {
      classList: {
        toggle(name, force) { if (force) { hiddenClasses.add(name); } else { hiddenClasses.delete(name); } },
      },
    },
    addEventListener() {},
  },
};
vm.createContext(hiddenCtx);
vm.runInContext(process.argv[1], hiddenCtx);
assert.strictEqual(hiddenClasses.has('pa-hidden'), true);
"""
        proc = subprocess.run(['node', '-e', script, snippet], capture_output=True, text=True, timeout=15)
        self.assertEqual(0, proc.returncode, proc.stderr or proc.stdout)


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
        expected_places = {case[0] for case in CASES} | {'mascot'}
        self.assertEqual([f'<span class="pixel-art" data-pixel-art="{place}" aria-hidden="true"></span>'
                          for place in re.findall(r'data-pixel-art="(\w+)"', INDEX)], slots)
        self.assertCountEqual(expected_places, re.findall(r'data-pixel-art="(\w+)"', INDEX))
        self.assertEqual(expected_places, set(re.findall(r'\[data-pixel-art="(\w+)"\]', RULES)))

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
                       '<i class="fas fa-times text-danger me-1"></i>', "root.classList.toggle('pa-hidden', Boolean(document.hidden))"):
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
