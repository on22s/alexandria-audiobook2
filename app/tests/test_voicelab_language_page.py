"""The real Voice Lab and Training page scripts, fed by the real routes, in every UI language (#3857)."""

import json
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

from voicelab_language import PROBES_BY_LANGUAGE
from tests.test_ui_help_js import DOM_FIXTURE
from tests.voicelab_language_support import (ENGLISH, GERMAN, JAPANESE, POLISH, UNCLEAR, LanguageLab, get_rows,
                                             write_dataset_zip)

STATIC = Path(__file__).resolve().parents[1] / "static"
LOCALES = ("en", "es-419", "ja", "zh-CN")

PAGE = DOM_FIXTURE + r'''
const input = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
let catalog = input.catalogs.en, locale = 'en';
context.window = context;
context.getIntlUiLocale = () => locale;
context.t = (key, english, values = {}) => {
  assert.strictEqual(input.catalogs.en[key], english, key);
  assert.ok(catalog[key], `${locale}: ${key}`);
  return catalog[key].replace(/\{(\w+)\}/g, (_all, name) => { assert.ok(name in values, `${key}: ${name}`); return String(values[name]); });
};
const toasts = [], requests = [], posts = [];
Object.assign(context, {
  _makePauseResumeHandler: () => () => {}, _resetPauseBtn() {}, taskStatusLabel: status => status, getUserReviewLabel: String,
  showToast: message => toasts.push(message), showActionError: (_title, error) => { throw error; }, describeApiError: String,
  getActionErrorMessage: (_title, error) => { throw error; }, showConfirm: async () => false, cancelTask() {},
  localStorage: {getItem: () => null, setItem() {}}, encodeURIComponent, console,
});
Object.defineProperty(Element.prototype, 'innerHTML', {get() { return this._html ?? ''; }, set(html) { this._html = String(html); }});
Object.defineProperty(Element.prototype, 'checked', {get() { return this.attrs.checked !== undefined; }, set(on) { if (on) { this.attrs.checked = ''; } else { delete this.attrs.checked; } }});
Element.prototype.replaceChildren = function(...nodes) { [...this.children].forEach(node => node.remove()); nodes.forEach(node => this.appendChild(node)); };
const nativeQuery = document.querySelectorAll;
document.querySelectorAll = selector => selector === '.vl-stage:checked' ? nativeQuery('.vl-stage').filter(box => box.checked) : nativeQuery(selector);
const add = (tag, id, value = '', attrs = {}) => {
  const element = body.appendChild(new Element(tag, {id, ...attrs})); element.value = value; return element;
};
const text = html => html.replace(/<[^>]*>/g, '').replace(/&quot;/g, '"').replace(/&#39;/g, "'").replace(/&amp;/g, '&');
for (const id of ['vl-inspect', 'vl-preflight', 'voicelab-status', 'lora-datasets-list', 'lora-datasets-refresh-status',
                  'lora-models-list', 'lora-models-refresh-status', 'lora-test-form', 'lora-train-status', 'lora-progress-section']) { add('div', id); }
for (const id of ['lora-datasets-refresh-retry', 'lora-models-refresh-retry', 'btn-vl-start', 'btn-vl-pause', 'btn-vl-cancel',
                  'btn-lora-train', 'btn-lora-cancel']) { add('button', id); }
const folder = add('input', 'vl-zips_dir', '/data/zips');
const fallback = add('select', 'vl-language'), hint = add('div', 'vl-language-hint');
const details = add('details', 'vl-language-datasets', '', {hidden: ''}), list = add('ul', 'vl-language-list');
const dedup = add('input', 'vl-stage-dedup', 'dedup', {class: 'vl-stage', checked: ''});
add('input', 'vl-stage-train', 'train', {class: 'vl-stage', checked: ''});
add('select', 'vl-device', 'cpu'); add('input', 'vl-name-apply'); add('input', 'vl-name-overwrite');
for (const [id, value] of [['vl-target-loss', '4.15'], ['vl-max-epochs', '6'], ['vl-lora-r', '64'], ['vl-candidate-checkpoints', '0']]) { add('input', id, value); }
const dataset = add('select', 'lora-dataset-select'), language = add('select', 'lora-language'), trainHint = add('div', 'lora-language-hint');
for (const [id, value] of [['lora-adapter-name', 'Voice'], ['lora-epochs', '1'], ['lora-lr', '1'], ['lora-batch-size', '1'], ['lora-rank', '1'],
                           ['lora-alpha', '1'], ['lora-grad-accum', '1']]) { add('input', id, value); }
context.API = {
  get: async url => {
    requests.push(url);
    if (url.startsWith('/api/voicelab/inspect')) {
      const languages = url.includes('other') ? input.other : url.includes('dedup=true') ? input.sources : input.deduped;
      return {zips_dir: url.includes('other') ? '/other' : '/data/zips', narrator_count: 2, deduped_exists: true, deduped_count: 2, manifest: {}, quality: {}, languages};
    }
    if (url === '/api/lora/datasets') { return input.training; }
    if (url === '/api/lora/models') { return input.voices; }
    return {backups: []};
  },
  post: async (url, sent) => { posts.push([url, JSON.parse(JSON.stringify(sent))]); return url.endsWith('/preflight') ? input.preflight : {}; },
};
context.pollLoraTraining = () => {};
for (const file of input.scripts) { vm.runInContext(fs.readFileSync(file, 'utf8'), context); }
context.pollLoraTraining = () => {};

const words = node => node.textContent + node.children.map(child => ' ' + words(child)).join('');
const rowOf = name => list.children.find(row => row.children[0].textContent === `${name}/book.zip`);
const selectOf = name => rowOf(name).children.find(node => node.tagName === 'SELECT');
const label = code => vm.runInContext(`trainingLanguageLabel(${JSON.stringify(code)})`, context);
const RAW = /\b(english|german|japanese|pl|not_tested|uncertain|contradicted|unknown_name|conflict)\b/;
const counted = (code, count) => context.t('voicelab.language.with-detail', '{label} ({count})', {label: label(code), count});
const plain = value => JSON.parse(JSON.stringify(value ?? null));

(async () => {
  for (locale of input.locales) {
    catalog = input.catalogs[locale];
    folder.value = '/data/zips'; dedup.checked = true; fallback.value = ''; details.open = false;
    context.onVoicelabDatasetLanguage('labelled/book.zip', '');
    context.onVoicelabDatasetLanguage('german/book.zip', '');

    // Every dataset is listed with its language in the user's words, and the open ones are asked for by name.
    await context.voicelabInspect();
    assert.strictEqual(requests.at(-1), '/api/voicelab/inspect?zips_dir=%2Fdata%2Fzips&dedup=true');
    assert.strictEqual(details.hidden, false); assert.strictEqual(details.open, true);
    assert.ok(selectOf('german').children[0].textContent.includes(label('german')));
    assert.strictEqual(selectOf('german').children.length, 12, 'the ten languages, Auto and the dataset itself');
    assert.ok(selectOf('german').getAttribute('aria-label').includes('german/book.zip'));
    assert.ok(selectOf('polish').children[0].textContent.includes(label('pl')), words(rowOf('polish')));
    assert.ok(words(rowOf('trained')).includes(label('english')) && !selectOf('trained'), 'a finished voice cannot be changed');
    for (const name of ['different', 'labelled', 'unknown']) { assert.ok(hint.textContent.includes(`${name}/book.zip`), hint.textContent); }
    assert.ok(hint.textContent.includes(label('german')) && hint.textContent.includes(label('english')), 'why it asks: ' + hint.textContent);
    assert.ok(hint.className.includes('warning'));
    assert.ok(!RAW.test(hint.textContent), hint.textContent); assert.ok(!RAW.test(words(selectOf('polish'))), words(selectOf('polish')));
    if (locale === 'en') { assert.ok(hint.textContent.includes('1 more'), hint.textContent); }
    assert.deepStrictEqual(plain(context.getVoicelabRequest().dataset_languages), null);

    // One dataset at a time: the choice is sent for that one only, and its question goes away.
    const choose = (name, value) => { selectOf(name).value = value; selectOf(name).onchange(); };
    choose('labelled', 'japanese');
    assert.ok(!hint.textContent.includes('labelled/book.zip') && hint.textContent.includes('unsure/book.zip'), hint.textContent);
    choose('german', 'auto');
    assert.deepStrictEqual(plain(context.getVoicelabRequest().dataset_languages), {'labelled/book.zip': 'japanese', 'german/book.zip': 'auto'});
    await context.voicelabInspect();
    assert.deepStrictEqual(['labelled', 'german', 'polish'].map(name => selectOf(name).value), ['japanese', 'auto', ''], 'the list keeps the choices');

    // The upper choice is for the open ones only, and says so.
    fallback.value = 'german'; context.onVoicelabLanguage();
    assert.ok(hint.className.includes('muted'));
    assert.ok(hint.textContent.includes('unsure/book.zip') && !hint.textContent.includes('labelled/book.zip') && !hint.textContent.includes('polish'));
    assert.strictEqual(context.getVoicelabRequest().language, 'german');
    for (const name of ['unsure', 'different', 'unknown']) { choose(name, 'english'); }
    assert.ok(hint.textContent.includes(counted('english', 5)) && hint.textContent.includes(label('pl')) && !RAW.test(hint.textContent), hint.textContent);

    // The check answers in the same words. The list then belongs to the folder that was checked.
    const before = requests.length;
    await context.startVoicelab();
    const box = document.getElementById('vl-preflight').innerHTML;
    assert.ok(text(box).includes('labelled/book.zip') && !RAW.test(text(box)), text(box));
    assert.ok(text(box).includes(counted('pl', 1)), 'the check names the languages: ' + text(box));
    assert.ok(requests.length > before, 'open questions are listed again');
    await new Promise(resolve => setImmediate(resolve));

    // Without the dedup stage the deduplicated ZIPs are trained: other names, so earlier choices are gone.
    dedup.checked = false;
    await context.voicelabInspect();
    assert.strictEqual(requests.at(-1), '/api/voicelab/inspect?zips_dir=%2Fdata%2Fzips');
    assert.strictEqual(context.getVoicelabRequest().dataset_languages, undefined);
    dedup.checked = true;

    // A replaced ZIP is another dataset: the choice for the old one is gone.
    await context.voicelabInspect();
    choose('unsure', 'japanese');
    const sources = input.sources;
    input.sources = {...sources, datasets: sources.datasets.map(row => row.dataset === 'unsure/book.zip' ? {...row, source: 'recorded', dataset_language: 'german', training_language: 'german'} : row)};
    await context.voicelabInspect();
    assert.strictEqual(context.getVoicelabRequest().dataset_languages, undefined);
    input.sources = sources;

    // A choice belongs to its folder, even when another folder has a ZIP of the same name.
    await context.voicelabInspect();
    choose('unsure', 'japanese');
    folder.value = '/other';
    assert.strictEqual(context.getVoicelabRequest().dataset_languages, undefined);
    await context.voicelabInspect();
    assert.strictEqual(context.getVoicelabRequest().dataset_languages, undefined);
    assert.strictEqual(selectOf('unsure').value, '');

    // Training tab: the language comes from the dataset, a choice counts for that dataset only.
    dataset.value = 'polish'; language.value = ''; trainHint.textContent = '';
    await context.loadLoraDatasets();
    assert.ok(trainHint.textContent.includes(label('pl')), 'a dataset that was selected before the list came');
    const pick = name => { dataset.value = name; dataset.onchange(); };
    pick('polish');
    assert.ok(trainHint.textContent.includes(label('pl')) && !RAW.test(trainHint.textContent));
    pick('labelled');
    assert.ok(trainHint.className.includes('warning') && trainHint.textContent.includes(label('german')), trainHint.textContent);
    toasts.length = posts.length = 0;
    await context.startLoraTraining();
    assert.deepStrictEqual([toasts, posts], [[trainHint.textContent], []]);
    language.value = 'german'; language.onchange();
    assert.ok(trainHint.className.includes('muted'), 'the question goes away after the choice');
    await context.loadLoraDatasets();
    assert.strictEqual(language.value, 'german', 'a refresh keeps the choice');
    pick('german');
    assert.strictEqual(language.value, '', 'a choice is not carried to another dataset');
    language.value = 'japanese'; language.onchange();
    assert.ok(trainHint.textContent.includes(label('german')) && trainHint.textContent.includes(label('japanese')));
    const everyDataset = input.training;
    input.training = everyDataset.filter(row => row.dataset_id !== 'german'); dataset.value = '';
    await context.loadLoraDatasets();
    assert.deepStrictEqual([language.value, trainHint.textContent], ['', ''], 'the choice goes away with its dataset');
    input.training = everyDataset; await context.loadLoraDatasets(); pick('german');
    language.value = ''; language.onchange();
    await context.startLoraTraining();
    assert.strictEqual(posts.at(-1)[1].language, '', 'the server reads the dataset');

    // The list of voices: a word for every result, and what to set before the voice speaks in a book.
    await context.loadLoraModels();
    const voices = document.getElementById('lora-models-list').innerHTML.split('<tr').slice(2);
    const german = voices.find(row => row.includes('german_book')), polish = voices.find(row => row.includes('polish_book')), english = voices.find(row => row.includes('trained_book'));
    const note = language => context.t('training.adapter.language-note', input.catalogs.en['training.adapter.language-note'], language);
    assert.ok(text(german).includes(note({language: label('german'), setting: label('german')})), text(german));
    assert.ok(text(polish).includes(note({language: label('pl'), setting: catalog['setup.tts.tts-language.option.auto']})), text(polish));
    assert.ok(!text(english).includes(note({language: label('english'), setting: label('english')})));
    assert.ok(text(german).includes(catalog['training.evaluation.pass']) && text(polish).includes(catalog['training.evaluation.not-tested']));
    assert.ok(!text(polish).includes('not_tested') && !text(polish).includes('historical'), text(polish));
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
'''


class VoiceLabLanguagePageTests(unittest.TestCase):
    def test_the_menus_start_without_a_language(self):
        html = (Path(__file__).parent.parent / "static/index.html").read_text(encoding="utf-8")
        for menu in ("lora-language", "vl-language"):
            with self.subTest(menu=menu):
                options = html.split(f'id="{menu}"', 1)[1].split("</select>", 1)[0]
                self.assertEqual([""], re.findall(r'<option value="([^"]*)" selected', options))
                self.assertEqual({"", "auto", *PROBES_BY_LANGUAGE}, set(re.findall(r'<option value="([^"]*)"', options)))

    def test_the_page_shows_and_sends_the_language_of_each_dataset(self):
        lab = LanguageLab(self)
        rows = {"english": get_rows((ENGLISH, "en")), "german": get_rows((GERMAN, "de")),
                "polish": get_rows((POLISH, "pl")), "unsure": get_rows((UNCLEAR, None)),
                "different": get_rows((ENGLISH, "en"), (JAPANESE, "ja")), "unknown": get_rows((ENGLISH, "klingon")),
                "labelled": get_rows((GERMAN, "en")), "trained": get_rows((GERMAN, "de"))}
        for name, metadata in rows.items():
            write_dataset_zip(lab.zips / name / "book.zip", metadata)
            write_dataset_zip(lab.datasets / f"{name}.zip", metadata)
            with lab.batch.zipfile.ZipFile(lab.datasets / f"{name}.zip") as archive:
                archive.extractall(lab.datasets / name)
        lab.add_finished_voice("trained/book.zip", language="english")
        lab.dedup()
        data = {"sources": lab.inspect(dedup=True), "deduped": lab.inspect(dedup=False),
                "preflight": lab.get_preflight(stages=["dedup", "train"]),
                "training": lab.client.get("/api/lora/datasets").json()}
        self.assertEqual(1, lab.run_batch())
        lab.evaluate()
        data["voices"] = lab.client.get("/api/lora/models").json()
        self.assertEqual(4, len(data["voices"]))
        data["other"] = data["sources"]
        data["locales"] = LOCALES
        data["catalogs"] = {locale: json.loads((STATIC / "i18n" / f"ui.{locale}.json").read_text(encoding="utf-8"))
                            for locale in LOCALES}
        data["scripts"] = [str(STATIC / "js" / name) for name in ("app-training.js", "app-voicelab.js")]
        with tempfile.TemporaryDirectory() as folder:
            script, payload = Path(folder, "page.js"), Path(folder, "input.json")
            script.write_text(PAGE, encoding="utf-8")
            payload.write_text(json.dumps(data), encoding="utf-8")
            result = subprocess.run(["node", str(script), str(payload)], capture_output=True, text=True,
                                    encoding="utf-8", timeout=60)
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
