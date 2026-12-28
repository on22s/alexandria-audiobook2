// What the Voices page sends when it saves (#3658). app-core.js draws the real
// cards, their inputs are read back as a browser reads them, and the real
// collectVoiceConfig() builds the save.
// argv: app-core.js. stdin: {voices, models, steps: [{card: {input class: value}}], switched}.
// stdout: one save for each step. Edits stay on the page for the steps after them.
// switched: every card is set to another type of voice and back before the first save.
// refresh: exercise the asynchronous loader and save queue against a test server instead.
const fs = require('fs'), path = require('path'), vm = require('vm');
const source = fs.readFileSync(process.argv[2], 'utf8');
const {voices, models, steps, switched, refresh} = JSON.parse(fs.readFileSync(0, 'utf8'));
const cards = [];
const context = {console, document: {querySelectorAll: () => cards, getElementById: () => null},
    localStorage: {getItem: () => null, setItem() {}, removeItem() {}},
    getLocalAudioUrl: String, renderStyleTimeline: () => '',
    AVAILABLE_VOICES: JSON.parse(source.match(/const AVAILABLE_VOICES = (\[[^\]]+\])/)[1]),
    _loraModelsCache: models, _cloneVoicesCache: [], _designedVoicesCache: [],
    _voicesNames: voices.map(row => row.name),
    _voicesByName: Object.fromEntries(voices.map(row => [row.name, row]))};
context.window = context;
vm.createContext(context);
vm.runInContext(fs.readFileSync(path.join(path.dirname(process.argv[2]), 'app-i18n.js'), 'utf8'), context);
for (const [first, last] of [
    ['// Voice roster dropdowns:', '// End voice roster dropdowns.'],
    ['function escapeHtml(', '// Parse a numeric input'],
    ['function getVoiceCandidateMarkup(', '// One look for every Voices-tab preview button'],
    ['function suggestEnsembleMembers(', 'function showVoiceTypeOptions('],
    ['function getTraitBadgeHtml(', '// Suggest members'],
    ['function getLoraModelsById(', 'async function suggestVoices('],
    ['function collectVoiceConfig()', 'function onVoiceReadyChange(']
]) {
    const start = source.indexOf(first), end = source.indexOf(last, start);
    if (start < 0 || end < 0) { throw new Error(`app-core.js moved: ${first}`); }
    vm.runInContext(source.slice(start, end), context);
}

const entities = {amp: '&', lt: '<', gt: '>', quot: '"', '#39': "'", '#039': "'"};
const decode = text => text.replace(/&(amp|lt|gt|quot|#0?39);/g, (_, name) => entities[name]);
const getAttribute = (tag, name) => decode(tag.match(new RegExp(`\\s${name}="([^"]*)"`))?.[1] ?? '');
const hasAttribute = (tag, name) => new RegExp(`\\s${name}(?=[\\s=/>]|$)`).test(tag.replace(/"[^"]*"/g, '""'));
const TAG = '((?:[^>"]|"[^"]*")*)>';
function getFields(html) {
    const inputs = new RegExp(`<input\\b${TAG}|<(select|textarea)\\b${TAG}([\\s\\S]*?)</\\2>`, 'g');
    return [...html.matchAll(inputs)].map(([, input, tag, other, body]) => {
        const attributes = input ?? other;
        const type = getAttribute(attributes, 'type');
        let value = getAttribute(attributes, 'value').replace(/[\r\n]/g, '');  // one line only
        if (type === 'number' && !/^-?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?$/i.test(value)) {
            value = '';  // a browser empties a number box that doesn't hold a plain number
        }
        let optionValues;
        if (tag === 'select') {
            const options = [...body.matchAll(new RegExp(`<option\\b${TAG}`, 'g'))].map(match => match[1]);
            optionValues = options.map(option => ({value: getAttribute(option, 'value')}));
            const chosen = options.findLast(option => hasAttribute(option, 'selected'))
                ?? options.find(option => !hasAttribute(option, 'disabled'));
            value = chosen === undefined ? '' : getAttribute(chosen, 'value');
        } else if (tag === 'textarea') {
            value = decode(body).replace(/\r\n?/g, '\n').replace(/^\n/, '');
        }
        return {type, value, dataset: {}, options: optionValues,
            disabled: hasAttribute(attributes, 'disabled'), checked: hasAttribute(attributes, 'checked'),
            classes: getAttribute(attributes, 'class').split(/\s+/)};
    });
}

function renderCards(markup) {
    cards.length = 0;
    for (const html of markup.split(/(?=<div class="card voice-card)/).slice(1)) {
        const opening = html.slice(0, html.indexOf('>'));
        const dataset = {voice: getAttribute(opening, 'data-voice'), version: getAttribute(opening, 'data-version')};
        const fields = getFields(html);
        for (const [index, field] of fields.entries()) {
            field.replaceWith = replacement => { fields[index] = replacement; };
        }
        const find = selector => {
            const [name, checked] = selector.slice(1).split(':');
            return fields.filter(field => field.classes.includes(name) && (!checked || field.checked));
        };
        cards.push({dataset, querySelector: selector => find(selector)[0] ?? null, querySelectorAll: find});
    }
}
if (refresh) {
    require('./voice_refresh_save.cjs')(context, source, cards, renderCards, refresh)
        .then(result => process.stdout.write(JSON.stringify(result)))
        .catch(error => { console.error(error); process.exitCode = 1; });
    return;
}
renderCards(context.getStateVoiceCardsMarkup(voices, 'b'.repeat(64)));
function edit(card, name, value) {
    const inputs = card.querySelectorAll('.' + name);
    if (!inputs.length) { throw new Error(`no such input: ${name}`); }
    for (const input of inputs) {
        if (input.type === 'radio') { input.checked = input.value === value; }
        else if (input.type === 'checkbox') { input.checked = value.includes(input.value); }
        else { input.value = value; }
    }
}
if (switched) {
    const types = cards.map(card => card.querySelector('.voice-type:checked').value);
    cards.forEach((card, index) => edit(card, 'voice-type', types[index] === 'design' ? 'custom' : 'design'));
    context.collectVoiceConfig();
    cards.forEach((card, index) => edit(card, 'voice-type', types[index]));
}
process.stdout.write(JSON.stringify(steps.map(edits => {
    for (const card of cards) {
        for (const [name, value] of Object.entries(edits[card.dataset.version || card.dataset.voice] ?? {})) {
            edit(card, name, value);
        }
    }
    return JSON.parse(JSON.stringify(context.collectVoiceConfig()));
})));
