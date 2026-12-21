// What the Voices page sends when it saves (#3658). app-core.js draws the real
// cards, their inputs are read back as a browser reads them, and the real
// collectVoiceConfig() builds the save.
// argv: app-core.js. stdin: {voices, models, edits: {card: {input class: value}}}.
const fs = require('fs'), path = require('path'), vm = require('vm');
const source = fs.readFileSync(process.argv[2], 'utf8');
const {voices, models, edits} = JSON.parse(fs.readFileSync(0, 'utf8'));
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
        let value = getAttribute(attributes, 'value').replace(/[\r\n]/g, '');  // one line only
        if (getAttribute(attributes, 'type') === 'number' && !/^-?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?$/i.test(value)) {
            value = '';  // a browser empties a number box that doesn't hold a plain number
        }
        if (tag === 'select') {
            const options = [...body.matchAll(new RegExp(`<option\\b${TAG}`, 'g'))].map(match => match[1]);
            const chosen = options.findLast(option => hasAttribute(option, 'selected'))
                ?? options.find(option => !hasAttribute(option, 'disabled'));
            value = chosen === undefined ? '' : getAttribute(chosen, 'value');
        } else if (tag === 'textarea') {
            value = decode(body).replace(/\r\n?/g, '\n').replace(/^\n/, '');
        }
        return {value, checked: hasAttribute(attributes, 'checked'),
            classes: getAttribute(attributes, 'class').split(/\s+/)};
    });
}

const markup = context.getStateVoiceCardsMarkup(voices, 'b'.repeat(64));
for (const html of markup.split(/(?=<div class="card voice-card)/).slice(1)) {
    const opening = html.slice(0, html.indexOf('>'));
    const dataset = {voice: getAttribute(opening, 'data-voice'), version: getAttribute(opening, 'data-version')};
    const fields = getFields(html);
    const find = selector => {
        const [name, checked] = selector.slice(1).split(':');
        return fields.filter(field => field.classes.includes(name) && (!checked || field.checked));
    };
    const card = {dataset, querySelector: selector => find(selector)[0] ?? null, querySelectorAll: find};
    for (const [name, value] of Object.entries(edits[dataset.version || dataset.voice] ?? {})) {
        card.querySelector('.' + name).value = value;
    }
    cards.push(card);
}
process.stdout.write(JSON.stringify(context.collectVoiceConfig()));
