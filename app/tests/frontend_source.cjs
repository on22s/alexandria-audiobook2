// The two unchanged neighbours delimit the core scripts in the page.
// Accept only the project's exact classic tags. Filtering for good tags
// alone would silently drop an async, deferred or unversioned part.
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const STATIC = path.join(__dirname, '..', 'static');

function getCorePartNames(html) {
    const page = html.replace(/<!--[\s\S]*?-->/g, '');
    const before = '<script src="/static/js/app-script-recovery.js?v=__APP_BUILD__"></script>';
    const after = '<script src="/static/js/app-ui-followups.js?v=__APP_BUILD__"></script>';
    const start = page.indexOf(before);
    const end = page.indexOf(after);
    if (start < 0 || end <= start || start !== page.lastIndexOf(before) || end !== page.lastIndexOf(after)) {
        throw new Error('Missing, repeated or reversed core script boundaries');
    }
    const block = page.slice(start + before.length, end);
    const tag = /<script src="\/static\/js\/([\w-]+\.js)\?v=__APP_BUILD__"><\/script>/g;
    const names = Array.from(block.matchAll(tag), match => match[1]);
    if (block.replace(tag, '').trim() || names[0] !== 'app-core.js' || new Set(names).size !== names.length) {
        throw new Error('Invalid core script tags or order');
    }
    return names;
}

function readParts(staticDir) {
    const html = fs.readFileSync(path.join(staticDir, 'index.html'), 'utf8');
    return getCorePartNames(html).map(name => {
        const filename = path.join(staticDir, 'js', name);
        const source = fs.readFileSync(filename, 'utf8');
        if (!source.trim()) {
            throw new Error('Empty core script ' + name);
        }
        return { filename, source };
    });
}

function readCoreSource(staticDir = STATIC) {
    return readParts(staticDir).map(part => part.source).join('');
}

function extractSection(source, start, end, offset = 0) {
    if (![start, end].every(value => typeof value === 'string' && value.length)
        || !Number.isInteger(offset) || offset < 0) {
        throw new Error('Invalid section markers or offset');
    }
    const first = source.indexOf(start, offset);
    const last = source.indexOf(end, first + start.length);
    if (first < 0 || last < 0) {
        throw new Error('Missing section marker: ' + (first < 0 ? start : end));
    }
    return source.slice(first, last);
}

function runCoreScripts(staticDir = STATIC, globals = {}) {
    const context = vm.createContext({ ...globals });
    context.window = context;
    for (const { filename, source } of readParts(staticDir)) {
        new vm.Script(source, { filename }).runInContext(context);
    }
    return context;
}

module.exports = { getCorePartNames, readCoreSource, extractSection, runCoreScripts };
if (require.main === module) {
    // Python uses the same tag validation as Node. Never execute page code here.
    process.stdout.write(JSON.stringify(getCorePartNames(fs.readFileSync(0, 'utf8'))));
}
