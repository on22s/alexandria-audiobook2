// The two unchanged neighbours delimit the core scripts in the page.
// Accept only the project's exact classic tags. Filtering for good tags
// alone would silently drop an async, deferred or unversioned part.
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const STATIC = path.join(__dirname, '..', 'static');

// Walk the page's markup so a tag spelled inside a comment, text element,
// attribute or inert template cannot count as a parser-executed script.
function getActiveScripts(page) {
    const tags = /<!--[\s\S]*?(?:-->|$)|<![^>]*>|<(\/?)([a-z][\w:-]*)(?=[\s/>])(?:[^"'<>]|"[^"]*"|'[^']*')*>/gi;
    const rawText = new Set(['script', 'style', 'title', 'textarea', 'noscript',
        'iframe', 'xmp', 'noembed', 'noframes']);
    const scripts = [];
    let templates = 0;
    for (let match = tags.exec(page); match; match = tags.exec(page)) {
        const [, closing, name] = match;
        const tag = name?.toLowerCase();
        if (tag === 'template') {
            templates = closing ? Math.max(0, templates - 1) : templates + 1;
        }
        if (closing || !tag) {
            continue;
        }
        if (tag === 'plaintext') {
            break;
        }
        if (!rawText.has(tag)) {
            continue;
        }
        const endTag = new RegExp('</' + tag + '(?=[\\s/>])[^>]*>', 'gi');
        endTag.lastIndex = tags.lastIndex;
        const end = endTag.exec(page);
        tags.lastIndex = end ? endTag.lastIndex : page.length;
        if (tag === 'script' && templates === 0) {
            scripts.push({ index: match.index, end: tags.lastIndex, opening: match[0] });
        }
    }
    return scripts;
}

function getScriptSrc(opening) {
    // Match whole attributes to distinguish src from data-src and strings.
    const attrs = /([^\s"'<>=/]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+)))?/g;
    for (const [, name, doubleQuoted, singleQuoted, bare] of opening.slice('<script'.length, -1).matchAll(attrs)) {
        if (name.toLowerCase() === 'src') {
            const src = doubleQuoted ?? singleQuoted ?? bare ?? '';
            // Equivalent relative paths, URL escapes and query strings still
            // load the same file. Reject noncanonical character references.
            if (src.split('?')[0].includes('&')) {
                throw new Error('Unexpected script URL: ' + src);
            }
            return decodeURIComponent(new URL(src, 'https://example.invalid/').pathname);
        }
    }
    return '';
}

function getCorePartNames(page, expectedOrder) {
    const scripts = getActiveScripts(page);
    const before = '<script src="/static/js/app-script-recovery.js?v=__APP_BUILD__"></script>';
    const after = '<script src="/static/js/app-ui-followups.js?v=__APP_BUILD__"></script>';
    const exact = (script, text) => page.slice(script.index, script.end) === text;
    const starts = scripts.filter(script => exact(script, before));
    const ends = scripts.filter(script => exact(script, after));
    if (starts.length !== 1 || ends.length !== 1 || starts[0].end > ends[0].index) {
        throw new Error('Missing, repeated or reversed core script boundaries');
    }
    const { end: start } = starts[0];
    const { index: end } = ends[0];
    const tag = /^<script src="\/static\/js\/([\w-]+\.js)\?v=__APP_BUILD__"><\/script>$/;
    const names = [];
    let cursor = start;
    for (const script of scripts) {
        if (script.index < start || script.index >= end) { continue; }
        const match = tag.exec(page.slice(script.index, script.end));
        if (!match || page.slice(cursor, script.index).replace(/<!--[\s\S]*?-->/g, '').trim()) {
            throw new Error('Invalid core script tag');
        }
        names.push(match[1]);
        cursor = script.end;
    }
    if (page.slice(cursor, end).replace(/<!--[\s\S]*?-->/g, '').trim()
        || names[0] !== 'app-core.js' || new Set(names).size !== names.length) {
        throw new Error('Invalid core script tags or order');
    }
    // A split test can supply the order of its cuts. Never sort the page to
    // match it: a swap may still execute successfully with the wrong result.
    if (expectedOrder && (expectedOrder.length !== names.length
        || names.some((name, i) => expectedOrder[i] !== name))) {
        throw new Error('Unexpected core script order: ' + names.join(', '));
    }
    const sources = new Set(names.map(name => '/static/js/' + name));
    for (const script of scripts) {
        if (script.index >= start && script.index < end) { continue; }
        const src = getScriptSrc(script.opening);
        if (sources.has(src)) {
            throw new Error('Repeated core script outside its block: ' + src);
        }
    }
    return names;
}

function readParts(staticDir, expectedOrder) {
    const html = fs.readFileSync(path.join(staticDir, 'index.html'), 'utf8');
    return getCorePartNames(html, expectedOrder).map(name => {
        const filename = path.join(staticDir, 'js', name);
        const source = fs.readFileSync(filename, 'utf8');
        if (!source.trim()) {
            throw new Error('Empty core script ' + name);
        }
        return { filename, source };
    });
}

function readCoreSource(staticDir = STATIC, expectedOrder) {
    return readParts(staticDir, expectedOrder).map(part => part.source).join('');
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
    if (source.indexOf(start, first + 1) >= 0 || source.indexOf(end, last + 1) >= 0) {
        throw new Error('Ambiguous section markers');
    }
    return source.slice(first, last);
}

function runCoreScripts(staticDir = STATIC, globals = {}, expectedOrder) {
    const context = vm.createContext({ ...globals });
    context.window = context;
    for (const { filename, source } of readParts(staticDir, expectedOrder)) {
        new vm.Script(source, { filename }).runInContext(context);
    }
    return context;
}

module.exports = { getCorePartNames, readCoreSource, extractSection, runCoreScripts };
if (require.main === module) {
    // Python uses the same tag validation as Node. Never execute page code here.
    const expectedOrder = process.argv[2] && JSON.parse(process.argv[2]);
    process.stdout.write(JSON.stringify(getCorePartNames(fs.readFileSync(0, 'utf8'), expectedOrder)));
}
