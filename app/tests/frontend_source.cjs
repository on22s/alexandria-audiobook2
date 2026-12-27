// The Python and Node helpers use one HTML parser, even in unit jobs
// that do not install the ESLint dependencies.
const { spawnSync } = require('node:child_process');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const STATIC = path.join(__dirname, '..', 'static');

function getCorePartNames(page, expectedOrder) {
    const python = process.env.PYTHON || (process.platform === 'win32' ? 'python' : 'python3');
    const parser = path.join(__dirname, 'frontend_source.py');
    const result = spawnSync(python, ['-I', '-S', parser, JSON.stringify(expectedOrder ?? null)],
        { input: page, encoding: 'utf8', timeout: 30000 });
    if (result.error) { throw result.error; }
    if (result.status !== 0) { throw new Error(result.stderr); }
    return JSON.parse(result.stdout);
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
