// Exercise the same error decoder and translations as the page.
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const {extractSection} = require('./frontend_source.cjs');

module.exports = function loadFetchErrors(context, core) {
    const read = file => fs.readFileSync(path.join(__dirname, '..', 'static', file), 'utf8');
    vm.runInContext(read('js/app-i18n.js'), context);
    vm.runInContext(extractSection(core, 'function showActionError(', 'function showConfirm('), context);
    const api = vm.runInContext('({' + extractSection(core, '_handleError: async', 'get: async (url') + '})', context);
    context.API ??= {};
    context.API._handleError = api._handleError;
    const describe = context.describeApiError, errors = [];
    context.describeApiError = error => {
        errors.push(error);
        return describe(error);
    };
    const messages = JSON.parse(read('i18n/ui.es-419.json'));
    const payload = {
        detail: 'Audio is already running.', message_key: 'error.task.already_running',
        message_values: {task: 'Audio'}, data: {run: 42},
    };
    return {
        errors, payload,
        translated: messages[payload.message_key].replace('{task}', 'Audio'),
        useSpanish() {
            context.messages = messages;
            vm.runInContext("uiCatalogs.set('es-419', {messages}); uiLocale = 'es-419';", context);
        },
    };
};
