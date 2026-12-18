/* Server-owned dispatch capabilities; mode previews never save or replace voices. */
let ttsCapabilityModes = null;
function setTtsCapabilityModes(modes) {
    ttsCapabilityModes = modes && typeof modes === 'object' ? modes : null;
    clearTtsExternalCapabilitiesReport(t('setup.tts.cap.no-current-check', 'No current saved-server check. Use Check saved server to inspect this configuration.'));
    applyTtsCapabilityGuidance();
}
function applyTtsCapabilityGuidance() {
    const external_panel = document.getElementById('tts-external-capabilities-panel');
    if (external_panel) { external_panel.hidden = document.getElementById('tts-mode')?.value !== 'external'; }
    const mode = document.getElementById('tts-mode')?.value;
    const capability = ttsCapabilityModes?.[mode];
    const summary = document.getElementById('tts-capability-summary');
    if (summary) { summary.removeAttribute('data-i18n'); }
    if (!capability?.controls || !capability?.voice_types) {
        if (summary) { summary.textContent = t('setup.tts.cap.summary-unavailable', 'Backend capabilities unavailable. Existing settings are preserved; reload configuration to retry.'); }
        for (const card of document.querySelectorAll('.voice-card')) {
            const notice = card.querySelector('.tts-capability-notice');
            if (notice) {
                notice.hidden = false;
                notice.textContent = t('setup.tts.cap.assignment-unavailable', 'Backend capabilities unavailable. The assignment is kept; server validation still applies.');
            }
            for (const input of card.querySelectorAll('.voice-type')) { input.removeAttribute('aria-description'); }
        }
        return;
    }
    if (summary) {
        const description = t(capability.description_key, capability.description);
        const note = t(capability.language_note_key, capability.language_note);
        summary.textContent = t('setup.tts.cap.summary', '{description} {note} AA2 returns completed audio files; playback is not incremental. Mode edits apply to generation only after Save Configuration.', {description, note})
            + ' ' + t('setup.tts.cap.not-readiness', 'Capability metadata does not mean a model or server is loaded or ready.');
    }
    for (const [control, id] of Object.entries({server: 'tts-url-group', external_timeout: 'tts-external-timeout-group', device: 'tts-device-group', local_options: 'tts-local-options'})) {
        const field = document.getElementById(id);
        if (field) { field.style.display = capability.controls[control] ? '' : 'none'; }
    }
    for (const card of document.querySelectorAll('.voice-card')) {
        const selected = card.querySelector('.voice-type:checked');
        let notice = card.querySelector('.tts-capability-notice');
        if (!notice) {
            notice = document.createElement('p');
            notice.className = 'tts-capability-notice small text-warning mt-2';
            notice.setAttribute('role', 'status');
            card.appendChild(notice);
        }
        const supported = selected && capability.voice_types[selected.value] === true;
        notice.hidden = !selected || supported;
        notice.textContent = selected && !supported ? t('setup.tts.cap.unsupported-voice', 'This voice type is unsupported by the selected {mode} mode. Its assignment is kept. Choose a supported voice or switch mode and save before generating. Ensemble members and version timelines are also checked by the server.', {mode}) : '';
        for (const input of card.querySelectorAll('.voice-type')) {
            const supportedType = capability.voice_types[input.value] === true;
            input.setAttribute('aria-description', supportedType
                ? t('setup.tts.cap.aria.supported', 'Supported by the selected TTS mode.')
                : t('setup.tts.cap.aria.requires-mode', 'Requires another TTS mode. The saved selection is preserved.'));
        }
    }
}
let ttsExternalCapabilitiesReport = null;
let ttsExternalCapabilitiesEpoch = 0;
let ttsExternalCapabilitiesListenersAttached = false;
function getTtsExternalCapabilitiesSettings(mode, url, pool, timeout) {
    if (typeof mode !== 'string' || typeof url !== 'string' || !Array.isArray(pool) || !pool.every(entry => typeof entry === 'string')) { return null; }
    return {mode, url: url.trim(), externalUrls: pool.map(entry => entry.trim()).filter(Boolean), externalTimeoutSeconds: Number(timeout)};
}
function captureTtsExternalCapabilitiesSnapshot() {
    const mode_element = document.getElementById('tts-mode');
    const url_element = document.getElementById('tts-url');
    const pool_element = document.getElementById('tts-external-urls');
    const number_element = document.getElementById('tts-external-server-number');
    const pool_text = pool_element && typeof pool_element.value === 'string' ? pool_element.value : '';
    const server_number = number_element && typeof number_element.value === 'string' && number_element.value.trim() ? Number(number_element.value) : 1;
    const settings = getTtsExternalCapabilitiesSettings(mode_element?.value || '', url_element?.value || '', pool_text.split(/\r?\n/), getNumFieldValue('tts-external-timeout', 300, true));
    return {...settings, serverIndex: Number.isInteger(server_number) ? server_number - 1 : Number.NaN};
}
function ttsExternalCapabilitiesListsMatch(first_list, second_list) {
    return Array.isArray(first_list) && Array.isArray(second_list) && first_list.length === second_list.length && first_list.every((entry, position) => entry === second_list[position]);
}
function ttsExternalCapabilitiesSnapshotsMatch(first_snapshot, second_snapshot) {
    return first_snapshot.mode === second_snapshot.mode && first_snapshot.url === second_snapshot.url && ttsExternalCapabilitiesListsMatch(first_snapshot.externalUrls, second_snapshot.externalUrls) && Object.is(first_snapshot.externalTimeoutSeconds, second_snapshot.externalTimeoutSeconds) && first_snapshot.serverIndex === second_snapshot.serverIndex;
}
function ttsExternalCapabilitiesSettingsMatch(settings_value, snapshot_value) {
    if (!settings_value || typeof settings_value !== 'object') { return false; }
    const settings = getTtsExternalCapabilitiesSettings(settings_value.mode, settings_value.url, settings_value.external_urls, settings_value.external_timeout_seconds);
    return !!settings && ttsExternalCapabilitiesSnapshotsMatch({...settings, serverIndex: snapshot_value.serverIndex}, snapshot_value);
}
function clearTtsExternalCapabilitiesReport(message_text) {
    ttsExternalCapabilitiesEpoch += 1;
    ttsExternalCapabilitiesReport = null;
    const status_element = document.getElementById('tts-external-capabilities-status');
    const results_element = document.getElementById('tts-external-capabilities-results');
    if (results_element) {
        if (typeof results_element.replaceChildren === 'function') { results_element.replaceChildren(); }
        results_element.textContent = '';
    }
    if (status_element) { status_element.textContent = message_text || t('setup.tts.cap.no-check-run', 'No saved server check has run.'); }
    applyCloneDeliveryCapabilityUi();
}
// The clone delivery box follows /api/tts/external-clone-delivery: the server
// keeps the latest live schema check of every saved server (the Setup check
// and each clone request), and clone requests send exactly what that check
// accepts. Delivery guidance follows the saved TTS mode, never an unsaved
// Setup form selection.
let ttsSavedMode = 'local';
let ttsExternalCloneDeliveryState = 'unchecked';
let ttsExternalCloneDeliveryEpoch = 0;
const TTS_EXTERNAL_CLONE_DELIVERY_STATES = ['supported', 'unsupported', 'partial', 'unchecked'];
function setTtsSavedMode(mode) {
    ttsSavedMode = typeof mode === 'string' ? mode : 'local';
    applyCloneDeliveryCapabilityUi();
    refreshTtsExternalCloneDeliveryState();
}
function refreshTtsExternalCloneDeliveryState() {
    if (ttsSavedMode === 'external') { return loadTtsExternalCloneDeliveryState(); }
}
async function loadTtsExternalCloneDeliveryState() {
    const request_epoch = ++ttsExternalCloneDeliveryEpoch;
    let state = 'unchecked';
    try {
        if (typeof API !== 'undefined' && typeof API.get === 'function') {
            const response_value = await API.get('/api/tts/external-clone-delivery');
            state = response_value?.mode;
        }
    } catch (_error_value) {
        state = 'unchecked';
    }
    if (request_epoch !== ttsExternalCloneDeliveryEpoch) { return; }
    ttsExternalCloneDeliveryState = TTS_EXTERNAL_CLONE_DELIVERY_STATES.includes(state) ? state : 'unchecked';
    applyCloneDeliveryCapabilityUi();
}
function getTtsExternalCloneDeliveryMode() {
    if (ttsSavedMode !== 'external') { return 'local'; }
    return TTS_EXTERNAL_CLONE_DELIVERY_STATES.includes(ttsExternalCloneDeliveryState) ? ttsExternalCloneDeliveryState : 'unchecked';
}
function ttsExternalCloneSupportsInstruct() {
    return getTtsExternalCloneDeliveryMode() === 'supported';
}
function getCloneDeliveryNoteMarkup() {
    const mode = getTtsExternalCloneDeliveryMode();
    const shared = typeof uiMessageMarkup === 'function';
    if (mode === 'unsupported') {
        return shared ? uiMessageMarkup('voice.card.clone-delivery-server-unsupported', 'The saved server does not accept clone delivery instructions.')
            : escapeHtml(t('voice.card.clone-delivery-server-unsupported', 'The saved server does not accept clone delivery instructions.'));
    }
    if (mode === 'partial') {
        return shared ? uiMessageMarkup('voice.card.clone-delivery-server-partial', 'Only some saved servers accept clone delivery instructions. Lines rendered on the others are sent without them.')
            : escapeHtml(t('voice.card.clone-delivery-server-partial', 'Only some saved servers accept clone delivery instructions. Lines rendered on the others are sent without them.'));
    }
    if (mode === 'unchecked') {
        return shared ? uiMessageMarkup('voice.card.clone-delivery-server-unchecked', 'The saved server has not been checked yet. Use Check saved server in Setup to see whether it accepts clone delivery instructions.')
            : escapeHtml(t('voice.card.clone-delivery-server-unchecked', 'The saved server has not been checked yet. Use Check saved server in Setup to see whether it accepts clone delivery instructions.'));
    }
    return shared ? uiMessageMarkup('voice.card.clone-delivery-note', 'Clone voices ignore per-line delivery instructions.')
        : escapeHtml(t('voice.card.clone-delivery-note', 'Clone voices ignore per-line delivery instructions.'));
}
function applyCloneDeliveryCapabilityUi() {
    if (typeof document === 'undefined' || typeof document.querySelectorAll !== 'function') { return; }
    const mode = getTtsExternalCloneDeliveryMode();
    for (const card_note of document.querySelectorAll('.clone-delivery-note')) {
        card_note.innerHTML = mode === 'supported' ? '' : getCloneDeliveryNoteMarkup();
    }
    for (const row of document.querySelectorAll('.chunk-row')) {
        if (!row.dataset || row.dataset.cloneIgnoresDelivery !== 'true') { continue; }
        const field = row.querySelector('.chunk-instruct');
        const note = row.querySelector('.chunk-delivery-note');
        if (field) {
            field.disabled = mode === 'unsupported';
            const descriptions = new Set((field.getAttribute('aria-describedby') || '').split(/\s+/).filter(Boolean));
            if (note && note.id && mode === 'supported') { descriptions.delete(note.id); }
            else if (note && note.id) { descriptions.add(note.id); }
            if (descriptions.size) { field.setAttribute('aria-describedby', [...descriptions].join(' ')); }
            else { field.removeAttribute('aria-describedby'); }
        }
        if (note) { note.innerHTML = mode === 'supported' ? '' : getCloneDeliveryNoteMarkup(); }
    }
}
function attachTtsExternalCapabilitiesListeners() {
    if (ttsExternalCapabilitiesListenersAttached) { return; }
    ttsExternalCapabilitiesListenersAttached = true;
    const field_ids = ['tts-mode', 'tts-url', 'tts-external-urls', 'tts-external-timeout', 'tts-external-server-number'];
    for (const field_id of field_ids) {
        const field_element = document.getElementById(field_id);
        if (field_element && typeof field_element.addEventListener === 'function') {
            const clear_stale = () => { clearTtsExternalCapabilitiesReport(t('setup.tts.cap.check-cleared', 'Saved server check cleared because settings changed. Save Configuration, then use Check saved server.')); };
            field_element.addEventListener('input', clear_stale);
            field_element.addEventListener('change', clear_stale);
        }
    }
}
const TTS_EXTERNAL_FEATURE_KEYS = Object.keys({design_preview: 0, per_line_instruct: 0, speaker_name: 0});
function validateTtsExternalCapabilitiesReport(report_value) {
    if (!report_value || typeof report_value !== 'object' || typeof report_value.fingerprint !== 'string' || !report_value.fingerprint) { return false; }
    if (!report_value.operations || typeof report_value.operations !== 'object') { return false; }
    if (!Array.isArray(report_value.unsupported_operations) || !report_value.unsupported_operations.every(entry => typeof entry === 'string')) { return false; }
    for (const operation_name of ['custom', 'clone']) {
        const operation_value = report_value.operations[operation_name];
        if (!operation_value || typeof operation_value !== 'object') { return false; }
        if (!['supported', 'unsupported', 'unknown'].includes(operation_value.status)) { return false; }
        if (!(operation_value.endpoint === null || typeof operation_value.endpoint === 'string')) { return false; }
        if (!(operation_value.adapter === null || operation_value.adapter === undefined || typeof operation_value.adapter === 'string')) { return false; }
        if (!(operation_value.error === null || operation_value.error === undefined || typeof operation_value.error === 'string')) { return false; }
        if (!Array.isArray(operation_value.parameters) || !operation_value.parameters.every(entry => typeof entry === 'string')) { return false; }
        if (!Array.isArray(operation_value.missing) || !operation_value.missing.every(entry => typeof entry === 'string')) { return false; }
        if (operation_value.optional_parameters !== undefined && (!Array.isArray(operation_value.optional_parameters) || !operation_value.optional_parameters.every(entry => typeof entry === 'string'))) { return false; }
        if (operation_value.unusable_parameters !== undefined && (!Array.isArray(operation_value.unusable_parameters) || !operation_value.unusable_parameters.every(entry => typeof entry === 'string'))) { return false; }
        if (operation_value.features !== undefined) {
            if (!operation_value.features || typeof operation_value.features !== 'object') { return false; }
            for (const feature_key of TTS_EXTERNAL_FEATURE_KEYS) {
                if (typeof operation_value.features[feature_key] !== 'boolean') { return false; }
            }
        }
        if (operation_value.status === 'supported' && (!operation_value.endpoint || !operation_value.adapter || !operation_value.parameters.length || operation_value.missing.length)) { return false; }
    }
    if (report_value.operations.design !== undefined) {
        const design_value = report_value.operations.design;
        if (!design_value || typeof design_value !== 'object') { return false; }
        if (!['supported', 'unsupported', 'unknown'].includes(design_value.status)) { return false; }
        if (!(design_value.endpoint === null || typeof design_value.endpoint === 'string')) { return false; }
        if (!(design_value.adapter === null || design_value.adapter === undefined || typeof design_value.adapter === 'string')) { return false; }
        if (!(design_value.error === null || design_value.error === undefined || typeof design_value.error === 'string')) { return false; }
        if (!Array.isArray(design_value.parameters) || !design_value.parameters.every(entry => typeof entry === 'string')) { return false; }
        if (!Array.isArray(design_value.missing) || !design_value.missing.every(entry => typeof entry === 'string')) { return false; }
        if (design_value.optional_parameters !== undefined && (!Array.isArray(design_value.optional_parameters) || !design_value.optional_parameters.every(entry => typeof entry === 'string'))) { return false; }
        if (design_value.alias_conflict !== undefined && typeof design_value.alias_conflict !== 'boolean') { return false; }
        if (design_value.declared_aliases !== undefined && (!Array.isArray(design_value.declared_aliases) || !design_value.declared_aliases.every(entry => typeof entry === 'string'))) { return false; }
        if (design_value.features !== undefined) {
            if (!design_value.features || typeof design_value.features !== 'object') { return false; }
            for (const feature_key of TTS_EXTERNAL_FEATURE_KEYS) {
                if (typeof design_value.features[feature_key] !== 'boolean') { return false; }
            }
        }
        if (design_value.status === 'supported' && (!design_value.endpoint || !design_value.adapter || !design_value.parameters.length || design_value.missing.length)) { return false; }
    }
    return true;
}
function renderTtsExternalCapabilitiesReport(report_value) {
    const results_element = document.getElementById('tts-external-capabilities-results');
    if (!results_element) { return; }
    if (typeof results_element.replaceChildren === 'function') { results_element.replaceChildren(); }
    results_element.textContent = '';
    const heading_element = document.createElement('p');
    heading_element.textContent = t('setup.tts.cap.report.heading', 'Schema compatibility report. This is not reachability, audio production, or live qualification. Generation revalidates every call.');
    results_element.appendChild(heading_element);
    const fingerprint_element = document.createElement('p');
    fingerprint_element.textContent = t('setup.tts.cap.report.fingerprint', 'Fingerprint: {fingerprint}', {fingerprint: report_value.fingerprint});
    results_element.appendChild(fingerprint_element);
    const design_operation = report_value.operations.design;
    const design_alias_conflict = !!design_operation && design_operation.alias_conflict === true;
    // Declared aliases with no eligible one keep their per-alias diagnostic;
    // only an absent design operation hides the row.
    const design_declared_aliases = design_operation && Array.isArray(design_operation.declared_aliases) ? design_operation.declared_aliases : [];
    const design_missing_endpoint = !!design_operation && !design_alias_conflict && !design_declared_aliases.length && design_operation.status === 'unsupported' && design_operation.endpoint === null;
    const report_has_new_capabilities = Boolean(
        (design_operation && !design_missing_endpoint)
        || Object.values(report_value.operations).some(operation_value => operation_value && typeof operation_value === 'object'
            && ((Array.isArray(operation_value.optional_parameters) && operation_value.optional_parameters.length)
                || (Array.isArray(operation_value.unusable_parameters) && operation_value.unusable_parameters.length)))
    );
    for (const operation_name of ['custom', 'clone', 'design']) {
        const operation_value = report_value.operations[operation_name];
        if (!operation_value) { continue; }
        if (operation_name === 'design' && design_missing_endpoint) { continue; }
        const operation_element = document.createElement('p');
        const optional_parameters = Array.isArray(operation_value.optional_parameters) ? operation_value.optional_parameters : [];
        // Design's instruct only shapes the preview; label it so it is not read as per-line instruct.
        const field_label = name => (operation_name === 'design' && name === 'instruct' ? t('setup.tts.cap.report.preview-instruct', 'instruct (preview instruction)') : name);
        const required_fields = operation_value.parameters.filter(name => !optional_parameters.includes(name));
        const required_text = required_fields.length ? required_fields.map(field_label).join(', ') : t('setup.tts.cap.report.none-reported', 'none reported');
        const missing_text = operation_value.missing.length ? operation_value.missing.join(', ') : t('setup.tts.cap.report.none-reported', 'none reported');
        operation_element.textContent = t('setup.tts.cap.report.operation', '{operation}: status {status}; endpoint {endpoint}; adapter {adapter}; required fields {required}; missing fields {missing}', {
            operation: operation_name,
            status: operation_value.status,
            endpoint: operation_value.endpoint || t('setup.tts.cap.report.not-reported', 'not reported'),
            adapter: operation_value.adapter || t('setup.tts.cap.report.not-reported', 'not reported'),
            required: required_text,
            missing: missing_text,
        });
        if (optional_parameters.length) {
            operation_element.textContent += '; ' + t('setup.tts.cap.report.optional', 'optional fields {optional}', {optional: optional_parameters.map(field_label).join(', ')});
        }
        if (Array.isArray(operation_value.unusable_parameters) && operation_value.unusable_parameters.length) {
            operation_element.textContent += '; ' + t('setup.tts.cap.report.unusable', 'declared but not usable {fields}', {fields: operation_value.unusable_parameters.join(', ')});
        }
        if (report_has_new_capabilities && operation_value.features && typeof operation_value.features === 'object') {
            const yes_text = t('setup.tts.cap.report.yes', 'yes');
            const no_text = t('setup.tts.cap.report.no', 'no');
            // Custom and a usable clone endpoint dispatch per-line fields; design never does.
            const dispatches = operation_name === 'custom' || (operation_name === 'clone' && operation_value.status === 'supported');
            const per_line_instruct = dispatches && operation_value.features.per_line_instruct === true;
            const speaker_name = dispatches && operation_value.features.speaker_name === true;
            operation_element.textContent += '; ' + t('setup.tts.cap.report.features', 'design preview {design_preview}; per-line instruct {per_line_instruct}; speaker name {speaker_name}', {
                design_preview: operation_value.features.design_preview === true ? yes_text : no_text,
                per_line_instruct: per_line_instruct ? yes_text : no_text,
                speaker_name: speaker_name ? yes_text : no_text,
            });
        }
        const size_limited = operation_name === 'design' && operation_value.reason === 'report_size_limited'
            && Array.isArray(operation_value.declared_aliases);
        if (size_limited) {
            operation_element.textContent += '; ' + t('setup.tts.cap.report.design-size-limited', 'External TTS design endpoint details exceed the capability report size limit. Declared aliases: {aliases}.', {
                aliases: operation_value.declared_aliases.join(', '),
            });
        } else if (operation_value.error) {
            operation_element.textContent += '; ' + operation_value.error;
        }
        results_element.appendChild(operation_element);
    }
    const unsupported_element = document.createElement('p');
    unsupported_element.textContent = t('setup.tts.cap.report.unsupported', 'Unsupported server operations: {operations}. AA2 ensembles can still render supported members separately.', {
        operations: report_value.unsupported_operations.length ? report_value.unsupported_operations.join(', ') : t('setup.tts.cap.report.none-reported', 'none reported'),
    });
    results_element.appendChild(unsupported_element);
}
async function checkTtsExternalCapabilities() {
    attachTtsExternalCapabilitiesListeners();
    const check_button = document.getElementById('tts-external-capabilities-check');
    if (check_button?.disabled) { return; }
    const snapshot_value = captureTtsExternalCapabilitiesSnapshot();
    const status_element = document.getElementById('tts-external-capabilities-status');
    const results_element = document.getElementById('tts-external-capabilities-results');
    if (!Number.isInteger(snapshot_value.serverIndex) || snapshot_value.serverIndex < 0) {
        clearTtsExternalCapabilitiesReport(t('setup.tts.cap.enter-number', 'Enter a saved server number of 1 or higher, then use Check saved server.'));
        return;
    }
    const request_epoch = ++ttsExternalCapabilitiesEpoch;
    check_button?.setAttribute('disabled', '');
    if (results_element) { results_element.textContent = ''; }
    if (status_element) { status_element.textContent = t('setup.tts.cap.checking', 'Checking saved server schema…'); }
    try {
        const response_value = await API.post('/api/tts/external-capabilities', {server_index: snapshot_value.serverIndex});
        if (request_epoch !== ttsExternalCapabilitiesEpoch) { return; }
        const current_snapshot = captureTtsExternalCapabilitiesSnapshot();
        if (!response_value || response_value.server_index !== snapshot_value.serverIndex || !ttsExternalCapabilitiesSnapshotsMatch(snapshot_value, current_snapshot) || !ttsExternalCapabilitiesSettingsMatch(response_value.settings, current_snapshot)) {
            clearTtsExternalCapabilitiesReport(t('setup.tts.cap.save-first', 'Save Configuration first. The saved server check result does not match the current unsaved form, so no compatibility report is shown.'));
            return;
        }
        if (!validateTtsExternalCapabilitiesReport(response_value.capabilities)) {
            ttsExternalCapabilitiesReport = null;
            applyCloneDeliveryCapabilityUi();
            if (results_element) { results_element.textContent = ''; }
            if (status_element) { status_element.textContent = t('setup.tts.cap.invalid-report', 'Saved server returned an invalid compatibility report. No report is shown.'); }
            return;
        }
        ttsExternalCapabilitiesReport = response_value.capabilities;
        renderTtsExternalCapabilitiesReport(response_value.capabilities);
        applyCloneDeliveryCapabilityUi();
        const unknown = Object.values(response_value.capabilities.operations).some(operation => operation.status === 'unknown');
        if (status_element) { status_element.textContent = unknown
            ? t('setup.tts.cap.unknown', 'Saved server schema could not be fully verified. See unknown operations and diagnostics below.')
            : t('setup.tts.cap.completed', 'Saved server schema check completed. Schema compatibility only; generation revalidates every call.'); }
    } catch (_error_value) {
        if (request_epoch !== ttsExternalCapabilitiesEpoch) { return; }
        if (results_element) { results_element.textContent = ''; }
        const messages = {
            400: t('setup.tts.cap.error.400', 'Check the saved server number and external mode, then Save Configuration before checking again.'),
            409: t('setup.tts.cap.error.409', 'Another server check is running or saved settings changed. Wait, Save Configuration if needed, then check again.'),
            503: t('setup.tts.cap.error.503', 'Server worker cleanup failed. Resolve cleanup before checking again.'),
        };
        if (status_element) { status_element.textContent = messages[_error_value?.status] || t('setup.tts.cap.error.other', 'Saved server check failed. Confirm the saved server is reachable and exposes a schema, then try again.'); }
    } finally {
        check_button?.removeAttribute('disabled');
        refreshTtsExternalCloneDeliveryState();
    }
}
attachTtsExternalCapabilitiesListeners();
if (document && typeof document.addEventListener === 'function') {
    document.addEventListener('DOMContentLoaded', attachTtsExternalCapabilitiesListeners);
}
