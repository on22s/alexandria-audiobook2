        // Voice roster dropdowns: options are materialized only on interaction.
        const emptyVoiceRoster = [];
        let voiceRosterCache = null;
        let voiceRosterGeneration = 0;

        function ensureVoiceRosterCache() {
            const names = Array.isArray(window._voicesNames) ? window._voicesNames : emptyVoiceRoster;
            const book = window._voiceRosterBookToken || '';
            if (voiceRosterCache?.source === names && voiceRosterCache.book === book) { return voiceRosterCache; }
            const editorNames = [...new Set(names.map(name => (name || '').trim()).filter(Boolean))].sort((a, b) => a.localeCompare(b));
            voiceRosterCache = {source: names, names, nameSet: new Set(names), editorNames,
                editorSet: new Set(editorNames), book, generation: ++voiceRosterGeneration};
            return voiceRosterCache;
        }

        // One effective-alias rule for rendering: alias_of wins, legacy
        // alias is the fallback. Do not spread `alias_of || alias` elsewhere.
        // Canonical nonblank-string rule (DS3039): whitespace/non-string
        // values are ignored by the runtime, so they display as no alias.
        // Stored names/bytes are never normalized on read. A nonblank
        // self-alias is NOT ignored: get_resolved_speaker raises a cycle
        // ValueError for it, and that truth is preserved here.
        function getEffectiveVoiceAlias(config) {
            const alias = config?.alias_of || config?.alias || '';
            return (typeof alias === 'string' && alias.trim()) ? alias : '';
        }

        function renderInitialAliasOptions(voice) {
            const alias = getEffectiveVoiceAlias(voice.config);
            // Preserve a saved alias even when its target is no longer
            // an active roster speaker (DS3001): the select cannot
            // represent it from the roster alone, and omitting it would
            // make every unrelated autosave clear both alias keys.
            // A stored self-alias is likewise preserved visibly as a
            // selected invalid option (runtime cycle truth); normal
            // choices still exclude creating a new self-alias, and the
            // user clears it explicitly via None. Explicit None in the
            // collector still clears both keys.
            if (!(typeof alias === 'string' && alias.trim())) { return ''; }
            if (alias === voice.name) {
                return `<option value="${escapeHtml(alias)}" selected>${escapeHtml(t('voice.card.alias-invalid-self', '{name} (invalid self-alias)', {name: alias}))}</option>`;
            }
            return `<option value="${escapeHtml(alias)}" selected>${escapeHtml(alias)}</option>`;
        }

        function ensureVoiceRosterOptions(select) {
            const kind = select?.dataset?.voiceRoster;
            if (kind !== 'speaker' && kind !== 'alias') { return true; }
            const roster = ensureVoiceRosterCache();
            if (select.dataset.rosterBook !== roster.book
                    || (typeof currentBookFilename !== 'undefined' && currentBookFilename !== (window._voiceRosterFilename || ''))) { return false; }
            if (select.dataset.rosterGeneration === String(roster.generation)) { return true; }
            const self = kind === 'alias' ? select.closest('.voice-card')?.dataset.voice : null;
            const names = kind === 'alias' ? roster.names.filter(name => name !== self) : roster.editorNames;
            // A stored self-alias remains selected (invalid/stale
            // option) until explicitly cleared; it is never rewritten
            // to empty here. New choices still exclude self.
            const rawCurrent = select.value;
            const current = rawCurrent;
            const fragment = document.createDocumentFragment();
            const append = (value, label) => {
                const option = document.createElement('option');
                option.value = value; option.textContent = label; fragment.appendChild(option);
            };
            if (kind === 'alias') { append('', t('voice.card.alias-none', '-- None --')); }
            if (kind === 'speaker' && !current) { append('', t('core.editor.no-speaker-selected', '-- No speaker selected --')); }
            if (current && !names.includes(current)) {
                append(current, current === self
                    ? t('voice.card.alias-invalid-self', '{name} (invalid self-alias)', {name: current})
                    : t('core.editor.speaker-custom', '{name} (custom)', {name: current}));
            }
            for (const name of names) { append(name, name); }
            select.replaceChildren(fragment);
            select.value = current;
            select.dataset.rosterGeneration = String(roster.generation);
            return true;
        }

        function onVoiceRosterInteraction(event) {
            const select = event.target.closest?.('select[data-voice-roster]');
            if (!select || select.disabled) { return; }
            if (!ensureVoiceRosterOptions(select)) { event.preventDefault(); }
        }

        for (const id of ['voices-list', 'chunks-table-body']) {
            const container = document.getElementById(id);
            if (container && container.dataset.voiceRosterHandlers !== 'true') {
                for (const type of ['pointerdown', 'focusin', 'keydown']) {
                    container.addEventListener(type, onVoiceRosterInteraction);
                }
                container.dataset.voiceRosterHandlers = 'true';
            }
        }
        // End voice roster dropdowns.

        // Export links the server may refuse (a stale build answers 409 with
        // its reason). A plain <a download> turns that into the browser
        // message Failed - Unknown server error and the reason is lost (#1906). A
        // marked link fetches the response, checks its status, and when the
        // server accepts, saves that same body, so the server's heavy validation
        // runs once. Two cases keep the browser's own download instead (the
        // check request is cancelled and the link clicked again, which validates
        // a second time): a body too large to hold in memory or of unknown size,
        // and a page that is not a secure context (plain HTTP on a LAN address), where browsers may
        // block a download from a blob URL.
        const CHECKED_DOWNLOAD_MAX_BLOB_BYTES = 256 * 1024 * 1024;
        // A blob URL must outlive a where-to-save dialog left open a while.
        const CHECKED_DOWNLOAD_REVOKE_MS = 10 * 60 * 1000;
        async function onCheckedDownloadClick(event) {
            const link = event.target.closest?.('[data-checked-download]');
            if (!link) { return; }
            if (link.dataset.downloadChecked === 'native') { return; }
            event.preventDefault();
            if (link.dataset.downloadChecked === 'pending') { return; }
            link.dataset.downloadChecked = 'pending';
            const controller = new AbortController();
            try {
                showToast(t('core.download.preparing', 'Preparing download…'), 'info', 30000);
                let response;
                try {
                    response = await fetch(link.href, {signal: controller.signal});
                } catch (_error) {
                    showToast(t('core.download.unreachable', 'Download failed: Alexandria did not respond. Check that it is still running, then try again.'), 'error');
                    return;
                }
                if (!response.ok) {
                    let detail = '';
                    try {
                        const body = await response.json();
                        detail = typeof body?.detail === 'string' ? body.detail : '';
                    } catch (_error) {
                        detail = '';
                    }
                    showToast(detail
                        ? t('core.download.refused', 'Download refused: {detail}', {detail})
                        : t('core.download.refused-status', 'Download refused by the server (status {status}).', {status: String(response.status)}), 'error');
                    return;
                }
                const length = Number(response.headers?.get?.('content-length'));
                const fitsInMemory = Number.isFinite(length) && length > 0 && length <= CHECKED_DOWNLOAD_MAX_BLOB_BYTES;
                if (!fitsInMemory || globalThis.isSecureContext === false) {
                    controller.abort();
                    link.dataset.downloadChecked = 'native';
                    link.click();
                    return;
                }
                let blob;
                try {
                    blob = await response.blob();
                } catch (_error) {
                    showToast(t('core.download.unreachable', 'Download failed: Alexandria did not respond. Check that it is still running, then try again.'), 'error');
                    return;
                }
                const objectUrl = URL.createObjectURL(blob);
                const anchor = document.createElement('a');
                anchor.href = objectUrl;
                anchor.download = link.download || link.href.split('/').pop();
                document.body.appendChild(anchor);
                anchor.click();
                anchor.remove();
                setTimeout(() => URL.revokeObjectURL(objectUrl), CHECKED_DOWNLOAD_REVOKE_MS);
            } finally {
                delete link.dataset.downloadChecked;
            }
        }
        if (typeof document !== 'undefined' && typeof document.addEventListener === 'function') {
            document.addEventListener('click', onCheckedDownloadClick);
        }

        // --- Toast & Confirm utilities ---
        let toastSequence = 0;
        let confirmQueue = Promise.resolve();
        function showToast(message, type = 'info', duration = type === 'error' ? 10000 : 4000) {
            const container = document.getElementById('toast-container');
            const bgClass = type === 'success' ? 'bg-success' :
                           type === 'error' ? 'bg-danger' :
                           type === 'warning' ? 'bg-warning' : 'bg-info';
            const lightBackground = type !== 'success' && type !== 'error';
            const liveRole = type === 'error' ? 'alert' : 'status';
            const livePriority = type === 'error' ? 'assertive' : 'polite';
            const id = 'toast-' + Date.now() + '-' + (++toastSequence);
            const html = `
                <div id="${id}" class="toast align-items-center ${lightBackground ? 'text-dark fw-medium' : 'text-white'} ${bgClass} border-0" role="${liveRole}" aria-live="${livePriority}" aria-atomic="true">
                    <div class="d-flex">
                        <div class="toast-body">${escapeHtml(message).replace(/\n/g, '<br>')}</div>
                        <button type="button" class="btn-close${lightBackground ? '' : ' btn-close-white'} me-2 m-auto" ${lightBackground ? 'style="filter: none;"' : ''} data-bs-dismiss="toast" aria-label="${t('core.toast.dismiss', 'Dismiss notification')}"></button>
                    </div>
                </div>`;
            container.insertAdjacentHTML('beforeend', html);
            const el = document.getElementById(id);
            const toast = new bootstrap.Toast(el, { delay: duration });
            toast.show();
            el.addEventListener('hidden.bs.toast', () => el.remove());
            return el;
        }

        function showActionError(action, error, recovery, type = 'error') {
            if (isLocalVoiceLoadObsolete(error)) {
                showToast(getActionErrorMessage(action, error, recovery), 'warning', 10000);
                return;
            }
            showToast(getActionErrorMessage(action, error, recovery), type, 10000);
        }

        // One shared owned-local-obsolete classification for every
        // voice-load error presenter (inside the formatter extraction
        // range so sliced harnesses carry it): ONLY explicitly marked
        // local supersession without an HTTP status is benign.
        // HTTP-status errors stay visible/danger even with an
        // accidental marker.
        function isLocalVoiceLoadObsolete(error) {
            return error?.voiceLoadObsolete === true && typeof error?.status !== 'number';
        }

        function getActionErrorMessage(action, error, recovery) {
            if (isLocalVoiceLoadObsolete(error)) {
                // No failure-labelled action prefix: a stale local READ
                // must never be presented as a failed mutation. The
                // supersession may come from a newer load OR a save/ACK
                // snapshot change, so no save outcome is claimed here.
                return t('core.action.superseded', 'The Voices display refresh was superseded by a newer local change. Check current Voices before repeating the action.');
            }
            const english = error?.message || String(error);
            const detail = describeApiError(error);
            const unreachable = !error?.status && /failed to fetch|networkerror|network request failed|load failed/i.test(english);
            const guidance = unreachable
                ? t('core.action.unreachable', 'Could not reach Alexandria. Check that the app is running and the connection is available. Review the current status before retrying; a request may have completed even if its reply was lost. {recovery}', {recovery})
                : recovery;
            return t('core.action.details', '{action}. {guidance} Details: {detail}', {action, guidance, detail});
        }

        // Server refusals carry message_key beside the byte-identical English
        // detail. detail is a RENDERED sentence, so a translation's
        // placeholders are checked against message_values (the server's
        // canonical placeholder set), not against the rendered text. A missing
        // or mismatched translation falls back to the English detail, never to
        // a raw key. Safety messages keep the English sentence beneath the
        // translation; every other refusal shows the translation alone, with
        // the English still on error.message/error.detail.
        function formatServerValues(key, english, values, locale = getUiLocale()) {
            if (locale === UI_LOCALE_PSEUDO) {
                return expandPseudoUiMessage(english);
            }
            const catalog = uiCatalogs.get(locale);
            const translated = catalog && Object.hasOwn(catalog.messages, key) ? catalog.messages[key] : null;
            if (typeof translated !== 'string') {
                return english;
            }
            const expected = Object.keys(values).sort().map(name => `{${name}}`).join(',');
            if (uiPlaceholderSet(translated) !== expected) {
                reportUiCatalogMiss(key, locale);
                return english;
            }
            return formatUiMessage(translated, translated, values);
        }

        function getBracketRoleLabels() {
            return {
                narration: uiMessage('setup.strategy.tp-bracket-role.option.narration', 'Narration (default)'),
                speech: uiMessage('setup.strategy.tp-bracket-role.option.speech', 'Speech'),
                system: uiMessage('setup.strategy.tp-bracket-role.option.system', 'System voice'),
            };
        }

        // The changed Setup settings a recovery refusal sends as data (#2798),
        // in the UI language. Each names its Setup label by catalog key with
        // the English label beside it, so a missing translation shows English,
        // never a key. The server selects the short key for labels with units.
        function formatSetupChanges(changes) {
            const formatValue = value => {
                if (value && typeof value === 'object') {
                    const labels = getBracketRoleLabels();
                    return Object.entries(value).map(([pair, role]) => pair + ' ' + labels[role]).join(', ');
                }
                if (value === true) { return t('script.recovery.setup-value-on', 'on'); }
                if (value === false) { return t('script.recovery.setup-value-off', 'off'); }
                if (value === null) { return t('script.recovery.setup-value-blank', 'blank'); }
                return String(value);
            };
            const parts = changes.filter(change => change && typeof change.label === 'string').map(change => {
                const label = typeof change.label_key === 'string' && change.label_key
                    ? translateUiMessage(change.label_key, change.label)
                    : change.label;
                if (!Object.hasOwn(change, 'was')) {
                    return label;
                }
                return t('script.recovery.setup-change', '{setting} (was {was}, now {now})',
                    {setting: label, was: formatValue(change.was), now: formatValue(change.now)});
            });
            return parts.length
                ? parts.reduce((first, rest) => t('script.recovery.setup-change-join', '{first}; {rest}', {first, rest}))
                : t('script.recovery.setup-change-other', 'other run settings');
        }

        function formatDeliveryProblems(problems, fallback) {
            const reasons = {
                unknown_clip: () => t('delivery.reason.unknown_clip', 'unknown delivery clip'),
                narrator: () => t('delivery.reason.narrator', 'narrator lines cannot use delivery clips'),
                not_clone: () => t('delivery.reason.not_clone', 'only clone voices can use delivery clips'),
                clip_missing: () => t('delivery.reason.clip_missing', 'the voice has no such clip at this line'),
                clip_invalid: () => t('delivery.reason.clip_invalid', 'the clip record is incomplete'),
                clip_stale: () => t('delivery.reason.clip_stale', 'the clip was made for a different reference'),
                voice_invalid: () => t('delivery.reason.voice_invalid', 'the voice timeline is malformed'),
                lines_invalid: () => t('delivery.reason.lines_invalid', 'the saved delivery clip assignments are malformed'),
                speaker_mismatch: () => t('delivery.reason.speaker_mismatch', 'the line is not spoken by this voice'),
                file_missing: () => t('delivery.reason.file_missing', 'the clip file is missing or unreadable'),
                clip_changed: () => t('delivery.reason.clip_changed', 'the clip file changed after it was registered'),
                reference_changed: () => t('delivery.reason.reference_changed', "the voice's reference audio changed after the clip was made"),
            };
            const lines = [];
            for (const [index, entries] of Object.entries(problems)) {
                if (!Array.isArray(entries)) { return fallback; }
                for (const entry of entries) {
                    if (!Object.hasOwn(reasons, entry?.reason)) { return fallback; }
                    lines.push(t('delivery.refused-line', 'chunk {index} ({voice}: {reason})', {
                        index, voice: [entry.speaker, entry.clip].filter(Boolean).join(' '), reason: reasons[entry.reason]()
                    }));
                }
            }
            return lines.join('; ') || fallback;
        }

        function formatPromptStepLabel(step) {
            const labels = {
                'Step 1': () => t('error.prompts.step.step1', 'Step 1'),
                'Step 2': () => t('error.prompts.step.step2', 'Step 2'),
                'Step 3': () => t('error.prompts.step.step3', 'Step 3'),
                'Single-pass': () => t('error.prompts.step.single_pass', 'Single-pass'),
            };
            return Object.hasOwn(labels, step) ? labels[step]() : step;
        }

        // The one decision about which text a server refusal shows (Rule 15).
        function describeApiError(error) {
            const english = error?.message || String(error);
            const key = error?.messageKey;
            if (typeof key !== 'string' || !key) {
                return english;
            }
            let values = error?.messageValues && typeof error.messageValues === 'object'
                ? error.messageValues : {};
            if (Array.isArray(error?.data?.setup_changes) && Object.hasOwn(values, 'settings')) {
                values = {...values, settings: formatSetupChanges(error.data.setup_changes)};
            }
            if (key === 'error.generation.delivery_clips_unusable' && error?.data?.delivery_problems) {
                values = {...values, lines: formatDeliveryProblems(error.data.delivery_problems, values.lines)};
            }
            if ((key === 'error.prompts.unescaped_braces' || key === 'error.prompts.saved_unescaped_braces')
                    && typeof values.step === 'string') {
                values = {...values, step: formatPromptStepLabel(values.step)};
            }
            const hasValues = Object.keys(values).length > 0;
            if (key.startsWith('safety') && !hasValues) {
                const {primary, secondary} = tSafety(key, english);
                return secondary === null ? primary : primary + '\n' + secondary;
            }
            const translated = hasValues ? formatServerValues(key, english, values) : translateUiMessage(key, english);
            if (!key.startsWith('safety') || translated === english) {
                return translated;
            }
            return translated + '\n' + english;
        }

        function setFieldFeedback(fieldId, message = null) {
            const field = document.getElementById(fieldId);
            let error = document.getElementById(fieldId + '-error');
            if (!message) {
                field.removeAttribute('aria-invalid');
                if (error) { error.hidden = true; }
                return;
            }
            if (!error) {
                error = document.createElement('div');
                error.id = fieldId + '-error';
                error.className = 'field-error small mt-1';
                error.setAttribute('role', 'alert');
                field.insertAdjacentElement('afterend', error);
                const described = new Set((field.getAttribute('aria-describedby') || '').split(/\s+/).filter(Boolean));
                described.add(error.id);
                field.setAttribute('aria-describedby', [...described].join(' '));
                field.addEventListener('input', () => setFieldFeedback(fieldId));
                field.addEventListener('change', () => setFieldFeedback(fieldId));
            }
            error.replaceChildren(message);
            error.hidden = false;
            field.setAttribute('aria-invalid', 'true');
            field.focus();
        }

        function showConfirm(message, {title = t('core.confirm.title', 'Confirm action'), actionLabel = t('core.confirm.continue', 'Continue'), danger = false} = {}) {
            const confirmation = confirmQueue.then(() => new Promise((resolve, reject) => {
                const body = document.getElementById('confirmModalBody');
                body.textContent = message;
                const modalElement = document.getElementById('confirmModal');
                const modal = new bootstrap.Modal(modalElement);
                const okBtn = document.getElementById('confirmModalOk');
                const cancelBtn = document.getElementById('confirmModalCancel');
                document.getElementById('confirmModalTitle').textContent = title;
                okBtn.textContent = actionLabel;
                okBtn.classList.toggle('btn-danger', danger);
                okBtn.classList.toggle('btn-primary', !danger);
                let shown = false;
                let answered = false;
                let decision = false;

                function cleanup() {
                    okBtn.removeEventListener('click', onOk);
                    cancelBtn.removeEventListener('click', onCancel);
                    modalElement.removeEventListener('hidden.bs.modal', onHidden);
                    modalElement.removeEventListener('shown.bs.modal', onShown);
                }
                function finish(value) {
                    if (answered) { return; }
                    answered = true;
                    decision = value;
                    okBtn.removeEventListener('click', onOk);
                    cancelBtn.removeEventListener('click', onCancel);
                    if (shown) { modal.hide(); }
                }
                function onShown() {
                    shown = true;
                    if (answered) { modal.hide(); }
                }
                function onOk() { finish(true); }
                function onCancel() { finish(false); }
                function onHidden() {
                    cleanup();
                    modal.dispose();
                    resolve(decision);
                }

                okBtn.addEventListener('click', onOk);
                cancelBtn.addEventListener('click', onCancel);
                modalElement.addEventListener('hidden.bs.modal', onHidden);
                modalElement.addEventListener('shown.bs.modal', onShown);
                try {
                    modal.show();
                } catch (error) {
                    cleanup();
                    modal.dispose();
                    reject(error);
                }
            }));
            confirmQueue = confirmation.catch(() => {});
            return confirmation;
        }

        let presetEditorPending = false;
        // The modal's own fallback validation text. English picks "a" or "an"
        // from the label; the two keys exist so each locale can word the
        // sentence its own way instead of receiving an English article.
        function getPresetNameRequiredMessage(nameLabel) {
            return /^[aeiou]/i.test(nameLabel)
                ? t('core.preset.enter-name.an', 'Enter an {label}.', {label: nameLabel.toLowerCase()})
                : t('core.preset.enter-name.a', 'Enter a {label}.', {label: nameLabel.toLowerCase()});
        }

        async function showPresetEditor({title, name = '', description = '', includeDescription = true, validateName = () => '', nameLabel = t('core.preset.name', 'Preset name'), descriptionLabel = t('core.preset.description', 'Description (optional)'), descriptionPlaceholder = t('core.preset.description-placeholder', 'When should it be used?'), actionLabel = t('core.preset.save', 'Save preset'), helperText = t('core.preset.helper', 'Enter a name for this preset. Using an existing name replaces that saved preset.'), submitValues = null, allowEmptyName = false}) {
            if (presetEditorPending) { return null; }
            presetEditorPending = true;
            const editing = confirmQueue.then(() => new Promise((resolve, reject) => {
                const element = document.getElementById('presetEditorModal');
                const form = document.getElementById('preset-editor-form');
                const nameField = document.getElementById('preset-editor-name');
                const descriptionField = document.getElementById('preset-editor-description');
                const error = document.getElementById('preset-editor-error');
                const cancel = document.getElementById('preset-editor-cancel');
                document.getElementById('presetEditorTitle').textContent = title;
                document.getElementById('preset-editor-name-label').textContent = nameLabel;
                document.getElementById('preset-editor-description-label').textContent = descriptionLabel;
                document.getElementById('preset-editor-submit').textContent = actionLabel;
                document.getElementById('preset-editor-help').textContent = helperText;
                descriptionField.placeholder = descriptionPlaceholder;
                document.getElementById('preset-editor-description-group').hidden = !includeDescription;
                nameField.value = name;
                descriptionField.value = description;
                nameField.removeAttribute('aria-invalid');
                error.textContent = '';
                const modal = new bootstrap.Modal(element);
                let result = null;
                let answered = false;
                let shown = false;
                let submitting = false;
                const submitButton = document.getElementById('preset-editor-submit');
                function setSubmitting(pending) {
                    submitting = pending;
                    nameField.disabled = descriptionField.disabled = cancel.disabled = submitButton.disabled = pending;
                }
                setSubmitting(false);
                function onHide(event) { if (submitting) { event.preventDefault(); } }
                async function submit(values) {
                    setSubmitting(true);
                    error.textContent = '';
                    nameField.removeAttribute('aria-invalid');
                    try {
                        const receipt = await submitValues(values);
                        setSubmitting(false);
                        finish({...values, receipt});
                    } catch (failure) {
                        console.error('Text dialog submission failed', failure);
                        error.textContent = failure.message || t('core.preset.unconfirmed', 'The change was not confirmed. Check the app connection before trying again.');
                    } finally { setSubmitting(false); }
                }
                function cleanup() {
                    element.removeEventListener('hide.bs.modal', onHide);
                    form.removeEventListener('submit', onSubmit);
                    cancel.removeEventListener('click', onCancel);
                    element.removeEventListener('shown.bs.modal', onShown);
                    element.removeEventListener('hidden.bs.modal', onHidden);
                }
                function finish(value) {
                    if (answered || submitting) { return; }
                    answered = true;
                    result = value;
                    if (shown) { modal.hide(); }
                }
                function onSubmit(event) {
                    event.preventDefault();
                    if (answered || submitting) { return; }
                    const value = nameField.value.trim();
                    const message = value || allowEmptyName ? validateName(value) : getPresetNameRequiredMessage(nameLabel);
                    if (message) {
                        error.textContent = message;
                        nameField.setAttribute('aria-invalid', 'true');
                        nameField.focus();
                        return;
                    }
                    const values = {name: value, description: includeDescription ? descriptionField.value.trim() : ''};
                    if (submitValues) { submit(values); } else { finish(values); }
                }
                function onCancel() { finish(null); }
                function onShown() {
                    shown = true;
                    if (answered) { modal.hide(); }
                    else { nameField.focus(); }
                }
                function onHidden() {
                    cleanup();
                    modal.dispose();
                    resolve(result);
                }
                element.addEventListener('hide.bs.modal', onHide);
                form.addEventListener('submit', onSubmit);
                cancel.addEventListener('click', onCancel);
                element.addEventListener('shown.bs.modal', onShown);
                element.addEventListener('hidden.bs.modal', onHidden);
                try { modal.show(); }
                catch (error) { cleanup(); modal.dispose(); reject(error); }
            }));
            confirmQueue = editing.catch(() => {});
            try { return await editing; }
            finally { presetEditorPending = false; }
        }

        async function reloadPageAfterConfirmation() {
            if (!await showConfirm(formatUiSafetyText('safety.core.reload', 'Reload the page? Unsaved changes may be lost.'), {title: t('safety.core.reload.title', 'Reload page?'), actionLabel: t('core.confirm.reload', 'Reload'), danger: true})) { return; }
            location.reload();
        }

        // Confirm remote usage before starting long-running jobs. The app does
        // not know the provider's pricing or account balance.
        async function confirmIfRemote(taskLabel, failoverOnly = false) {
            if (failoverOnly && !failoverIsRemote) { return true; }
            if (currentIsRemote) {
                return await showConfirm(
                    t('core.remote.charges', 'This will run {task} on your REMOTE LLM profile and may incur usage charges from your provider. Continue on remote, or Cancel and switch to Local in Setup first?', {task: taskLabel}),
                    {title: t('core.remote.charges.title', 'Remote usage charges'), actionLabel: t('core.remote.charges.action', 'Continue on remote'), danger: false});
            }
            if (failoverIsRemote) {
                // Server-computed: failover is on and the other profile is remote.
                return await showConfirm(
                    t('core.remote.failover', '{task} runs on Local, but failover is on: if Local gives up (retries run out or a content-policy refusal) the rest of the run switches to your REMOTE LLM and may incur usage charges from your provider. Continue, or Cancel and turn failover off in Setup?', {task: taskLabel}),
                    {title: t('core.remote.failover.title', 'Remote failover charges'), actionLabel: t('core.remote.failover.action', 'Continue with failover'), danger: false});
            }
            return true;
        }

        async function ensureScriptStartConfirmed(taskLabel, failoverOnly = false) {
            const button = document.getElementById('btn-gen-script');
            if (button.disabled) { return false; }
            button.disabled = true;
            let approved = false;
            try {
                approved = await confirmIfRemote(taskLabel, failoverOnly);
                return approved;
            } catch (error) {
                console.error('Script start confirmation failed:', error);
                showToast(t('script.run.confirm-failed', 'Could not confirm this script run. Check the connection and try again.'), 'error');
                return false;
            } finally {
                if (!approved) { button.disabled = false; }
            }
        }

        // navigator.clipboard exists only in a secure context (https, or
        // http on localhost). Pinokio reaches the app through other hosts
        // too, and there it is undefined - "Cannot read properties of
        // undefined (reading 'writeText')" on every Copy button (#594). So:
        // the modern API where it exists, the old execCommand path where it
        // doesn't, and if both fail the text is put where the user can copy
        // it by hand rather than a toast that says it cannot be done.
        function showManualCopy(text, what) {
            const copying = confirmQueue.then(() => new Promise((resolve, reject) => {
                const element = document.getElementById('manualCopyModal');
                const field = document.getElementById('manual-copy-text');
                const close = document.getElementById('manual-copy-close');
                document.getElementById('manualCopyTitle').textContent = t('core.copy.manual-title', 'Copy {what} manually', {what});
                field.value = text;
                const modal = new bootstrap.Modal(element);
                let shown = false;
                let closing = false;
                function onShown() {
                    shown = true;
                    if (closing) { modal.hide(); }
                    else { field.focus(); field.select(); }
                }
                function onClose() {
                    closing = true;
                    if (shown) { modal.hide(); }
                }
                function cleanup() {
                    element.removeEventListener('shown.bs.modal', onShown);
                    element.removeEventListener('hidden.bs.modal', onHidden);
                    close.removeEventListener('click', onClose);
                    field.value = '';
                }
                function onHidden() {
                    cleanup();
                    modal.dispose();
                    resolve();
                }
                element.addEventListener('shown.bs.modal', onShown);
                element.addEventListener('hidden.bs.modal', onHidden);
                close.addEventListener('click', onClose);
                try { modal.show(); }
                catch (error) { cleanup(); modal.dispose(); reject(error); }
            }));
            confirmQueue = copying.catch(() => {});
            return copying;
        }

        async function copyToClipboard(text, what = t('core.copy.default-subject', 'Text')) {
            if (navigator.clipboard && navigator.clipboard.writeText) {
                try {
                    await navigator.clipboard.writeText(text);
                    showToast(t('core.copy.copied', '{what} copied to the clipboard.', {what}), 'success');
                    return true;
                } catch (e) { /* fall through to the legacy path */ }
            }
            const area = document.createElement('textarea');
            area.value = text;
            area.setAttribute('readonly', '');
            area.style.position = 'fixed';
            area.style.left = '-9999px';
            document.body.appendChild(area);
            area.select();
            let copied = false;
            try { copied = document.execCommand('copy'); } catch (e) { copied = false; }
            document.body.removeChild(area);
            if (copied) {
                showToast(t('core.copy.copied', '{what} copied to the clipboard.', {what}), 'success');
                return true;
            }
            await showManualCopy(text, what);
            return false;
        }

        function escapeHtml(str) {
            if (str == null) { return ''; }
            return String(str)
                .replace(/&/g, '&amp;')
                .replace(/</g, '&lt;')
                .replace(/>/g, '&gt;')
                .replace(/"/g, '&quot;')
                .replace(/'/g, '&#39;');
        }

        function getInlineStringArgument(value) {
            return escapeHtml(JSON.stringify(String(value)));
        }

        // Use for text and quoted HTML attributes, never script/style contexts.
        function getEscapedHtml(parts, ...values) {
            return parts.reduce((html, part, index) => html + part
                + (index < values.length ? escapeHtml(values[index]) : ''), '');
        }

        // Parse a numeric input's value, falling back to `def` when the field is
        // empty/non-numeric. Uses Number.isFinite (not `|| def`) so a deliberate 0
        // is preserved rather than treated as falsy.
        // generation.chunk_size drives only the legacy generate_script.py CLI;
        // the UI no longer shows it, but the saved value round-trips so the
        // config stays valid for that path.
        let legacyChunkSize = 3000;

        function getNumFieldValue(id, def, isInt = false) {
            const raw = document.getElementById(id).value;
            const v = isInt ? (raw.trim() ? Number(raw) : NaN) : parseFloat(raw);
            return Number.isFinite(v) ? v : def;
        }

        // "2000, 4000, 6000" -> [2000, 4000, 6000]; an empty box means the default,
        // anything that is not a positive integer is an error, not a silent drop.
        function getConfigValidationError(id, message) {
            const error = new Error(message);
            error.fieldId = id;
            return error;
        }

        function openConfigField(field) {
            const section = field.closest('[data-settings-section]');
            if (section) { openSetupSettingsSection(section.id, false); }
            const focusField = () => { field.focus({preventScroll: true}); field.scrollIntoView({block: 'center', behavior: 'instant'}); };
            let waiting = false;
            for (let parent = field.parentElement; parent; parent = parent.parentElement) {
                if (parent.tagName === 'DETAILS') { parent.open = true; }
                if (parent.classList.contains('collapse') && !parent.classList.contains('show')) {
                    waiting = true;
                    parent.addEventListener('shown.bs.collapse', focusField, {once: true});
                    bootstrap.Collapse.getOrCreateInstance(parent, {toggle: false}).show();
                }
            }
            if (!waiting) { focusField(); }
        }

        function showConfigValidationError(error) {
            const field = error.fieldId ? document.getElementById(error.fieldId) : null;
            if (field) {
                if (typeof revealExpertSettingsFor === 'function') { revealExpertSettingsFor(field); }
                openConfigField(field);
            }
            showToast(error.message, 'error');
        }

        function getOptionalNumberInput(id, label) {
            const raw = document.getElementById(id).value.trim();
            if (!raw) { return null; }
            const value = Number(raw);
            if (!Number.isFinite(value)) {
                throw getConfigValidationError(id, t('core.field.number', '{label} must be a number.', {label}));
            }
            return value;
        }

        function getOptionalTokenInput(id, label) {
            const value = getOptionalNumberInput(id, label);
            if (value !== null && (!Number.isSafeInteger(value) || value <= 0)) {
                throw getConfigValidationError(id, t('core.field.token', '{label} must be a positive whole number or blank.', {label}));
            }
            return value;
        }

        // Voice Design text length (#1232): whole numbers 1-500, min <= max.
        function getDesignTextRangeInput() {
            const read = (id, label, def) => {
                const value = getOptionalNumberInput(id, label);
                if (value === null) { return def; }
                if (!Number.isSafeInteger(value) || value < 1 || value > 500) {
                    throw getConfigValidationError(id, t('core.design.range', '{label} must be a whole number from 1 to 500.', {label}));
                }
                return value;
            };
            const min = read('design-text-min-chars', t('core.design.text-min', 'Voice Design text minimum'), 12);
            const max = read('design-text-max-chars', t('core.design.text-max', 'Voice Design text maximum'), 500);
            if (min > max) {
                throw getConfigValidationError('design-text-min-chars', t('core.design.min-over-max', 'Voice Design text minimum is larger than the maximum.'));
            }
            return {design_text_min_chars: min, design_text_max_chars: max};
        }

        function getIntListInput(id, label, def) {
            const raw = document.getElementById(id).value.trim();
            if (!raw) { return def; }
            const tokens = raw.split(',').map(token => token.trim());
            if (tokens.some(token => !/^[1-9]\d*$/.test(token))) {
                throw getConfigValidationError(id, t('core.field.int-list', '{label}: use positive whole numbers separated by commas.', {label}));
            }
            const values = tokens.map(Number);
            if (values.some(value => !Number.isSafeInteger(value))) {
                throw getConfigValidationError(id, t('core.field.int-list', '{label}: use positive whole numbers separated by commas.', {label}));
            }
            return values;
        }

        function isTaskFailed(status) {
            if (!status) { return false; }
            if ((status.tasks || []).some(task => ['failed', 'incomplete'].includes(task.status))) { return true; }
            if (['failed', 'incomplete'].includes(status.status)) { return true; }
            if (status.status === 'cancelled') { return false; }
            const logs = status.logs || [];
            for (let i = logs.length - 1; i >= 0; i--) {
                const line = String(logs[i]).trim();
                if (/^Task \S+ completed successfully\.$/i.test(line)) { return false; }
                if (/^Task \S+ (?:cancelled\.|was cancelled\s*\()/i.test(line)) { return false; }
                if (/^Task \S+ (?:was killed by |failed with return code|completed, but [1-9]\d* section\(s\))/i.test(line)) { return true; }
                if (/^(?:\[ERROR\]|Error:)/i.test(line)) { return true; }
            }
            return logs.some(log => {
                const text = String(log).trim();
                // Collision messages are neutral even if the saved filename contains "Error".
                if (/^\[\d+\] Skipping — saved script '[^']*' (?:already exists\. Choose version or replace explicitly\.|now exists\.)$/.test(text)) { return false; }
                const line = text
                    .replace(/\b(?:0|zero|no)\s+(?:(?:batch\(es\)|section\(s\)|batches|sections)\s+)?(?:errors?|failures?|failed)\b(?:\s+or\s+(?:errors?|failures?))?/gi, '')
                    .replace(/\b(?:errors?|failed|failures?)\s*(?:count\s*)?[:=]\s*0(?!\d|\.\d)/gi, '')
                    .replace(/\bwithout (?:any |recorded )?(?:errors?|failures?|failed)(?: or skipped sections)?\b/gi, '');
                return /\b(error|errors|failed|failure|failures)\b/i.test(line);
            });
        }

        // --- Desktop notifications ---
        // The English labels stay here as data; getTaskLabel() translates at use
        // time, because this map is created once at load and a locale switch
        // must change the next notification rather than only a reload.
        const TASK_LABELS = {
            script: 'Script generation',
            review: 'Script review',
            word_timing: 'Word timing',
            speech_verification: 'Speech verification',
            outlier_check: 'Acoustic outlier check',
            nicknames: 'Nickname discovery',
            cast_list: 'Cast list',
            persona: 'Persona generation',
            audio: 'Audio generation',
            batch_review: 'Batch review',
            batch_script: 'Batch script generation',
            lora_training: 'LoRA training',
            voicelab: 'Voice Lab pipeline',
            preparer: 'Dataset preparer',
            batch_preparer: 'Dataset preparer batch',
            dataset_builder: 'Dataset builder batch',
            book_preflight: 'Book test',
            benchmark: 'Benchmark',
            audacity_export: 'Audacity export',
            m4b_export: 'M4B export',
        };

        // The authored English above also reaches app-workspace.js's task list,
        // which is why it stays a map; a translated label is produced here, at
        // use time, since the map is built once at load. The literals below are
        // the catalog source the harvest reads, and this module's test pins each
        // one equal to TASK_LABELS so the two cannot drift (Rule 15).
        function getTaskLabel(taskName) {
            switch (taskName) {
                case 'script': return t('core.task-label.script', 'Script generation');
                case 'review': return t('core.task-label.review', 'Script review');
                case 'word_timing': return t('core.task-label.word-timing', 'Word timing');
                case 'speech_verification': return t('core.task-label.speech-verification', 'Speech verification');
                case 'outlier_check': return t('core.task-label.outlier-check', 'Acoustic outlier check');
                case 'nicknames': return t('core.task-label.nicknames', 'Nickname discovery');
                case 'cast_list': return t('core.task-label.cast-list', 'Cast list');
                case 'persona': return t('core.task-label.persona', 'Persona generation');
                case 'audio': return t('core.task-label.audio', 'Audio generation');
                case 'batch_review': return t('core.task-label.batch-review', 'Batch review');
                case 'batch_script': return t('core.task-label.batch-script', 'Batch script generation');
                case 'lora_training': return t('core.task-label.lora-training', 'LoRA training');
                case 'voicelab': return t('core.task-label.voicelab', 'Voice Lab pipeline');
                case 'preparer': return t('core.task-label.preparer', 'Dataset preparer');
                case 'batch_preparer': return t('core.task-label.batch-preparer', 'Dataset preparer batch');
                case 'dataset_builder': return t('core.task-label.dataset-builder', 'Dataset builder batch');
                case 'book_preflight': return t('core.task-label.book-preflight', 'Book test');
                case 'benchmark': return t('core.task-label.benchmark', 'Benchmark');
                case 'audacity_export': return t('core.task-label.audacity-export', 'Audacity export');
                case 'm4b_export': return t('core.task-label.m4b-export', 'M4B export');
                default: return taskName;
            }
        }

        // The one label map for the task-status vocabulary the server sends for
        // per-stage progress (Preparer batch rows, Voice Lab stage pills). One
        // function, so the two panes cannot drift (Rule 15).
        function taskStatusLabel(status) {
            if (status === 'pending') { return t('core.task-status.pending', 'pending'); }
            if (status === 'running') { return t('core.task-status.running', 'running'); }
            if (status === 'skipped') { return t('core.task-status.skipped', 'skipped'); }
            if (status === 'done') { return t('core.task-status.done', 'done'); }
            if (status === 'finished') { return t('core.task-status.finished', 'finished'); }
            if (status === 'failed') { return t('core.task-status.failed', 'failed'); }
            if (status === 'cancelled') { return t('core.task-status.cancelled', 'cancelled'); }
            if (status === 'stopped') { return t('core.task-status.stopped', 'stopped'); }
            if (status === 'idle') { return t('core.task-status.idle', 'idle'); }
            return status;
        }

        // Notify the user that a long-running job finished, but only if they've
        // navigated away from the tab (no point popping up a notification for
        // something they're already watching).
        function getTaskCompletionOutcome(status) {
            const children = status ? (status.tasks || []) : [];
            if (status && (status.status === 'failed' || children.some(task => task.status === 'failed'))) {
                return 'failed';
            }
            if (status && (status.status === 'cancelled' || children.some(task => task.status === 'cancelled'))) {
                return 'cancelled';
            }
            if (status && (status.status === 'incomplete' || children.some(task => task.status === 'incomplete'))) {
                return 'incomplete';
            }
            if (isTaskFailed(status)) { return 'failed'; }
            if (status.status === 'cancelled' || (status.tasks || []).some(task => task.status === 'cancelled')) { return 'cancelled'; }
            for (const line of (status.logs || []).slice().reverse()) {
                if (/^Task \S+ completed successfully\.$/i.test(String(line).trim())) { return 'finished'; }
                if (/^Task \S+ was killed by /i.test(String(line).trim())) { return 'failed'; }
                if (/^Task \S+ (?:cancelled\.|was cancelled\s*\()/i.test(String(line).trim())) { return 'cancelled'; }
            }
            return 'finished';
        }

        function notifyJobDone(taskName, detail = '', outcome = 'finished', status = null) {
            if (!('Notification' in window) || Notification.permission !== 'granted') { return; }
            if (document.visibilityState === 'visible' && document.hasFocus()) { return; }
            const completion = status ? getTaskCompletionOutcome(status) : outcome;
            const title = completion === 'incomplete'
                ? t('core.notify.incomplete-title', '{task} review incomplete', {task: getTaskLabel(taskName)})
                : `${getTaskLabel(taskName)} ${completion}`;
            const message = detail || (completion === 'incomplete'
                ? t('core.notify.incomplete-body-stage-neutral', 'Some review work is still unfinished. Re-run the review to finish it.')
                : completion === 'failed' || completion === 'cancelled'
                ? t('core.notify.failed-body', 'Open Alexandria to review the activity log and your recovery options.')
                : t('core.notify.finished-body', 'Switch back to Alexandria to see the results.'));
            try {
                new Notification(title, { body: message, icon: '/favicon.ico' });
            } catch (e) { /* notifications are a nice-to-have */ }
        }

        // Ask for permission only from the dedicated notification control.
        let notificationPermissionPending = false;

        function renderNotificationPermission() {
            const button = document.getElementById('notification-enable');
            const status = document.getElementById('notification-status');
            if (!button || !status) { return; }
            const supported = 'Notification' in window;
            const permission = supported ? Notification.permission : 'unsupported';
            button.disabled = notificationPermissionPending || permission !== 'default';
            button.textContent = notificationPermissionPending ? t('core.notify.requesting', 'Requesting notifications…')
                : permission === 'granted' ? t('core.notify.enabled', 'Notifications enabled') : t('core.notify.enable', 'Enable task notifications');
            status.textContent = permission === 'granted'
                ? t('core.notify.status-granted', 'Task updates appear when you are away from Alexandria.')
                : permission === 'denied' ? t('core.notify.status-denied', 'Notifications are blocked. Change this site’s browser permissions to enable them.')
                    : permission === 'unsupported' ? t('core.notify.status-unsupported', 'This browser does not support desktop notifications.')
                        : t('core.notify.status-default', 'Optional: receive desktop updates when tasks finish.');
        }

        async function requestTaskNotifications() {
            if (notificationPermissionPending || !('Notification' in window) || Notification.permission !== 'default') { return; }
            notificationPermissionPending = true;
            renderNotificationPermission();
            try {
                await Notification.requestPermission();
            } catch (error) {
                showToast(t('core.notify.request-failed', 'Could not request notifications. Check this site’s browser permissions and try again.'), 'warning');
            } finally {
                notificationPermissionPending = false;
                renderNotificationPermission();
            }
        }

        renderNotificationPermission();

        // --- Navigation ---
        // Remember the open tab across reloads. restoreTab() runs at the end of
        // app-reports.js (the last script), synchronously during page load, so
        // the Setup tab never gets a frame to flash.
        const TAB_STORAGE_KEY = 'alexandria.activeTab';
        let currentTabName = 'setup';
        function rememberTab(name) {
            try { localStorage.setItem(TAB_STORAGE_KEY, name); } catch (e) { /* private mode */ }
        }
        function getTabLink(name) {
            return Array.from(document.querySelectorAll('.nav-link')).find(link => link.dataset.tab === name);
        }
        function getUrlTabName() {
            const name = window.location.hash.slice(1);
            return getTabLink(name) ? name : null;
        }
        function activateTab(name, updateHistory = true, tabOptions = null) {
            const selectedLink = getTabLink(name);
            if (!selectedLink) { return; }
            const target = document.getElementById(name + '-tab');
            if (!target) { return; }
            if (name !== 'editor') { window.toggleEditorTools?.(false); }
            if (updateHistory && window.location.hash !== '#' + name) {
                window.history.pushState(null, '', '#' + name);
            }
            currentTabName = name;
            rememberTab(name);
            // Remove active class from all links
            document.querySelectorAll('.nav-link').forEach(l => {
                l.classList.remove('active');
                l.removeAttribute('aria-current');
            });
            // Add active to clicked
            selectedLink.classList.add('active');
            selectedLink.setAttribute('aria-current', 'page');
            const advDropdown = document.getElementById('advancedNavDropdown');
            if (advDropdown?.classList) {
                if (selectedLink.closest && selectedLink.closest('.dropdown-menu')) {
                    advDropdown.classList.add('active');
                } else {
                    advDropdown.classList.remove('active');
                }
            }

            // Hide all tabs
            document.querySelectorAll('.tab-content').forEach(t => t.style.display = 'none');
            // Show target tab
            target.style.display = 'block';

            const nav = document.getElementById('navbarNav');
            if (nav.classList.contains('show') && window.innerWidth < 992) {
                bootstrap.Collapse.getOrCreateInstance(nav).hide();
            }

            // Trigger tab specific loads
            window.refreshWorkspaceView?.();
            if (selectedLink.dataset.tab === 'script') { window.refreshReviewRestart?.(); }
            if (selectedLink.dataset.tab === 'setup') {
                pollLmStudioStatus();
            } else if (selectedLink.dataset.tab === 'editor') {
                loadChunks();
            } else if (selectedLink.dataset.tab === 'audio') {
                loadFinalAudio();
            } else if (selectedLink.dataset.tab === 'voices') {
                // Tab-load error boundary (DS3006): this fire-and-forget
                // load must not become an unhandled rejection. A benign
                // superseded/obsolete rejection means a newer load or
                // book already owns the UI, so it stays silent; a real
                // load failure is shown visibly. Await-callers of
                // loadVoices keep their own rejection truth unchanged.
                const voiceLoadOptions = (tabOptions && tabOptions.readOnlyVoices)
                    ? {skipDefaultSave: true} : null;
                const voiceLoad = loadVoices(false, voiceLoadOptions);
                Promise.resolve(voiceLoad).catch(error => {
                    // Silence ONLY explicit local-obsolete errors
                    // (provable local ownership/epoch supersession).
                    // HTTP-status errors and unexpected server book
                    // mismatch (same message text, unmarked) remain
                    // visible, as does any error merely containing
                    // "superseded" (e.g. speaker named 'superseded').
                    // An HTTP-status error stays visible even if a
                    // local-obsolete marker is accidentally present.
                    if (isLocalVoiceLoadObsolete(error)) { return; }
                    showActionError(t('voice.load.failed', 'Could not load voices'), error, t('voice.load.recovery', 'Retry loading Voices; your voice edits are retained.'));
                });
            } else if (selectedLink.dataset.tab === 'designer') {
                loadDesignedVoices();
            } else if (selectedLink.dataset.tab === 'casting') {
                window.loadCastingLibrary?.();
            } else if (selectedLink.dataset.tab === 'training') {
                loadLoraDatasets();
                loadLoraModels();
            } else if (selectedLink.dataset.tab === 'dataset-builder') {
                dsbLoadProjects(dsbCurrentProject);
            } else if (selectedLink.dataset.tab === 'preparer') {
                loadPreparerOutputs();
                loadPreparerSpeakerPackages();
            } else if (selectedLink.dataset.tab === 'voicelab') {
                loadVoicelabConfig();
                voicelabInspect();
                refreshVoicelabHealth();
            } else if (selectedLink.dataset.tab === 'reports') {
                loadReports();
                loadCheckpoints();
                loadRunHistory();
                refreshBenchmarkStatus();
            }
            if (name === 'script') { window.refreshScriptIngestFacts?.(); }
        }
        function restoreTab() {
            let saved = null;
            try { saved = localStorage.getItem(TAB_STORAGE_KEY); } catch (e) { /* private mode */ }
            const name = getUrlTabName() || (getTabLink(saved) ? saved : 'setup');
            window.history.replaceState(null, '', '#' + name);
            if (name !== currentTabName) { activateTab(name, false); }
        }
        function onTabHistoryChange() {
            const name = getUrlTabName() || 'setup';
            if (name !== currentTabName) { activateTab(name, false); }
        }
        function bindTabNavigationListeners(readyEvent) {
            document.querySelectorAll('.nav-link').forEach(link => {
                link.addEventListener('click', (e) => {
                    e.preventDefault();
                    // A nav-link without a data-tab belongs to something else — the
                    // Advanced dropdown toggle. getTabLink(undefined) would happily
                    // match it, so it must never reach the navigation logic.
                    const tab = e.currentTarget.dataset.tab;
                    if (!tab) { return; }
                    activateTab(tab);
                });
            });
            window.addEventListener('popstate', onTabHistoryChange);
            window.addEventListener('hashchange', onTabHistoryChange);
            // A link clicked after restoreTab() but before this ran only changed the URL.
            if (readyEvent) { onTabHistoryChange(); }
        }
        document.getElementById('skip-main-link')?.addEventListener('click', event => {
            const main = document.getElementById('app-main');
            if (!main) { return; }
            event.preventDefault();
            main.focus({ preventScroll: true });
            const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
            main.scrollIntoView({ behavior: reducedMotion ? 'instant' : 'smooth', block: 'start' });
        });

        // --- LLM model picker: ask the Base URL what it serves ---
        let llmModelRequestSequence = 0;
        async function refreshLlmModels() {
            const hint = document.getElementById('llm-model-hint');
            const list = document.getElementById('llm-model-options');
            const baseUrl = document.getElementById('llm-url').value.trim();
            const sequence = ++llmModelRequestSequence;
            const mode = currentLlmMode;
            let profile;
            const isCurrent = () => {
                if (sequence !== llmModelRequestSequence || mode !== currentLlmMode) { return false; }
                try { return !profile || JSON.stringify(profile) === JSON.stringify(getEditedLlmProfile()); }
                catch (e) { return false; }
            };
            if (!baseUrl) { hint.textContent = t('setup.llm.models.base-url-first', 'Set the Base URL first.'); return; }
            hint.textContent = t('setup.llm.models.fetching', 'Fetching model list...');
            try {
                profile = getEditedLlmProfile();
                const r = await API.post('/api/llm/models', profile);
                if (!isCurrent()) { return; }
                list.innerHTML = '';
                (r.models || []).forEach(id => {
                    const opt = document.createElement('option');
                    opt.value = id;
                    list.appendChild(opt);
                });
                if (r.error) {
                    hint.textContent = t('setup.llm.models.error', 'Could not list models: {error}', {error: r.error});
                } else if (pluralForm(r.models.length) === 'one') {
                    hint.textContent = t('setup.llm.models.available-one', '{count} model available - start typing to pick one.', {count: r.models.length});
                } else if (r.models.length) {
                    hint.textContent = t('setup.llm.models.available', '{count} models available - start typing to pick one.', {count: r.models.length});
                } else {
                    hint.textContent = t('setup.llm.models.none', 'Server reports no models loaded.');
                }
            } catch (e) {
                if (isCurrent()) { hint.textContent = t('setup.llm.models.error', 'Could not list models: {error}', {error: e.message}); }
            }
        }
        function bindLlmModelPickerListeners() {
            document.getElementById('llm-model-refresh').addEventListener('click', refreshLlmModels);
            document.getElementById('llm-model').addEventListener('focus', () => {
                if (!document.getElementById('llm-model-options').children.length) { refreshLlmModels(); }
            });
        }
        function toggleLlmKeyVisibility() {
            const input = document.getElementById('llm-key');
            const button = document.getElementById('llm-key-toggle');
            const visible = input.type === 'password';
            input.type = visible ? 'text' : 'password';
            button.textContent = visible ? t('setup.llm.key.hide', 'Hide key') : t('setup.llm.llm-key-toggle.button', 'Show key');
            button.setAttribute('aria-pressed', String(visible));
        }

        // --- Theme ---
        const THEMES = [
            { key: 'light',       icon: 'fa-sun' },
            { key: 'night',       icon: 'fa-moon' },
            { key: 'super-night', icon: 'fa-circle' },
            { key: 'cyberpunk',   icon: 'fa-bolt' },
            { key: 'bread',       icon: 'fa-bread-slice' },
            { key: 'leek',        icon: 'fa-leaf' },
            { key: 'pc98',        icon: 'fa-floppy-disk' },
            { key: 'pc98-dark',   icon: 'fa-terminal' },
        ];

        // One resolution policy for the initial theme: an explicit stored choice
        // wins, otherwise the OS colour scheme picks the theme (dark -> night),
        // otherwise light. The anti-flash snippet in index.html mirrors this so
        // first paint and the runtime listener cannot disagree.
        function isKnownTheme(stored) {
            return THEMES.some(theme => theme.key === stored);
        }
        function resolveThemeKey(stored, osDark) {
            if (isKnownTheme(stored)) { return stored; }
            return osDark ? 'night' : 'light';
        }
        function prefersDarkNow() {
            try { return !!(window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches); }
            catch (e) { return false; }
        }
        function storedThemeKey() {
            try { return localStorage.getItem('alex-theme'); } catch (e) { return null; }
        }

        // persist=false applies a theme derived from the OS without turning it
        // into an explicit user choice. Only cycleTheme() (the theme button)
        // persists, so a stored choice stops the OS from overriding it.
        function applyTheme(key, persist = true) {
            const html = document.documentElement;
            if (key === 'light') {
                html.removeAttribute('data-theme');
            } else {
                html.setAttribute('data-theme', key);
            }
            renderThemeControl();
            if (typeof CSSTransition !== 'undefined') {
                for (const transition of document.getAnimations()) {
                    const property = transition.transitionProperty;
                    if (transition instanceof CSSTransition && (property === 'color' || property.endsWith('-color') || property === 'box-shadow')) {
                        transition.finish();
                    }
                }
            }
            if (persist) {
                try { localStorage.setItem('alex-theme', key); } catch (e) { /* storage blocked; theme still applies for this page */ }
            }
        }

        function getThemeLabel(key) {
            if (key === 'night') { return t('shell.theme.night', 'Night'); }
            if (key === 'super-night') { return t('shell.theme.super-night', 'Super Night'); }
            if (key === 'cyberpunk') { return t('shell.theme.cyberpunk', 'Cyberpunk'); }
            if (key === 'bread') { return t('shell.theme.bread', 'Bread'); }
            if (key === 'leek') { return t('shell.theme.leek', 'Leek'); }
            if (key === 'pc98') { return t('shell.theme.pc98', 'PC-98 Light'); }
            if (key === 'pc98-dark') { return t('shell.theme.pc98-dark', 'PC-98 Dark'); }
            return t('shell.theme.light', 'Light');
        }

        function renderThemeControl() {
            const current = document.documentElement.getAttribute('data-theme') || 'light';
            const theme = THEMES.find(theme => theme.key === current) || THEMES[0];
            const next = THEMES[(THEMES.indexOf(theme) + 1) % THEMES.length];
            document.getElementById('theme-icon').className = `fas ${theme.icon}`;
            document.getElementById('theme-label').textContent = t('shell.theme.current-label', 'Theme: {theme}', {theme: getThemeLabel(theme.key)});
            const action = t('shell.theme.action', 'Current theme: {current}. Switch to {next}.', {current: getThemeLabel(theme.key), next: getThemeLabel(next.key)});
            const button = document.getElementById('theme-toggle');
            button.title = action;
            button.setAttribute('aria-label', action);
        }

        function cycleTheme() {
            const current = document.documentElement.getAttribute('data-theme') || 'light';
            const idx = THEMES.findIndex(t => t.key === current);
            const next = THEMES[(idx + 1) % THEMES.length];
            applyTheme(next.key);
        }

        // Sync button label/icon with whatever the anti-flash snippet already
        // applied, and follow the OS until the user makes an explicit choice.
        // Kept after this marker so slice-based tests can load the pure theme
        // helpers without triggering DOM-dependent initialisation.
        function initTheme() {
            applyTheme(resolveThemeKey(storedThemeKey(), prefersDarkNow()), false);
            try {
                const media = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)');
                if (media && typeof media.addEventListener === 'function') {
                    media.addEventListener('change', () => {
                        // Only a VALID stored key counts as an explicit choice.
                        // Use the same validator as the resolver: a corrupt or
                        // legacy value must not freeze the theme against the OS.
                        if (!isKnownTheme(storedThemeKey())) {
                            applyTheme(resolveThemeKey(null, media.matches), false);
                        }
                    });
                }
            } catch (e) { /* matchMedia unsupported: the initial resolution still stands */ }
        }
        initTheme();

        function createSerializedSaveQueue({ write, delay = 500, onDirty = () => {}, onSaved = () => {}, onError = () => {}, guardAmbiguous = false }) {
            let pending = null;
            let inFlight = null;
            let timer = null;
            let revision = 0;
            let savedRevision = 0;
            // Ambiguous outcome (DS3014, voice queue only): a write that
            // failed WITHOUT a definite server refusal (400/409/422) may
            // have committed. Ordinary implicit flushes (navigation,
            // reads, timers, pagehide) must not auto-replay it; the
            // existing explicit Discard-edits-and-reload recovery (which
            // discards + clears this flag) is the reconciliation path.
            // Generic queues opt out entirely (guardAmbiguous=false).
            let ambiguous = false;

            // ONE canonical flush policy for guarded queues: an ordinary
            // implicit flush must refuse an ambiguous outcome without
            // sending; {explicitRetry:true} or discard may reconcile it.
            async function flush(options = {}) {
                if (guardAmbiguous && ambiguous && isDirty() && !options.explicitRetry) {
                    // Surface the blocked outcome (timer callers swallow
                    // the throw) without making another write; the
                    // retained draft and explicit recovery stay intact.
                    const blocked = new Error('Voice save outcome is unconfirmed and is retained for explicit recovery. Use Discard edits and reload in Voices to reconcile before retrying.');
                    onError(blocked);
                    throw blocked;
                }
                clearTimeout(timer);
                timer = null;
                if (inFlight) {
                    await inFlight;
                    if (pending) { return flush(); }
                    return;
                }
                if (!pending) { return; }
                const run = async () => {
                    while (pending) {
                        const batch = pending;
                        pending = null;
                        try {
                            await write(batch.value, batch.revision);
                        } catch (error) {
                            if (!pending) { pending = batch; }
                            if (guardAmbiguous) {
                                // Sticky: a later definite refusal does
                                // not prove an earlier unknown attempt
                                // did not commit. Only a successful
                                // validated ACK or explicit discard
                                // clears historical ambiguity. An owned
                                // pre-send refusal (explicitly marked
                                // voiceSaveNotSent) provably sent no
                                // request, so it never ADDS ambiguity —
                                // but it also never clears a prior one.
                                if (error?.voiceSaveNotSent !== true) {
                                    ambiguous = ambiguous || !isDefiniteVoiceSaveRefusal(error);
                                }
                            }
                            onError(error);
                            throw error;
                        }
                        ambiguous = false;
                        savedRevision = batch.revision;
                        if (savedRevision === revision) { onSaved(); }
                    }
                };
                inFlight = run();
                try {
                    await inFlight;
                } finally {
                    inFlight = null;
                }
            }

            function enqueue(value) {
                pending = { value: JSON.parse(JSON.stringify(value)), revision: ++revision };
                onDirty();
                clearTimeout(timer);
                timer = setTimeout(() => { flush().catch(error => { reportBrowserFailure('save_flush_timer', error); }); }, delay);
            }

            function isDirty() {
                return savedRevision !== revision;
            }

            async function discard() {
                clearTimeout(timer);
                timer = null;
                const discardedRevision = revision;
                pending = null;
                if (inFlight) {
                    try { await inFlight; } catch (error) { /* This failed draft was explicitly discarded. */ }
                }
                if (revision !== discardedRevision) {
                    throw new Error('New edits arrived while discarding; they were retained.');
                }
                pending = null;
                savedRevision = discardedRevision;
                ambiguous = false;
            }

            function getRevision() { return revision; }
            return { enqueue, flush, isDirty, discard, getRevision };
        }

        // One definite voice-save refusal rule for every voice queue and
        // single-voice catch: a documented validation/CAS status
        // (400/409/422) guarantees no commit. Transport failures,
        // timeouts, aborts and 5xx are unknown outcomes, never definite.
        function isDefiniteVoiceSaveRefusal(error) {
            const status = error && typeof error.status === 'number' ? error.status : null;
            return status === 400 || status === 409 || status === 422;
        }

        const taskStartButtons = {
            persona: ['btn-gen-personas'], voices: ['btn-suggest-voices'],
            audacity_export: ['btn-export-audacity'], m4b_export: ['btn-export-m4b'],
            chapter_export: ['chapter-export-btn'],
        };
        const taskStartClaims = new Map();
        const exportStatusGenerations = new Map();
        function claimTaskStart(taskName, initiatingButton = null) {
            if (taskStartClaims.has(taskName)) { return false; }
            if (['audacity_export', 'm4b_export', 'chapter_export'].includes(taskName)) {
                exportStatusGenerations.set(taskName, (exportStatusGenerations.get(taskName) || 0) + 1);
            }
            const ids = Object.hasOwn(taskStartButtons, taskName) ? taskStartButtons[taskName] : [];
            const buttons = ids.map(id => document.getElementById(id)).filter(Boolean);
            if (initiatingButton && !buttons.includes(initiatingButton)) { buttons.push(initiatingButton); }
            taskStartClaims.set(taskName, buttons);
            buttons.forEach(button => { button.disabled = true; });
            return true;
        }
        function releaseTaskStart(taskName) {
            const buttons = taskStartClaims.get(taskName) || [];
            taskStartClaims.delete(taskName);
            buttons.forEach(button => { button.disabled = false; });
        }

        function reportBrowserFailure(stage, error) {
            if (!['save_flush_timer', 'save_pagehide'].includes(stage)) { return; }
            try {
                const names = ['Error', 'TypeError', 'RangeError', 'SyntaxError', 'AbortError',
                    'NetworkError', 'SecurityError', 'QuotaExceededError', 'InvalidStateError', 'UnknownError'];
                const errorName = error && names.includes(error.name) ? error.name : 'UnknownError';
                const now = Date.now();
                let state = reportBrowserFailure.state;
                if (!state || now - state.started >= 60000) {
                    state = {started: now, reported: new Set()};
                    reportBrowserFailure.state = state;
                }
                const key = stage + ':' + errorName;
                if (state.reported.has(key) || state.reported.size >= 5) { return; }
                state.reported.add(key);
                fetch('/api/logs/browser-failure', {
                    method: 'POST', credentials: 'same-origin', redirect: 'error', keepalive: true,
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({stage: stage, error_name: errorName})
                }).catch(() => {});
            } catch (_reportError) {}
        }

        // --- API Helpers ---
        const API = {
            _handleError: async (res) => {
                if (res.ok) { return; }
                let detail = res.statusText || `HTTP ${res.status}`;
                let body = null;
                try {
                    body = await res.json();
                    if (body && body.detail) { detail = body.detail; }
                } catch (e) { /* non-JSON error body; fall back to statusText */ }
                const err = new Error(typeof detail === 'string' ? detail : (detail.message || JSON.stringify(detail)));
                err.status = res.status;
                err.detail = detail; // structured 422 bodies (e.g. gate findings) stay readable
                if (body && typeof body.message_key === 'string') { err.messageKey = body.message_key; }
                if (body && body.message_values && typeof body.message_values === 'object') {
                    err.messageValues = body.message_values;
                }
                if (body && body.data && typeof body.data === 'object') { err.data = body.data; }
                throw err;
            },
            get: async (url, {timeoutMs = null, timeoutMessage = 'The request timed out. Check the selected book and try again.'} = {}) => {
                return API._withDeadline(async signal => {
                    // Untimed GETs keep the original default transport exactly:
                    // fetch(url) with no options argument. Only a timed GET
                    // carries an AbortSignal.
                    const res = signal ? await fetch(url, {signal}) : await fetch(url);
                    await API._handleError(res);
                    return res.json();
                }, timeoutMs, timeoutMessage);
            },
            post: async (url, data, {timeoutMs = null, timeoutMessage = 'The voice save timed out. Your edits are retained; the server save could not be confirmed.'} = {}) => {
                return API._withDeadline(async signal => {
                    const res = await fetch(url, {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify(data),
                        ...(signal ? {signal} : {}),
                    });
                    await API._handleError(res);
                    return await res.json();
                }, timeoutMs, timeoutMessage);
            },
            // One fetch-with-deadline seam shared by GET and POST (CR2039):
            // AbortController aborts fetch and body consumption; timer is
            // always cleared. Placed after post so the
            // _handleError..get extraction boundary stays intact.
            _withDeadline: (requestFactory, timeoutMs, timeoutMessage) => {
                if (timeoutMs !== null && (!Number.isFinite(timeoutMs) || timeoutMs <= 0)) {
                    throw new Error('The request deadline must be a positive finite duration.');
                }
                if (timeoutMs === null) { return requestFactory(null); }
                const controller = new AbortController();
                let timer;
                const deadline = new Promise((resolve, reject) => {
                    timer = setTimeout(() => {
                        reject(new Error(timeoutMessage));
                        try { controller?.abort(); } catch {}
                    }, timeoutMs);
                });
                return Promise.race([requestFactory(controller.signal), deadline])
                    .finally(() => { if (timer !== undefined) { clearTimeout(timer); } });
            },
            del: async (url) => {
                const res = await fetch(url, { method: 'DELETE' });
                await API._handleError(res);
                return res.json();
            },
            upload: async (file, {selectActive = true, includeExtractionReport = false} = {}) => {
                const formData = new FormData();
                formData.append('file', file);
                const reportQuery = includeExtractionReport ? '&include_extraction_report=true' : '';
                const res = await fetch(`/api/upload?select_active=${selectActive}${reportQuery}`, {
                    method: 'POST',
                    body: formData
                });
                await API._handleError(res);
                return res.json();
            }
        };

        function getTaskLogUpdate(previousLogs, previousRunId, logs, runId) {
            const samePrefix = previousLogs !== null && runId === previousRunId
                && logs.length >= previousLogs.length
                && previousLogs.every((line, index) => line === logs[index]);
            const startIndex = samePrefix ? previousLogs.length : 0;
            const changed = !samePrefix || logs.length !== previousLogs.length;
            return {
                reset: !samePrefix, changed, startIndex, runId,
                logs: changed ? logs.slice() : previousLogs,
                text: !changed ? '' : !samePrefix ? logs.map(formatTaskLogLine).join('\n')
                    : (previousLogs.length ? '\n' : '') + logs.slice(startIndex).map(formatTaskLogLine).join('\n'),
            };
        }

        function createTaskLogRenderer(element) {
            let previousLogs = null;
            let previousRunId = null;
            return status => {
                if (!element) { return; }
                const update = getTaskLogUpdate(previousLogs, previousRunId,
                    status.logs || [], status.run_id || status.start_time || null);
                if (!update.changed) { return update; }
                const followTail = previousLogs === null
                    || element.scrollHeight - element.clientHeight - element.scrollTop <= 24;
                const scrollPosition = element.scrollTop;
                element.style.whiteSpace = 'pre-wrap';
                if (update.reset) {
                    element.innerText = update.text;
                } else {
                    element.appendChild(document.createTextNode(update.text));
                }
                previousLogs = update.logs;
                previousRunId = update.runId;
                element.scrollTop = followTail ? element.scrollHeight : scrollPosition;
                return update;
            };
        }

        const SCRIPT_LLM_ERROR_MESSAGES = Object.freeze({
            'error.llm.auth': 'The provider rejected the credentials. Check the API key and permissions.',
            'error.llm.not_found': 'The provider could not find the requested model or resource.',
            'error.llm.unsupported_parameter': 'The provider does not support a request parameter.',
            'error.llm.effort_unsupported': 'The server rejected the reasoning effort. Choose Server default in Setup or check the supported levels.',
            'error.llm.thinking_disabled': 'The server has thinking disabled (enable_thinking=false). Choose Server default in Setup or enable thinking on the server.',
        });
        const SCRIPT_LLM_EFFORT_LEVELS_KEY = 'error.llm.effort_levels';
        const SCRIPT_LLM_EFFORT_LEVELS_ENGLISH = 'The server rejected the reasoning effort. The server supports: {levels}.';
        const SCRIPT_EFFORT_LEVELS = Object.freeze(['none', 'off', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max']);

        function getSafeEffortLevelsValue(values) {
            if (!values || typeof values !== 'object' || typeof values.levels !== 'string') {
                return null;
            }
            const levels = values.levels.split(',').map(part => part.trim());
            if (levels.length > SCRIPT_EFFORT_LEVELS.length
                || levels.some(level => !SCRIPT_EFFORT_LEVELS.includes(level))) {
                return null;
            }
            return {levels: levels.join(', ')};
        }

        function formatScriptLlmError(key, values = null) {
            if (typeof key !== 'string') {
                return null;
            }
            const translate = typeof translateUiMessage === 'function'
                ? translateUiMessage
                : (typeof t === 'function' ? t : null);
            if (key === SCRIPT_LLM_EFFORT_LEVELS_KEY) {
                const safeValues = getSafeEffortLevelsValue(values);
                if (!safeValues) {
                    return null;
                }
                const renderedEnglish = SCRIPT_LLM_EFFORT_LEVELS_ENGLISH.replace('{levels}', safeValues.levels);
                if (typeof formatServerValues === 'function') {
                    // formatServerValues expects an already-rendered English fallback
                    // because English has no runtime catalog entry.
                    return formatServerValues(key, renderedEnglish, safeValues);
                }
                if (translate) {
                    return translate(key, SCRIPT_LLM_EFFORT_LEVELS_ENGLISH, safeValues);
                }
                return renderedEnglish;
            }
            if (!Object.hasOwn(SCRIPT_LLM_ERROR_MESSAGES, key)) {
                return null;
            }
            const english = SCRIPT_LLM_ERROR_MESSAGES[key];
            if (typeof formatServerValues === 'function') {
                return formatServerValues(key, english, {});
            }
            if (translate) {
                return translate(key, english);
            }
            return english;
        }

        const SCRIPT_LLM_ERROR_LINE_RE = /^\s*(?:\[\d+\]\s+)?(?:Error:|\[ERROR\]|[A-Za-z_]\w*Error:|pass \d+ \([^)\r\n]+\) failed on chunk \d+\/\d+:|\(error\.llm\.[a-z_]+\)\s*$)/;

        function formatTaskLogLine(line) {
            if (typeof line !== 'string' || !line.includes('(error.llm.')
                || !SCRIPT_LLM_ERROR_LINE_RE.test(line)) {
                return line;
            }
            return line.replace(/\(error\.llm\.[a-z_]+\)/g, match => {
                const key = match.slice(1, -1);
                // The worker log omits the server's supported level list, so reuse
                // the translated no-placeholder effort refusal instead of a raw key.
                if (key === SCRIPT_LLM_EFFORT_LEVELS_KEY) {
                    const fallback = formatScriptLlmError('error.llm.effort_unsupported');
                    return fallback ? `(${fallback})` : match;
                }
                const message = formatScriptLlmError(key);
                return message ? `(${message})` : match;
            });
        }

        // --- Setup Tab ---

        function toggleTTSMode() {
            window.applyTtsCapabilityGuidance?.();
        }

        function toggleSubBatchFields() {
            const enabled = document.getElementById('sub-batch-enabled').checked;
            ['sub-batch-min-group', 'sub-batch-ratio-group', 'sub-batch-max-items-group'].forEach(id => {
                document.getElementById(id).style.display = enabled ? '' : 'none';
            });
        }

        async function autoConfigureSettings() {
            const btn = document.getElementById('btn-auto-configure');
            // The authored icon and the data-i18n span are never replaced: the
            // span's key switches to the busy label and back, so applyUiCatalog
            // can repaint the button in whatever locale is active afterwards
            // (#2016). Same helper every other keyed node uses (Rule 15).
            const label = btn.querySelector('[data-i18n]');
            const icon = btn.querySelector('i');
            // Capture the authored icon once per button: a request that starts
            // while an older one is still detecting would otherwise record the
            // spinner as the class to restore.
            const iconClass = btn._autoConfigureIconClass ?? (btn._autoConfigureIconClass = icon ? icon.className : '');
            const request = {};
            btn._autoConfigureRequest = request;
            const snapshot = getAutoSettingsSnapshot();
            const isCurrent = () => btn._autoConfigureRequest === request;
            btn.disabled = true;
            if (icon) { icon.className = 'fas fa-spinner fa-spin me-1'; }
            if (label) { setUiMessage(label, 'setup.auto-config.detecting', 'Detecting…'); }

            try {
                const stats = await API.get('/api/system/stats');
                if (!isCurrent()) { return; }
                if (getAutoSettingsSnapshot() !== snapshot) {
                    showToast(t('setup.auto-config.settings-changed', 'The TTS settings changed during detection. Your edits were kept; review them before running Auto-Configure again.'), 'warning');
                    return;
                }
                const { settings, summary } = _computeAutoSettings(stats);
                _applyAutoSettings(settings);

                const banner = document.getElementById('auto-config-banner');
                document.getElementById('auto-config-msg').innerHTML =
                    '<i class="fas fa-check-circle me-1 text-success"></i>' + (settings.ttsMode === 'external'
                        ? uiMessageMarkup('setup.auto-config.suggested-external', 'Suggested settings: {summary}. External TTS selected: start a compatible TTS server and enter its URL below before generating audio. Review the TTS settings below, then click Save to apply.', {summary})
                        : uiMessageMarkup('setup.auto-config.suggested', 'Suggested settings: {summary}. Review the TTS settings below, then click Save to apply.', {summary}));
                banner.style.display = '';
                banner.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
            } catch (e) {
                if (isCurrent()) {
                    showActionError(t('setup.auto-config.failed', 'Hardware detection failed'), e,
                        t('setup.auto-config.failed-recovery', 'Review the hardware details and TTS settings before trying Auto-Configure again.'));
                }
            } finally {
                if (isCurrent()) {
                    btn.disabled = false;
                    if (icon) { icon.className = iconClass; }
                    if (label) { setUiMessage(label, 'setup.header.auto-configure', 'Auto-Configure'); }
                }
            }
        }

        function getAutoSettingsFields() {
            return {
                ttsMode: ['tts-mode', 'value'], parallelWorkers: ['parallel-workers', 'value'],
                compileCodec: ['compile-codec', 'checked'], batchGroupByType: ['batch-group-by-type', 'checked'],
                subBatchEnabled: ['sub-batch-enabled', 'checked'], subBatchMinSize: ['sub-batch-min-size', 'value'],
                subBatchRatio: ['sub-batch-ratio', 'value'], subBatchMaxItems: ['sub-batch-max-items', 'value'],
            };
        }

        function getAutoSettingsSnapshot() {
            return JSON.stringify(Object.entries(getAutoSettingsFields()).map(([key, [id, property]]) =>
                [key, document.getElementById(id)[property]]));
        }

        function _computeAutoSettings(stats) {
            // get_gpu_stats() falls back to rocm-smi for VRAM totals even when torch
            // can't use the GPU (gpu_mismatch), so stats.gpu can be populated with a
            // real, large total_gb in exactly the case where generation will actually
            // run on CPU. Treat that the same as "no usable GPU" here - otherwise this
            // confidently configures high parallelism/local mode for a GPU that's
            // sitting there unused, which is worse than the safe CPU-tier defaults.
            const gpuUsable = !!stats.gpu && !stats.gpu_mismatch;
            const vram = gpuUsable ? stats.gpu.total_gb : 0;
            const gpuName = stats.gpu_name || null;
            const ramGb = stats.ram_gb || null;

            let tier, settings;

            // Tier boundaries and maxItems calibrated from tts_vram_benchmark.py on RX 9070 XT (17.1 GB):
            // Model footprint: 4.18 GB. Peak VRAM per batch: 4-item→7.3 GB, 8-item→9.6 GB, 16-item→11.8 GB.
            // RTF: 4→2.3x, 8→3.5x (sweet spot), 12→2.8x, 16→2.9x, 24→2.7x (length-ratio caps at ~13 anyway).
            if (!gpuUsable || vram < 5) {
                // Model alone needs ~4.2 GB; under 5 GB it may not load reliably.
                // Same safe settings whether there's truly no GPU or one that's
                // physically present but unusable by torch (gpu_mismatch) - only
                // the label differs, so the two cases share one branch instead of
                // two copies of an identical settings object.
                tier = stats.gpu_mismatch
                    ? 'GPU detected but unusable by torch (wrong build) - selecting External TTS'
                    : 'No GPU / insufficient VRAM';
                settings = { ttsMode: 'external', parallelWorkers: 1, compileCodec: false,
                    batchGroupByType: false, subBatchEnabled: true, subBatchMinSize: 4,
                    subBatchRatio: 5, subBatchMaxItems: 4 };
            } else if (vram < 8) {
                // 5–8 GB: model fits (~4.2 GB) but headroom is tight; long chunks peak ~7.3 GB total
                tier = `Low VRAM (${vram.toFixed(1)} GB)`;
                settings = { ttsMode: 'local', parallelWorkers: 1, compileCodec: false,
                    batchGroupByType: true, subBatchEnabled: true, subBatchMinSize: 4,
                    subBatchRatio: 5, subBatchMaxItems: 4 };
            } else if (vram < 12) {
                // 8–12 GB: ~4–8 GB headroom; 6-item batches peak ~8 GB total (safe)
                tier = `Mid VRAM (${vram.toFixed(1)} GB)`;
                settings = { ttsMode: 'local', parallelWorkers: 1, compileCodec: false,
                    batchGroupByType: true, subBatchEnabled: true, subBatchMinSize: 4,
                    subBatchRatio: 5, subBatchMaxItems: 6 };
            } else if (vram < 20) {
                // 12–20 GB: 8-item batches peak ~9.6 GB total — best measured RTF (3.5x)
                // parallelWorkers is the fast-batch size in local mode. On the RX 9070 XT
                // (2026-10-12, #1113) 4 rendered a chapter in 502 s vs ~650 s at 2, peak
                // VRAM 76% vs 44%, same Whisper word recall, and passed a listening check.
                tier = `High VRAM (${vram.toFixed(1)} GB)`;
                settings = { ttsMode: 'local', parallelWorkers: 4, compileCodec: false,
                    batchGroupByType: true, subBatchEnabled: true, subBatchMinSize: 4,
                    subBatchRatio: 5, subBatchMaxItems: 8 };
            } else if (vram < 30) {
                // 20–30 GB: 16-item batches peak ~11.8 GB total — comfortable headroom
                tier = `Large VRAM (${vram.toFixed(1)} GB)`;
                settings = { ttsMode: 'local', parallelWorkers: 2, compileCodec: false,
                    batchGroupByType: true, subBatchEnabled: true, subBatchMinSize: 4,
                    subBatchRatio: 5, subBatchMaxItems: 16 };
            } else {
                // 30+ GB: length-ratio splitter will cap practical batch size anyway
                tier = `Enthusiast VRAM (${vram.toFixed(1)} GB)`;
                settings = { ttsMode: 'local', parallelWorkers: 4, compileCodec: false,
                    batchGroupByType: true, subBatchEnabled: true, subBatchMinSize: 4,
                    subBatchRatio: 5, subBatchMaxItems: 24 };
            }

            const parts = [tier];
            if (gpuName) { parts.push(gpuName); }
            if (ramGb) { parts.push(`${Math.round(ramGb)} GB RAM`); }
            if (stats.cpu_count) { parts.push(`${stats.cpu_count} CPU threads`); }
            const summary = parts.join(' · ');

            return { settings, summary };
        }

        function _applyAutoSettings(s) {
            for (const [key, [id, property]] of Object.entries(getAutoSettingsFields())) {
                document.getElementById(id)[property] = s[key];
            }
            toggleTTSMode();
            toggleSubBatchFields();
        }

        // Local/Remote LLM profile state. Each mode keeps its own base_url/key/model
        // so switching the toggle never clobbers the other location's settings.
        let llmProfiles = { local: {base_url:'', api_key:'local', model_name:''},
                            remote: {base_url:'', api_key:'local', model_name:''} };
        let currentLlmMode = 'local';
        let savedLlmMode = 'local';   // last-saved llm_mode; drives the "Active:" badge
        // Server-computed lmstudio_settings.is_active_llm_remote(config)
        // for the ACTIVE (saved) config - reflects llm_mode/base_url drift
        // that a bare `currentLlmMode === 'remote'` check would miss. Updated
        // from /api/config's response on load and after a successful save.
        let currentIsRemote = false;
        let failoverIsRemote = false;   // server-computed: llm_failover on AND the other profile is remote
        // #2119: the server decides whether a saved No removes the GPU lock.
        // Install the notice with the form, before workbench starts its config GET.
        const llmGpuPlacement = {
            endpoints: {}, edits: {local: 0, remote: 0}, baseline: {},
            applySaved(config, baseline) {
                if (baseline) { this.baseline = baseline; }
                this.endpoints = {};
                // A status-only GET may describe another tab's save. Keep just
                // the destinations for which the server actually issued a notice.
                if (config && config.llm_mode === this.baseline.mode) {
                    for (const mode of ['local', 'remote']) {
                        const profile = config['llm_' + mode];
                        if (config.llm_local_address_marked_off_gpu?.[mode] === true
                                && profile?.on_this_gpu === false && (profile.transport ?? 'http') === 'http'
                                && typeof profile.base_url === 'string') {
                            this.endpoints[mode] = getLlmPlacementEndpoint(profile.base_url);
                        }
                    }
                }
                renderLlmGpuPlacementNotice();
            }
        };
        window.llmGpuPlacement = llmGpuPlacement;

        // Save trims HTTP addresses and supplies /v1. Compare destination
        // identity in that form even when the input keeps its original spelling.
        function getLlmPlacementEndpoint(url) {
            // Match Python str.strip() in _normalize_openai_base_url.
            const whitespace = /[\p{White_Space}\u001c-\u001f]/u;
            let start = 0;
            let end = url.length;
            while (start < end && whitespace.test(url[start])) { start++; }
            while (start < end && whitespace.test(url[end - 1])) { end--; }
            const endpoint = url.slice(start, end).replace(/\/+$/, '');
            return endpoint && !endpoint.endsWith('/v1') ? endpoint + '/v1' : endpoint;
        }

        function renderLlmGpuPlacementNotice() {
            const notice = document.querySelector('#llm-gpu-placement-notice');
            if (!notice) { return; }
            const mode = document.querySelector('#llm-mode').value;
            notice.hidden = !(llmGpuPlacement.edits[mode] === llmGpuPlacement.baseline[mode]
                && document.querySelector('#llm-on-this-gpu').value === 'false'
                && document.querySelector('#llm-transport').value === 'http'
                && llmGpuPlacement.endpoints[mode] === getLlmPlacementEndpoint(document.querySelector('#llm-url').value));
        }

        function onLlmGpuPlacementEdit(event) {
            if (event.target.matches('#llm-url, #llm-on-this-gpu, #llm-transport')) {
                llmGpuPlacement.edits[document.querySelector('#llm-mode').value]++;
            }
            renderLlmGpuPlacementNotice();
        }

        document.querySelector('#config-form').addEventListener('input', onLlmGpuPlacementEdit);
        document.querySelector('#config-form').addEventListener('change', onLlmGpuPlacementEdit);

        let promptPresets = [];
        let activePromptPreset = 'michel2_full';
        let configSavePending = false;
        const passPromptPresets = {pass1: [], pass3: [], cast: [], pass1_compact: [], pass3_gaps: [], pass3_directed: [], review: []};
        const activePassPromptPreset = {pass1: 'default', pass3: 'default', cast: 'default', pass1_compact: 'default', pass3_gaps: 'default', pass3_directed: 'default', review: 'default'};
        const passPromptDefaults = {
            pass1: {system_prompt: '', user_prompt: ''},
            pass3: {system_prompt: '', user_prompt: ''},
            cast: {whole_book_prompt: '', incremental_prompt: ''},
            pass1_compact: {system_prompt: '', user_prompt: ''},
            pass3_gaps: {system_prompt: '', user_prompt: ''},
            pass3_directed: {system_prompt: '', user_prompt: ''},
            review: {system_prompt: '', user_prompt: ''}
        };

        function promptBoxes() {
            return {
                system_prompt: document.getElementById('system-prompt').value,
                user_prompt: document.getElementById('user-prompt').value,
                example: document.getElementById('prompt-example').value,
            };
        }

        function passPromptFields(pass) {
            if (pass === 'cast') { return {system: 'cast-whole-book-prompt', user: 'cast-incremental-prompt'}; }
            return {system: `${pass}-system-prompt`, user: `${pass}-user-prompt`};
        }

        function getPromptEditorBoxes(pass) {
            if (pass === 'attribution') { return promptBoxes(); }
            const fields = passPromptFields(pass);
            if (pass === 'cast') { return {whole_book_prompt: document.getElementById(fields.system).value,
                incremental_prompt: document.getElementById(fields.user).value}; }
            return {system_prompt: document.getElementById(fields.system).value,
                user_prompt: document.getElementById(fields.user).value};
        }

        function setPromptEditorBoxes(pass, boxes) {
            const fields = pass === 'attribution' ? {system: 'system-prompt', user: 'user-prompt'} : passPromptFields(pass);
            document.getElementById(fields.system).value = pass === 'cast' ? boxes.whole_book_prompt : boxes.system_prompt;
            document.getElementById(fields.user).value = pass === 'cast' ? boxes.incremental_prompt : boxes.user_prompt;
            if (pass === 'attribution') { document.getElementById('prompt-example').value = boxes.example; }
        }

        function getPassPromptPresetPayload(pass) {
            const own = passPromptPresets[pass].map(preset => ({...preset}));
            const active = activePassPromptPreset[pass];
            const preset = own.find(item => item.name === active);
            const defaults = passPromptDefaults[pass];
            const boxes = getPromptEditorBoxes(pass);
            if (Object.entries(boxes).every(([key, value]) => value === (preset?.[key] || defaults[key]))) { return {active, own}; }
            const name = preset?.name || 'default (edited)';
            const edited = {...preset, name, ...boxes};
            const index = own.findIndex(item => item.name === name);
            if (index >= 0) { own[index] = edited; } else { own.push(edited); }
            return {active: name, own};
        }

        const pendingPromptPresetSwitches = new Set();

        async function onPromptPresetChange(pass, index) {
            const attribution = pass === 'attribution';
            const presets = attribution ? promptPresets : passPromptPresets[pass];
            const active = attribution ? activePromptPreset : activePassPromptPreset[pass];
            const select = document.getElementById(attribution ? 'prompt-preset-select' : `${pass}-prompt-preset-select`);
            const previousIndex = presets.findIndex(preset => preset.name === active);
            select.value = String(previousIndex);
            if (pendingPromptPresetSwitches.has(pass)) { return; }
            if (configSavePending) {
                showToast(t('setup.prompts.save-pending', 'Wait for the configuration save before switching prompt presets.'), 'warning');
                return;
            }
            const target = presets[index];
            if (attribution && !target) { return; }
            const current = presets[previousIndex];
            const defaults = attribution ? {} : passPromptDefaults[pass];
            const boxes = getPromptEditorBoxes(pass);
            const edited = Object.entries(boxes).some(([key, value]) => value !== (current?.[key] || defaults[key] || ''));
            pendingPromptPresetSwitches.add(pass);
            try {
                if (edited) {
                    const snapshot = getPromptPresetEditorSnapshot(pass);
                    const defaultSnapshot = JSON.stringify(defaults);
                    if (!await showConfirm(`Switch to prompt preset "${target?.name || 'Default'}"? This replaces the current prompt text. Discard your unsaved prompt edits?`, {title: 'Replace edited prompt?', actionLabel: 'Switch preset', danger: true})) { return; }
                    if (snapshot !== getPromptPresetEditorSnapshot(pass)
                        || defaultSnapshot !== JSON.stringify(attribution ? {} : passPromptDefaults[pass])) {
                        showToast(t('setup.prompts.switch-changed', 'The prompt edits or presets changed. Review them before switching.'), 'warning');
                        return;
                    }
                }
                select.value = String(index);
                if (attribution) { applyPromptPreset(index); }
                else { applyPassPromptPreset(pass, index); }
            } catch (error) {
                console.error('Prompt preset switch failed:', error);
                showToast(t('setup.prompts.switch-unconfirmed', 'Could not confirm the preset switch. Your prompt edits were kept; try again.'), 'error');
            } finally {
                pendingPromptPresetSwitches.delete(pass);
            }
        }

        function renderPassPromptPresets(pass, presets, activeName) {
            const own = Array.isArray(presets) ? presets.map(preset => ({...preset})) : [];
            const names = new Set(own.map(preset => preset.name));
            for (const preset of own) {
                if (preset.name !== 'default') { continue; }
                let name = 'default (user)';
                let suffix = 2;
                while (names.has(name)) { name = `default (user ${suffix++})`; }
                names.add(name);
                preset.name = name;
                if (activeName === 'default') { activeName = name; }
                showToast(t('setup.prompts.default-renamed', 'The {pass} user preset "default" is now "{name}" to keep it separate from the checked-in prompt. Save configuration to retain this name.', {pass, name}), 'warning');
            }
            passPromptPresets[pass] = own;
            activePassPromptPreset[pass] = activeName || 'default';
            const select = document.getElementById(`${pass}-prompt-preset-select`);
            if (!select) { return; }
            select.replaceChildren();
            const defaultOption = document.createElement('option');
            defaultOption.value = '-1';
            defaultOption.textContent = t('setup.prompts.default-option', 'Default (checked-in prompt)');
            select.appendChild(defaultOption);
            passPromptPresets[pass].forEach((preset, index) => {
                const option = document.createElement('option');
                option.value = String(index);
                option.textContent = preset.name;
                select.appendChild(option);
            });
            select.onchange = () => onPromptPresetChange(pass, Number(select.value));
            const index = passPromptPresets[pass].findIndex(p => p.name === activePassPromptPreset[pass]);
            select.value = index >= 0 ? String(index) : '-1';
            applyPassPromptPreset(pass, index);
        }

        function applyPassPromptPreset(pass, index) {
            window.invalidateSetupPreview?.();
            const preset = passPromptPresets[pass][index];
            const defaults = passPromptDefaults[pass];
            setPromptEditorBoxes(pass, Object.fromEntries(Object.keys(defaults).map(key => [key, preset?.[key] || defaults[key]])));
            activePassPromptPreset[pass] = preset?.name || 'default';
        }

        function getPassPromptPresetNameError(name) {
            return name.trim() === 'default' ? t('setup.prompts.reserved-name', 'The name "default" is reserved for the checked-in prompt.') : '';
        }

        window.savePassPromptPreset = async (pass) => {
            const snapshot = getPromptPresetEditorSnapshot(pass);
            const values = await showPresetEditor({title: pass === 'cast'
                    ? t('setup.prompts.save-cast-title', 'Save cast prompt preset') : pass === 'pass1'
                    ? t('setup.prompts.save-pass1-title', 'Save Step 1 prompt preset')
                    : pass === 'pass3' ? t('setup.prompts.save-pass3-title', 'Save Step 3 prompt preset')
                    : pass === 'review' ? t('setup.prompts.save-review-title', 'Save review prompt preset')
                    : t('setup.prompts.save-experimental-title', 'Save experimental prompt preset'),
                name: activePassPromptPreset[pass] === 'default' ? '' : activePassPromptPreset[pass],
                validateName: getPassPromptPresetNameError});
            if (!values) { return; }
            if (getPromptPresetEditorSnapshot(pass) !== snapshot) {
                showToast(t('setup.prompts.changed', 'The prompt or preset selection changed. Review it before saving a preset.'), 'warning');
                return;
            }
            const {name, description} = values;
            const nameError = getPassPromptPresetNameError(name);
            if (nameError) { showToast(nameError, 'warning'); return; }
            const preset = {name: name.trim(), description: description.trim(), ...getPromptEditorBoxes(pass)};
            const presets = passPromptPresets[pass].map(item => ({...item}));
            const index = presets.findIndex(p => p.name === preset.name);
            if (index >= 0) { presets[index] = preset; } else { presets.push(preset); }
            const submitted = getPromptEditorBoxes(pass);
            try {
                await persistPromptPresets({prompts: {[`${pass}_preset`]: preset.name, [`${pass}_prompt_presets`]: presets}},
                    () => applyPromptPresetSave(pass, presets, preset.name, submitted));
                showToast(pass === 'cast' ? t('setup.prompts.saved-cast', 'Cast prompt preset saved.') : pass === 'pass1'
                    ? t('setup.prompts.saved-pass1', 'Step 1 prompt preset saved.')
                    : pass === 'pass3' ? t('setup.prompts.saved-pass3', 'Step 3 prompt preset saved.')
                    : pass === 'review' ? t('setup.prompts.saved-review', 'Review prompt preset saved.')
                    : t('setup.prompts.saved-experimental', 'Experimental prompt preset saved.'), 'success');
            } catch (e) { showActionError(t('setup.prompts.save-error', 'Could not save prompt preset'), e, t('setup.prompts.save-error-recovery', 'Review the preset name and saved preset list before trying Save preset again. Your prompt fields remain available.')); }
        };

        const pendingPromptPresetDeletions = new Set();

        function getPromptPresetEditorSnapshot(pass) {
            const attribution = pass === 'attribution';
            return JSON.stringify({
                selected: attribution ? selectedPromptPreset()?.name : activePassPromptPreset[pass],
                presets: attribution ? promptPresets : passPromptPresets[pass],
                editor: getPromptEditorBoxes(pass),
            });
        }

        async function applyConfirmedPromptPresetDeletion(pass, message, remove) {
            if (pendingPromptPresetDeletions.has(pass)) { return; }
            pendingPromptPresetDeletions.add(pass);
            const snapshot = getPromptPresetEditorSnapshot(pass);
            try {
                if (!await showConfirm(message, {title: 'Delete prompt preset?', actionLabel: 'Delete preset and save Setup', danger: true})) { return; }
                if (getPromptPresetEditorSnapshot(pass) !== snapshot) {
                    showToast(t('setup.prompts.delete-changed', 'The preset selection or prompt edits changed. Review them before deleting.'), 'warning');
                    return;
                }
                await remove();
            } finally {
                pendingPromptPresetDeletions.delete(pass);
            }
        }

        window.deletePassPromptPreset = async (pass) => {
            const presets = passPromptPresets[pass].map(item => ({...item}));
            const index = presets.findIndex(p => p.name === activePassPromptPreset[pass]);
            if (index < 0) { showToast(t('setup.prompts.select-first', 'Select a saved preset first.'), 'warning'); return; }
            try {
                await applyConfirmedPromptPresetDeletion(pass,
                    `Delete preset "${presets[index].name}" and switch the active ${pass} prompt to the checked-in default? This also saves your current Setup settings.`, async () => {
                        presets.splice(index, 1);
                        const submitted = getPromptEditorBoxes(pass);
                        await persistPromptPresets({prompts: {[`${pass}_preset`]: 'default', [`${pass}_prompt_presets`]: presets}},
                            () => applyPromptPresetSave(pass, presets, 'default', submitted));
                        showToast(t('setup.prompts.deleted', 'Prompt preset deleted.'), 'success');
                    });
            } catch (e) {
                showActionError(t('setup.prompts.delete-failed', 'Could not delete prompt preset'), e, t('setup.prompts.delete-recovery', 'Review the saved preset list to check whether it was deleted before trying Delete again.'));
            }
        };

        function selectedPromptPreset() {
            const select = document.getElementById('prompt-preset-select');
            return promptPresets[Number(select?.value)] || null;
        }

        // Does the text on screen differ from the selected preset's own text?
        function promptBoxesEdited(preset) {
            if (!preset) { return false; }
            const boxes = promptBoxes();
            return boxes.system_prompt !== (preset.system_prompt || '')
                || boxes.user_prompt !== (preset.user_prompt || '')
                || boxes.example !== (preset.example || '');
        }

        function renderPromptPresets(presets, activeName) {
            promptPresets = Array.isArray(presets) ? presets : [];
            const select = document.getElementById('prompt-preset-select');
            if (!select) { return; }
            select.replaceChildren();
            const builtins = document.createElement('optgroup');
            builtins.label = 'Built-in (measured; names as in RECIPES.md)';
            const mine = document.createElement('optgroup');
            mine.label = 'Your presets';
            promptPresets.forEach((preset, index) => {
                const option = document.createElement('option');
                option.value = String(index);
                option.textContent = preset.builtin
                    ? `${preset.name} - ${preset.description || ''}`
                    : `${preset.name} (${preset.variant || 'default'})`;
                (preset.builtin ? builtins : mine).appendChild(option);
            });
            select.appendChild(builtins);
            if (mine.childElementCount) { select.appendChild(mine); }
            select.onchange = () => onPromptPresetChange('attribution', Number(select.value));
            let index = promptPresets.findIndex(p => p.name === (activeName || activePromptPreset));
            if (index < 0) { index = promptPresets.findIndex(p => p.name === 'michel2_full'); }
            if (index < 0 && promptPresets.length) { index = 0; }
            if (index >= 0) {
                select.value = String(index);
                applyPromptPreset(index);
            }
        }

        function applyPromptPreset(index) {
            window.invalidateSetupPreview?.();
            const preset = promptPresets[index];
            if (!preset) { return; }
            activePromptPreset = preset.name;
            const variant = preset.variant || 'default';
            document.getElementById('system-prompt').value = preset.system_prompt || '';
            document.getElementById('user-prompt').value = preset.user_prompt || '';
            document.getElementById('prompt-example').value = preset.example || '';
            document.getElementById('prompt-example-block').hidden = variant !== 'michel2_shot';
            document.getElementById('prompt-preset-description').textContent = preset.description || '';
            document.getElementById('prompt-preset-variant-badge').textContent = t('setup.prompts.shape', 'shape: {variant}', {variant});
            const hint = document.getElementById('user-prompt-hint');
            if (['default', 'aliases', 'incremental', 'continuity'].includes(variant)) {
                setUiMessage(hint, 'setup.prompts.user-prompt.template-hint', '(a template: the pipeline fills {roster} and {batch})', {roster: '{roster}', batch: '{batch}'});
            } else {
                setUiMessage(hint, 'setup.prompts.user-prompt.passage-hint', '(the pipeline adds the ROSTER line and the marked PASSAGE around it)');
            }
            document.getElementById('prompt-preview-panel').hidden = true;
        }

        // What the save sends: the active preset by name plus the user's own
        // presets. Editing a built-in's text on screen becomes a new preset
        // "<name> (edited)" so the built-in stays what RECIPES measured.
        function promptPresetPayload() {
            const preset = selectedPromptPreset();
            let active = preset ? preset.name : 'default';
            const own = promptPresets.filter(p => !p.builtin).map(p => ({...p}));
            if (preset && promptBoxesEdited(preset)) {
                const boxes = promptBoxes();
                if (preset.builtin) {
                    const edited = {name: `${preset.name} (edited)`, description: `Edited copy of ${preset.name}`,
                        variant: preset.variant || 'default', ...boxes, builtin: false};
                    const at = own.findIndex(p => p.name === edited.name);
                    if (at >= 0) { own[at] = edited; } else { own.push(edited); }
                    active = edited.name;
                } else {
                    const at = own.findIndex(p => p.name === preset.name);
                    if (at >= 0) { own[at] = {...own[at], ...boxes}; }
                }
            }
            return {active, own};
        }

        async function saveConfigPayload(payload, onSaved = null) {
            if (configSavePending) { throw new Error('Wait for the current configuration save to finish.'); }
            window.invalidateSetupPreview?.();
            configSavePending = true;
            const submittedPlacement = {mode: payload.llm_mode, ...window.llmGpuPlacement?.edits};
            const controls = Array.from(document.getElementById('config-form')?.querySelectorAll?.('[data-config-save-action]') || [])
                .map(button => ({button, disabled: button.disabled}));
            controls.forEach(({button}) => { button.disabled = true; });
            const saveButtons = ['config-save-button', 'config-save-button-top']
                .map(id => document.getElementById(id)).filter(Boolean)
                .map(button => ({button, label: button.innerHTML}));
            saveButtons.forEach(({button}) => { button.innerHTML = t('designer.save.saving', 'Saving…'); });
            const status = document.getElementById('config-save-status');
            if (status) { status.textContent = t('setup.config.saving-status', 'Saving configuration…'); }
            try {
                await API.post('/api/config', payload);
                if (payload && payload.tts && typeof payload.tts.mode === 'string') {
                    window.setTtsSavedMode?.(payload.tts.mode);
                }
                if (status) { status.textContent = t('setup.config.saved', 'Configuration saved.'); }
                try {
                    // The mode and edit counts belong to the submitted form.
                    window.llmGpuPlacement?.applySaved(null, submittedPlacement);
                    renderReviewLabelsOnlyPointer();
                    if (onSaved) { await onSaved(); }
                } catch (error) {
                    console.debug('Configuration saved, but saved UI feedback failed', error);
                    if (status) { status.textContent = t('setup.config.saved-status-unavailable', 'Configuration saved, but the saved status could not be displayed completely. Your form fields are kept. Reload to view the saved settings before making further changes.'); }
                }
            } catch (error) {
                if (status) { status.textContent = t('setup.config.save-unconfirmed', 'Save was not confirmed. Your form fields are kept. Review the error and current saved settings before trying again.'); }
                throw error;
            } finally {
                configSavePending = false;
                controls.forEach(({button, disabled}) => { button.disabled = disabled; });
                saveButtons.forEach(({button, label}) => { button.innerHTML = label; });
            }
        }

        function applyPromptPresetSave(pass, presets, active, submitted) {
            const current = getPromptEditorBoxes(pass);
            if (pass === 'attribution') { renderPromptPresets(presets, active); }
            else { renderPassPromptPresets(pass, presets, active); }
            if (JSON.stringify(current) !== JSON.stringify(submitted)) {
                setPromptEditorBoxes(pass, current);
            }
        }

        async function persistPromptPresets(overrides, onSaved) {
            syncCurrentLlmProfile();
            const workers = Math.max(1, parseInt(document.getElementById('parallel-workers').value) || 2);
            const payload = buildConfigPayload(workers);
            payload.prompts = {...payload.prompts, ...overrides.prompts};
            if (overrides.prompt_presets) { payload.prompt_presets = overrides.prompt_presets; }
            await saveConfigPayload(payload, async () => {
                // The preset callback owns the editor. The full Setup payload also
                // saved both LLM profiles, so refresh their server-reported status.
                savedConfigPromptSnapshot = null;
                try { await onSaved(); }
                finally { await refreshSavedConfigFeedback(true); }
            });
        }

        async function reloadPromptPresets(activeName, savedConfig = null, editorSnapshot = getPromptPresetEditorSnapshot('attribution')) {
            const config = savedConfig || await API.get('/api/config');
            if (!Array.isArray(config.prompt_presets)) { throw new Error('Saved prompt preset list is unavailable'); }
            if (editorSnapshot !== getPromptPresetEditorSnapshot('attribution')) { return false; }
            activePromptPreset = activeName || (config.prompts && config.prompts.attribution_preset) || 'default';
            renderPromptPresets(config.prompt_presets, activePromptPreset);
            return true;
        }

        let savedConfigRefreshPending = false;
        let savedConfigRefreshRequest = 0;
        let savedConfigPromptSnapshot = null;
        let maxPauseMs = null;
        async function refreshSavedConfigFeedback(afterSave = false) {
            if (savedConfigRefreshPending && !afterSave) { return; }
            const request = ++savedConfigRefreshRequest;
            const promptSnapshot = savedConfigPromptSnapshot;
            const placementBaseline = window.llmGpuPlacement?.baseline;
            const status = document.getElementById('config-refresh-status');
            const retry = document.getElementById('config-refresh-retry');
            savedConfigRefreshPending = true;
            retry.disabled = true;
            status.textContent = t('setup.config.refreshing', 'Configuration saved. Refreshing saved status…');
            try {
                const config = await API.get('/api/config');
                if (request !== savedConfigRefreshRequest) { return; }
                if (!config || !['local', 'remote'].includes(config.llm_mode)) { throw new Error('Saved profile status is unavailable'); }
                currentIsRemote = !!config.is_remote;
                failoverIsRemote = !!config.failover_is_remote;
                savedLlmMode = config.llm_mode;
                renderActiveLlmModeBadge();
                if (placementBaseline === window.llmGpuPlacement?.baseline) {
                    window.llmGpuPlacement?.applySaved(config);
                }
                renderConfigWarnings(config);
                const refreshed = promptSnapshot === null || await reloadPromptPresets(undefined, config, promptSnapshot);
                if (request !== savedConfigRefreshRequest) { return; }
                status.textContent = refreshed ? ''
                    : t('setup.config.saved-but-edits-kept', 'Configuration saved. Your later prompt edits were kept, so the saved preset list was not reloaded. Review your edits before saving again.');
                retry.hidden = true;
            } catch (error) {
                if (request !== savedConfigRefreshRequest) { return; }
                console.debug('Saved configuration refresh failed', error);
                status.textContent = t('setup.config.refresh-failed', 'Configuration saved, but saved profile or preset status could not be refreshed. Your current fields are kept. Check that Alexandria is running, then retry the status refresh; this does not save again.');
                retry.hidden = false;
            } finally {
                if (request === savedConfigRefreshRequest) {
                    savedConfigRefreshPending = false;
                    retry.disabled = false;
                }
            }
        }

        window.savePromptPreset = async () => {
            const current = selectedPromptPreset();
            const snapshot = getPromptPresetEditorSnapshot('attribution');
            const values = await showPresetEditor({title: t('setup.prompts.save-attribution-title', 'Save attribution prompt preset'),
                name: current && !current.builtin ? current.name : '',
                description: current?.description || '',
                validateName: name => promptPresets.some(p => p.builtin && p.name === name)
                    ? t('setup.prompts.builtin-name-taken', 'That name belongs to a built-in prompt; choose another.') : ''});
            if (!values) { return; }
            if (getPromptPresetEditorSnapshot('attribution') !== snapshot) {
                showToast(t('setup.prompts.changed', 'The prompt or preset selection changed. Review it before saving a preset.'), 'warning');
                return;
            }
            const {name, description} = values;
            const preset = {name: name.trim(), description: description.trim(),
                variant: (current && current.variant) || 'default', ...promptBoxes(), builtin: false};
            const presets = promptPresets.map(item => ({...item}));
            const existing = presets.findIndex(p => !p.builtin && p.name === preset.name);
            if (existing >= 0) { presets[existing] = preset; }
            else { presets.push(preset); }
            const submitted = promptBoxes();
            try {
                await persistPromptPresets({prompts: {attribution_preset: preset.name}, prompt_presets: presets.filter(item => !item.builtin)},
                    () => applyPromptPresetSave('attribution', presets, preset.name, submitted));
                showToast(t('setup.prompts.saved-attribution', 'Prompt preset saved and selected.'), 'success');
            } catch (e) { showActionError(t('setup.prompts.save-error', 'Could not save prompt preset'), e, t('setup.prompts.save-error-recovery', 'Review the preset name and saved preset list before trying Save preset again. Your prompt fields remain available.')); }
        };

        window.deletePromptPreset = async () => {
            const preset = selectedPromptPreset();
            if (!preset || preset.builtin) { showToast(t('setup.prompts.builtin-undeletable', 'Built-in prompts cannot be deleted.'), 'warning'); return; }
            try {
                await applyConfirmedPromptPresetDeletion('attribution',
                    `Delete preset "${preset.name}" and switch the active attribution prompt to "michel2_full"? This also saves your current Setup settings.`, async () => {
                        const presets = promptPresets.filter(p => p !== preset).map(item => ({...item}));
                        const submitted = promptBoxes();
                        const next = presets.find(item => item.name === 'michel2_full');
                        // The box still holds the deleted preset's text; send the text it shows next.
                        await persistPromptPresets({prompts: {attribution_preset: 'michel2_full',
                            ...(next ? {system_prompt: next.system_prompt || '', user_prompt: next.user_prompt || ''} : {})}, prompt_presets: presets.filter(item => !item.builtin)},
                            () => applyPromptPresetSave('attribution', presets, 'michel2_full', submitted));
                        showToast(t('setup.prompts.deleted', 'Prompt preset deleted.'), 'success');
                    });
            }
            catch (e) { showActionError(t('setup.prompts.delete-failed', 'Could not delete prompt preset'), e, t('setup.prompts.delete-recovery', 'Review the saved preset list to check whether it was deleted before trying Delete again.')); }
        };

        window.previewAttributionPrompt = async () => {
            const request = {};
            window._attributionPreviewRequest = request;
            const snapshot = getPromptPresetEditorSnapshot('attribution');
            const contextChars = document.getElementById('tp-attribute-context-chars').value;
            const castAliases = document.getElementById('cast-list-incremental').checked;
            const isCurrent = () => window._attributionPreviewRequest === request
                && getPromptPresetEditorSnapshot('attribution') === snapshot
                && document.getElementById('tp-attribute-context-chars').value === contextChars
                && document.getElementById('cast-list-incremental').checked === castAliases;
            const preset = selectedPromptPreset();
            const body = {variant: (preset && preset.variant) || 'default', ...promptBoxes(),
                context_chars: getNumFieldValue('tp-attribute-context-chars', 0, true),
                cast_aliases: castAliases};
            try {
                const preview = await API.post('/api/prompts/attribution_preview', body);
                if (!isCurrent()) { return; }
                document.getElementById('prompt-preview-note').textContent = preview.note || '';
                document.getElementById('prompt-preview-system').textContent = preview.system_prompt || '';
                document.getElementById('prompt-preview-user').textContent = preview.user_message || '';
                document.getElementById('prompt-preview-panel').hidden = false;
            } catch (e) {
                if (isCurrent()) { showActionError(t('setup.prompts.render-failed', 'Could not render the prompt'), e, t('setup.prompts.render-recovery', 'Check the prompt templates and provider settings, then try What the model will see again.')); }
            }
        };

        function renderConfigWarnings(config) {
            const banner = document.getElementById('config-warning-banner');
            const message = document.getElementById('config-warning-msg');
            document.getElementById('config-load-retry').style.display = 'none';
            const warnings = Array.isArray(config.config_warnings) ? config.config_warnings : [];
            if (!warnings.length) {
                message.textContent = '';
                banner.style.display = 'none';
                return;
            }
            const details = warnings.map((warning) => {
                const field = warning && warning.field && warning.field !== '$'
                    ? warning.field + ': ' : '';
                return field + ((warning && warning.message) || t('setup.config.invalid-setting', 'Invalid saved setting ignored'));
            }).join('; ');
            message.textContent = config.config_needs_backup
                ? t('setup.config.partial-defaults-backup', 'Some saved configuration could not be used; safe defaults are shown. Saving will preserve the damaged file as a backup before replacing it. {details}', {details})
                : t('setup.config.partial-defaults', 'Some saved configuration could not be used; safe defaults are shown. {details}', {details});
            banner.style.display = '';
        }

        function populateLlmInputs(mode) {
            window.invalidateSetupPreview?.();
            const p = llmProfiles[mode] || {};
            document.getElementById('llm-url').value = p.base_url || '';
            document.getElementById('llm-context-length').value = p.context_length ?? '';
            document.getElementById('llm-max-input-tokens').value = p.max_input_tokens ?? '';
            document.getElementById('llm-max-output-tokens').value = p.max_output_tokens ?? '';
            // An explicitly saved blank key is a choice, not a missing value.
            document.getElementById('llm-key').value = p.api_key ?? 'local';
            document.getElementById('llm-model').value = p.model_name || '';
            document.getElementById('llm-request-timeout').value =
                p.request_timeout_seconds ?? '';
            document.getElementById('llm-connect-timeout').value =
                p.connect_timeout_seconds ?? '';
            document.getElementById('llm-request-interval').value =
                p.request_interval_seconds ?? 0;
            document.getElementById('llm-api-retry-limit').value = p.api_retry_limit ?? '';
            document.getElementById('llm-on-api-exhaustion').value = p.on_api_exhaustion || 'fail';
            document.getElementById('llm-retry-initial-delay').value =
                p.retry_initial_delay_seconds ?? 1;
            document.getElementById('llm-retry-multiplier').value = p.retry_multiplier ?? 2;
            document.getElementById('llm-retry-max-delay').value =
                p.retry_max_delay_seconds ?? 30;
            document.getElementById('llm-retry-jitter').value = p.retry_jitter ?? 0.2;
            document.getElementById('llm-provider-headers').value =
                JSON.stringify(p.provider_headers || {}, null, 2);
            // JSON.parse in the browser rounds integers beyond 2^53, so the
            // server sends the exact JSON text alongside the parsed object.
            document.getElementById('llm-provider-extra-body').value =
                p.provider_extra_body_json ?? JSON.stringify(p.provider_extra_body || {}, null, 2);
            document.getElementById('llm-reasoning-effort').value = p.reasoning_effort || '';
            document.getElementById('llm-on-this-gpu').value = (p.on_this_gpu === true || p.on_this_gpu === false) ? String(p.on_this_gpu) : '';
            document.getElementById('llm-transport').value = p.transport || 'http';
        }

        function getOnThisGpuInput() {
            const raw = document.getElementById('llm-on-this-gpu').value;
            return raw === '' ? null : raw === 'true';
        }

        function getJsonObjectInput(id, label) {
            const raw = document.getElementById(id).value.trim();
            if (!raw) { return {}; }
            let parsed;
            try {
                parsed = JSON.parse(raw);
            } catch (e) {
                throw getConfigValidationError(id, label + ' must be valid JSON.');
            }
            if (!parsed || Array.isArray(parsed) || typeof parsed !== 'object') {
                throw getConfigValidationError(id, label + ' must be a JSON object.');
            }
            return parsed;
        }

        function getEditedLlmProfile() {
            const bodyText = document.getElementById('llm-provider-extra-body').value;
            return {
                context_length: getOptionalTokenInput('llm-context-length', 'Total context budget'),
                max_input_tokens: getOptionalTokenInput('llm-max-input-tokens', 'Input ceiling'),
                max_output_tokens: getOptionalTokenInput('llm-max-output-tokens', 'Output ceiling'),
                base_url: document.getElementById('llm-url').value,
                api_key: document.getElementById('llm-key').value,
                model_name: document.getElementById('llm-model').value,
                request_timeout_seconds: getOptionalNumberInput('llm-request-timeout', 'Request timeout'),
                connect_timeout_seconds: getOptionalNumberInput('llm-connect-timeout', 'Connect timeout'),
                request_interval_seconds: getOptionalNumberInput('llm-request-interval', 'Minimum interval') ?? 0,
                api_retry_limit: getOptionalNumberInput('llm-api-retry-limit', 'API retry limit'),
                on_api_exhaustion: document.getElementById('llm-on-api-exhaustion').value || 'fail',
                retry_initial_delay_seconds: getOptionalNumberInput('llm-retry-initial-delay', 'Initial backoff') ?? 1,
                retry_multiplier: getOptionalNumberInput('llm-retry-multiplier', 'Backoff multiplier') ?? 2,
                retry_max_delay_seconds: getOptionalNumberInput('llm-retry-max-delay', 'Maximum backoff') ?? 30,
                retry_jitter: getOptionalNumberInput('llm-retry-jitter', 'Backoff jitter') ?? 0.2,
                provider_headers: getJsonObjectInput('llm-provider-headers', 'Custom headers'),
                provider_extra_body: getJsonObjectInput('llm-provider-extra-body', 'Custom request body'),
                // The editor's text is the authoritative representation: a
                // browser number cannot hold integers beyond 2^53 exactly.
                provider_extra_body_json: bodyText.trim() ? bodyText : '{}',
                provider_extra_body_raw: true,
                reasoning_effort: document.getElementById('llm-reasoning-effort').value || null,
                on_this_gpu: getOnThisGpuInput(),
                transport: document.getElementById('llm-transport').value || 'http'
            };
        }

        function syncCurrentLlmProfile() {
            llmProfiles[currentLlmMode] = getEditedLlmProfile();
        }

        // Reflects the last-SAVED llm_mode, not the dropdown's live selection
        // (currentLlmMode) - the gap between the two is what tells the user
        // their Location change hasn't taken effect yet.
        function renderActiveLlmModeBadge() {
            const badge = document.getElementById('llm-active-mode-badge');
            if (!badge) { return; }
            const values = () => ({
                active: savedLlmMode === 'remote' ? t('setup.llm.active.remote', 'Remote (Thunder / network)') : t('setup.llm.active.local', 'Local'),
                selected: currentLlmMode === 'remote' ? t('setup.llm.active.remote', 'Remote (Thunder / network)') : t('setup.llm.active.local', 'Local')
            });
            if (currentLlmMode !== savedLlmMode) {
                setUiMessage(badge, 'setup.llm.active.pending', 'Active: {active} · Selected: {selected} — Save to apply', values);
            } else {
                setUiMessage(badge, 'setup.llm.active.saved', 'Active: {active}', values);
            }
        }

        function onLlmModeChange(isInit) {
            const newMode = document.getElementById('llm-mode').value;
            if (!isInit && newMode !== currentLlmMode) {
                try {
                    syncCurrentLlmProfile();       // stash the mode we're leaving
                } catch (e) {
                    document.getElementById('llm-mode').value = currentLlmMode;
                    showConfigValidationError(e);
                    return;
                }
                currentLlmMode = newMode;
                populateLlmInputs(currentLlmMode); // show the mode we're entering
            }
            document.getElementById('llm-ssh-group').style.display =
                (newMode === 'remote') ? '' : 'none';
            document.getElementById('llm-test-result').innerHTML = '';
            renderActiveLlmModeBadge();
        }

        async function testLlmConnection() {
            const btn = document.getElementById('llm-test-btn');
            const out = document.getElementById('llm-test-result');
            const baseUrl = document.getElementById('llm-url').value.trim();
            try {
                const url = new URL(baseUrl);
                if (!['http:', 'https:'].includes(url.protocol) || !url.hostname || url.username || url.password) { throw new Error(); }
            } catch (_) {
                setFieldFeedback('llm-url', createUiMessageNode('span', 'setup.llm.url-invalid', 'Enter an HTTP or HTTPS URL with a host and no embedded credentials.'));
                return;
            }
            setFieldFeedback('llm-url');
            const request = {};
            testLlmConnection.request = request;
            const mode = currentLlmMode;
            let profile;
            const isCurrent = () => {
                if (testLlmConnection.request !== request || currentLlmMode !== mode) { return false; }
                try { return !profile || JSON.stringify(getEditedLlmProfile()) === JSON.stringify(profile); }
                catch (_) { return false; }
            };
            // Parse before reporting "Testing…": a profile that cannot be read
            // fails validation, not the request, and nothing is sent. Reporting
            // it as a request failure would describe work that never happened.
            try {
                profile = getEditedLlmProfile();
            } catch (e) {
                out.className = 'ms-2 small text-danger';
                out.textContent = (e && e.message) || t('setup.llm.test.no-detail', 'The server did not say why.');
                // Only the call that owns the button may re-enable it.
                if (testLlmConnection.request === request) { btn.disabled = false; }
                return;
            }
            btn.disabled = true;
            btn.setAttribute?.('aria-busy', 'true');
            const startedAt = Date.now();
            out.className = 'ms-2 small text-muted';
            out.innerHTML = `<span class="spinner-border spinner-border-sm me-1" aria-hidden="true"></span>${escapeHtml(t('setup.llm.test.testing', 'Testing…'))}`;
            try {
                const res = await API.post('/api/llm/test', profile);
                if (!isCurrent()) {
                    if (testLlmConnection.request === request && currentLlmMode === mode) { out.textContent = t('setup.llm.test.changed', 'Settings changed; test the edited endpoint again.'); }
                    return;
                }
                if (res.ok) {
                    // Three separate facts stay readable as pills: whether the
                    // server answered, whether the configured model is actually
                    // served, and what came back. The sentence form buried the
                    // model warning in the middle of a line.
                    out.className = 'ms-2 small d-inline-flex flex-wrap align-items-center gap-2';
                    const modelPresent = res.model_present !== false;
                    out.innerHTML = [
                        `<span class="llm-test-pill is-ok"><i class="fas fa-circle-check me-1"></i>${escapeHtml(t('setup.llm.test.pill-connected', 'Connected · {mode}', {mode: res.is_remote ? t('setup.llm.test.mode-remote', 'Remote') : t('setup.llm.test.mode-local', 'Local')}))}</span>`,
                        `<span class="llm-test-pill ${modelPresent ? 'is-ok' : 'is-warn'}"><i class="fas fa-microchip me-1"></i>${escapeHtml(modelPresent ? t('setup.llm.test.pill-model-present', 'Model "{model}" present', {model: res.model || ''}) : t('setup.llm.test.pill-model-missing', 'Model "{model}" not in the server list', {model: res.model || ''}))}</span>`,
                        `<span class="llm-test-pill"><i class="fas fa-comment-dots me-1"></i>${escapeHtml(t('setup.llm.test.pill-reply', 'Reply: "{reply}"', {reply: res.reply || ''}))}</span>`,
                    ].join('');

                    const modeLabel = res.is_remote ? t('setup.llm.test.mode-remote', 'Remote') : t('setup.llm.test.mode-local', 'Local');
                    const banner = document.getElementById('auto-config-banner');
                    document.getElementById('auto-config-msg').innerHTML =
                        `<i class="fas fa-check-circle me-1 text-success"></i><strong>${escapeHtml(t('setup.llm.test.connection-check', 'Connection check:'))}</strong> ` +
                        escapeHtml(t('setup.llm.test.connected', '{mode} LLM connected ({url}, model "{model}"). This check does not save or apply settings. Click Save Configuration to apply edits.', {mode: modeLabel, url: res.base_url, model: res.model || ''}));
                    banner.style.display = '';
                    banner.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
                } else {
                    out.className = 'ms-2 small d-inline-flex flex-wrap align-items-center gap-2';
                    const detail = res.message_key
                        ? formatServerValues(res.message_key, res.error, res.message_values || {})
                        : res.error;
                    out.innerHTML = [
                        `<span class="llm-test-pill is-bad"><i class="fas fa-circle-xmark me-1"></i>${escapeHtml(t('setup.llm.test.pill-failed', 'Failed at {step}', {step: res.step || ''}))}</span>`,
                        `<span class="llm-test-pill is-bad">${escapeHtml(detail || t('setup.llm.test.no-detail', 'The server did not say why.'))}</span>`,
                        res.log_file ? `<span class="llm-test-pill">${escapeHtml(t('setup.llm.test.pill-log', 'Log: {log}', {log: res.log_file}))}</span>` : '',
                        `<button type="button" class="btn btn-sm btn-outline-secondary" onclick="troubleshootLlmConnection()">${escapeHtml(t('setup.llm.test.troubleshoot', 'Troubleshoot'))}</button>`,
                    ].join('');
                }
            } catch (e) {
                const detail = (e && e.message) || t('setup.llm.test.no-detail', 'The server did not say why.');
                // Do not attach a failure to a different edited endpoint.
                if (!isCurrent()) {
                    if (testLlmConnection.request === request && currentLlmMode === mode) { out.textContent = t('setup.llm.test.changed', 'Settings changed; test the edited endpoint again.'); }
                    return;
                }
                out.className = 'ms-2 small d-inline-flex flex-wrap align-items-center gap-2';
                out.innerHTML = `<span class="llm-test-pill is-bad"><i class="fas fa-circle-xmark me-1"></i>${escapeHtml(t('setup.llm.test.pill-request-failed', 'Test request failed: {detail}', {detail}))}</span> <button type="button" class="btn btn-sm btn-outline-secondary" onclick="troubleshootLlmConnection()">${escapeHtml(t('setup.llm.test.troubleshoot', 'Troubleshoot'))}</button>`;
            } finally {
                if (testLlmConnection.request === request) {
                    btn.disabled = false;
                    btn.removeAttribute?.('aria-busy');
                    if (isCurrent()) {
                        out.innerHTML += ` <span class="llm-test-pill">${escapeHtml(t('setup.llm.test.latency', '{milliseconds} ms round trip', {milliseconds: Date.now() - startedAt}))}</span>`;
                    }
                }
            }
        }

        // Save this selection with the book, independently of the global config.
        async function loadBracketRoles() {
            const group = document.getElementById('tp-bracket-roles');
            const fields = document.getElementById('tp-bracket-fields');
            const modelSystem = document.getElementById('tp-bracket-model-system');
            if (modelSystem) { modelSystem.checked = false; }
            const request = {};
            loadBracketRoles.request = request;
            group.disabled = true;
            fields.replaceChildren();
            group.onchange = null;
            const url = '/api/generate_script/bracket_roles';
            try {
                let view = await API.get(url);
                if (loadBracketRoles.request !== request) { return; }
                const labels = {
                    square: uiMessage('setup.strategy.tp-bracket-role-square.label', 'Square brackets [ ]'),
                    angle: uiMessage('setup.strategy.tp-bracket-role-angle.label', 'Angle brackets < >'),
                    double_angle: uiMessage('setup.strategy.tp-bracket-role-double-angle.label', 'Double angle brackets 《 》'),
                    lenticular: uiMessage('setup.strategy.tp-bracket-role-lenticular.label', 'Lenticular brackets 【 】'),
                };
                const roles = getBracketRoleLabels();
                const controls = new Map();
                for (const shape of view.shapes) {
                    const label = document.createElement('label');
                    const select = document.createElement('select');
                    const id = 'tp-bracket-role-' + shape.replaceAll('_', '-');
                    label.setAttribute('for', id);
                    label.className = 'form-label small mb-1 mt-1';
                    renderUiMessage(label, Object.hasOwn(labels, shape) ? labels[shape] : shape);
                    select.setAttribute('id', id);
                    select.setAttribute('aria-describedby', 'tp-bracket-help');
                    select.className = 'form-select form-select-sm';
                    for (const role of view.roles) {
                        const option = document.createElement('option');
                        option.value = role;
                        renderUiMessage(option, roles[role]);
                        select.appendChild(option);
                    }
                    select.value = view.bracket_roles[shape];
                    controls.set(shape, select);
                    fields.append(label, select);
                }
                if (modelSystem) { modelSystem.checked = view.model_system === true; }
                group.disabled = !currentBookFilename;
                group.onchange = async () => {
                    if (group.disabled || loadBracketRoles.request !== request) { return; }
                    group.disabled = true;
                    const choices = Object.fromEntries(Array.from(controls, ([shape, select]) => [shape, select.value]));
                    try {
                        const body = {bracket_roles: choices, expected_book_token: view.book_token};
                        if (modelSystem && (modelSystem.checked || view.model_system)) {
                            body.model_system = modelSystem.checked;
                        }
                        const saved = await API.post(url, body);
                        if (loadBracketRoles.request !== request) { return; }
                        view = saved;
                        if (modelSystem) { modelSystem.checked = view.model_system === true; }
                        for (const [shape, select] of controls) {
                            select.value = view.bracket_roles[shape];
                        }
                        group.disabled = false;
                    } catch (error) {
                        if (loadBracketRoles.request !== request) { return; }
                        showToast(describeApiError(error), 'warning');
                        // A changed book (409) needs a new token. Never replay a write.
                        await loadBracketRoles();
                    }
                };
            } catch (error) {
                if (loadBracketRoles.request !== request) { return; }
                fields.textContent = describeApiError(error);
            }
        }

        const generationControlFields = {
            'max-tokens': 'max_tokens', 'temperature': 'temperature', 'top-p': 'top_p',
            'top-k': 'top_k', 'min-p': 'min_p', 'presence-penalty': 'presence_penalty',
            'tp-chunk-size': 'three_pass_chunk_size', 'tp-attribute-batch-size': 'three_pass_attribute_batch_size',
            'tp-attribute-context-chars': 'three_pass_attribute_context_chars',
            'cast-list-source-chars': 'cast_list_source_chars',
            'cast-list-max-tokens': 'cast_list_max_tokens',
            'tp-attribute-target-chars': 'three_pass_attribute_target_chars',
            'review-target-chars': 'review_target_chars',
            'tp-instruct-target-chars': 'three_pass_instruct_target_chars',
            'tp-instruct-context-chars': 'three_pass_instruct_context_chars',
            'tp-segment-output-ratio': 'three_pass_segment_output_ratio',
            'tp-segment-temperature': 'three_pass_segment_temperature',
            'tp-attribute-temperature': 'three_pass_attribute_temperature',
            'tp-instruct-temperature': 'three_pass_instruct_temperature',
            'tp-segmentation': 'three_pass_segmentation', 'context-rescue-retries': 'context_rescue_retries',
            'tp-pass1-format': 'three_pass_pass1_format',
            'tp-delivery-direction': 'three_pass_delivery_direction',
        };
        function applyGenerationSettings(g) {
            window.invalidateSetupPreview?.();
            document.getElementById('max-input-tokens').value = g.max_input_tokens ?? '';
            document.getElementById('tp-instruct-context-chars').value = g.three_pass_instruct_context_chars ?? 0;
            if (g.chunk_size != null) { legacyChunkSize = g.chunk_size; }
            for (const [id, key] of Object.entries(generationControlFields)) {
                if (g[key] != null) { document.getElementById(id).value = g[key]; }
            }
            if (Array.isArray(g.banned_tokens)) { document.getElementById('banned-tokens').value = g.banned_tokens.join(', '); }
            if (Array.isArray(g.context_rescue_windows)) { document.getElementById('context-rescue-windows').value = g.context_rescue_windows.join(', '); }
            document.getElementById('merge-narrators').checked = !!g.merge_narrators;
            document.getElementById('tp-quoted-must-be-spoken').checked = g.three_pass_quoted_must_be_spoken !== false;
            document.getElementById('tp-unquoted-must-be-narrator').checked = g.three_pass_unquoted_must_be_narrator !== false;
            document.getElementById('tp-keep-whole-batch').checked = g.three_pass_keep_whole_batch === true;
            document.getElementById('tp-group-rule').checked = g.three_pass_group_rule === true;
            document.getElementById('cast-list-incremental').checked = g.cast_list_incremental === true;
            document.getElementById('tp-speaker-traits').checked = g.three_pass_speaker_traits === true;
        }

        let currentBookFilename = '';
        window._bookSelectionEpoch = 0;
        function applyCurrentBookFilename(filename) {
            window.resetDocxPreview?.();
            window.renderEpubExtractionReport?.(null);
            window.retirePlaybackSequence?.();
            window._selectedUploadIdentity = null;
            currentBookFilename = typeof filename === 'string' ? filename : '';
            window._scriptRecoveryBookEpoch = (window._scriptRecoveryBookEpoch || 0) + 1;
            window._scriptRecoveryGeneration = (window._scriptRecoveryGeneration || 0) + 1;
            window._scriptRecoveryPending = false;
            window._scriptRecoveryConfirmed = null;
            window._scriptRetryAction = null;
            window._scriptRecoveryDetail = null;
            const recoveryRetryBtn = document.getElementById('btn-retry-script');
            if (recoveryRetryBtn) { recoveryRetryBtn.style.display = 'none'; }
            const recoveryPanel = document.getElementById('script-recovery-panel');
            if (recoveryPanel) { recoveryPanel.style.display = 'none'; recoveryPanel.innerHTML = ''; }
            window.refreshScriptRetryToolbar?.();
            const acceptedEpoch = window._bookSelectionEpoch;
            Promise.resolve().then(() => {
                if (window._bookSelectionEpoch === acceptedEpoch && !window._scriptRecoveryRunActive) {
                    window.refreshScriptRecovery?.();
                }
            });
            window.resetScriptIngestFacts?.();
            window.renderPendingCount?.(null);
            window.invalidateEditorIntegrity?.();
            window.resetEditorReview?.();
            window.resetPronunciationBook?.();
            window.loadBracketRoles?.();
            // A reloaded script can change even when its filename stays the same.
            window.resetSpeakerLabelReview?.();
            window.clearCharacterAliases?.();
            window.resetCharacterRosterBook?.();
            window.resetExportMasteringView?.(); window.resetExportQualityView?.(); window.resetAbsPreview?.();
            window.resetEditorRepairPreview?.();
            window.resetCalibreSourceView?.();
            window.resetReadalongViews?.();
            window.invalidateBookWorkspace?.();
            window.resetSourceScopeBook?.();
            window.resetM4bPublicationBook?.();
            window.resetSingleVoiceBook?.();
            window.resetTranslatedEditionBook?.();
            window.refreshReviewRestart?.();
        }
        function enqueueBookSelection(request, action) {
            const previous = window._existingUploadSelectionPending || Promise.resolve();
            const pending = (async () => {
                await previous.catch(() => {});
                if (window._existingUploadSelectionRequest !== request) { return; }
                return action();
            })();
            window._existingUploadSelectionPending = pending;
            const clearPending = () => {
                if (window._existingUploadSelectionPending === pending) { window._existingUploadSelectionPending = null; }
            };
            pending.then(clearPending, clearPending);
            return pending;
        }
        function getCurrentBookName(fallback = 'book') {
            return currentBookFilename.trim().replace(/\.[^.]+$/, '') || fallback;
        }

        let promptDefaultsLoadPending = false;
        async function loadMissingPromptDefaults() {
            if (promptDefaultsLoadPending) { return; }
            const status = document.getElementById('prompt-defaults-status');
            const retry = document.getElementById('prompt-defaults-retry');
            const fields = {
                'review-system-prompt': 'review_system_prompt',
                'review-user-prompt': 'review_user_prompt',
                'persona-system-prompt': 'persona_system_prompt',
                'persona-user-prompt': 'persona_user_prompt',
                'persona-advanced-prompt': 'persona_advanced_prompt',
                'pass1-system-prompt': 'pass1_system_prompt',
                'pass1-user-prompt': 'pass1_user_prompt',
                'pass3-system-prompt': 'pass3_system_prompt',
                'pass3-user-prompt': 'pass3_user_prompt',
                'cast-whole-book-prompt': 'cast_whole_book_prompt',
                'cast-incremental-prompt': 'cast_incremental_prompt'
            };
            for (const pass of Object.keys(passPromptDefaults).filter(pass => pass !== 'cast')) {
                fields[`${pass}-system-prompt`] = `${pass}_system_prompt`;
                fields[`${pass}-user-prompt`] = `${pass}_user_prompt`;
            }
            const before = Object.fromEntries(Object.keys(fields).map(id => [id, document.getElementById(id).value]));
            const selected = {...activePassPromptPreset};
            promptDefaultsLoadPending = true;
            retry.disabled = true;
            status.textContent = t('setup.prompts.defaults-loading', 'Loading default prompts… Your current edits will be kept.');
            try {
                const defaults = await API.get('/api/default_prompts');
                window.invalidateSetupPreview?.();
                const required = Object.entries(fields).filter(([id]) => id !== 'persona-advanced-prompt' && (!before[id] || id.startsWith('pass') || id.startsWith('cast-')));
                if (!defaults || required.some(([, key]) => typeof defaults[key] !== 'string' || !defaults[key].trim())) {
                    throw new Error('Default prompt response is incomplete');
                }
                for (const pass of Object.keys(passPromptDefaults).filter(pass => pass !== 'cast')) {
                    passPromptDefaults[pass] = {system_prompt: defaults[`${pass}_system_prompt`], user_prompt: defaults[`${pass}_user_prompt`]};
                }
                passPromptDefaults.cast = {whole_book_prompt: defaults.cast_whole_book_prompt, incremental_prompt: defaults.cast_incremental_prompt};
                for (const [id, key] of Object.entries(fields)) {
                    const field = document.getElementById(id);
                    const pass = Object.keys(passPromptDefaults).find(pass => id.startsWith(`${pass}-`));
                    if (!before[id] && field.value === before[id] && typeof defaults[key] === 'string'
                        && (!pass || (selected[pass] === 'default' && activePassPromptPreset[pass] === selected[pass]))) {
                        field.value = defaults[key];
                    }
                }
                status.textContent = t('setup.prompts.defaults-loaded', 'Default prompts loaded. Existing edits and preset choices were kept.');
                retry.hidden = true;
            } catch (error) {
                console.warn('Could not fetch default prompts', error);
                status.textContent = t('setup.prompts.defaults-failed', 'Could not load default prompts. Your current fields are unchanged. Check that Alexandria is running, then retry loading prompts; review the prompts before saving or starting a task.');
                retry.hidden = false;
            } finally {
                promptDefaultsLoadPending = false;
                retry.disabled = false;
            }
        }

        async function loadConfig() {
            const request = {};
            loadConfig.request = request;
            const placementBaseline = window.llmGpuPlacement?.baseline;
            const isCurrent = () => loadConfig.request === request;
            const getDraftSnapshot = () => JSON.stringify(Array.from(document.getElementById('config-form').elements || [])
                .filter(field => !['button', 'submit', 'reset'].includes(field.type)
                    && !field.id?.startsWith('tp-bracket-'))
                .map(field => [field.id, field.value, field.checked]));
            const snapshot = getDraftSnapshot();
            const showKeptDraft = () => {
                document.getElementById('config-warning-msg').textContent = t('setup.config.edits-kept', 'Your settings changed while configuration was loading. Your edits were kept. Retry loading to review replacing them with saved settings.');
                document.getElementById('config-warning-banner').style.display = '';
                document.getElementById('config-load-retry').style.display = '';
            };
            try {
                if (loadConfig.draftSnapshot !== undefined && snapshot !== loadConfig.draftSnapshot) {
                    if (!await showConfirm('Reload saved configuration? This replaces the edits currently shown in Setup. Discard these unsaved settings?', {title: 'Replace edited settings?', actionLabel: 'Reload settings', danger: true})) { return; }
                    if (!isCurrent()) { return; }
                    if (snapshot !== getDraftSnapshot()) { showKeptDraft(); return; }
                }
                const config = await API.get('/api/config');
                if (!isCurrent()) { return; }
                // A full load replaces the form. Keep a submitted draft while the
                // write is pending, or if a newer save already acknowledged it.
                if (placementBaseline && (configSavePending || placementBaseline !== window.llmGpuPlacement.baseline)) { return; }
                if (snapshot !== getDraftSnapshot()) { showKeptDraft(); return; }
                legacyChunkSize = 3000;
                document.getElementById('max-tokens').value = 4096;
                renderConfigWarnings(config);
                applyPauseSupport(config.capabilities);
                window.setTtsCapabilityModes?.(config.capabilities?.tts_modes);
                window.setSynthesisWindowControls?.(config.tts?.synthesis_windows, config.capabilities?.tts_modes);
                window.setSynthesisRecoveryControls?.(config.tts?.synthesis_recovery);
                window.setSpeechVerificationControls?.(config.tts?.speech_verification, config.tts?.speech_retry);
                // Local/Remote LLM profiles: keep both in memory, show the active one.
                llmProfiles.local = config.llm_local || config.llm || {base_url:'', api_key:'local', model_name:''};
                llmProfiles.remote = config.llm_remote || {base_url:'', api_key:'local', model_name:''};
                currentLlmMode = config.llm_mode || 'local';
                savedLlmMode = currentLlmMode;
                currentIsRemote = !!config.is_remote;
                failoverIsRemote = !!config.failover_is_remote;
                document.getElementById('llm-failover').checked = !!config.llm_failover;
                renderActiveLlmModeBadge();
                document.getElementById('llm-mode').value = currentLlmMode;
                document.getElementById('llm-ssh').value = config.llm_remote_ssh || '';
                populateLlmInputs(currentLlmMode);
                onLlmModeChange(true);
                window.llmGpuPlacement?.applySaved(config, {mode: currentLlmMode, ...window.llmGpuPlacement.edits});
                document.getElementById('tts-mode').value = config.tts.mode || 'local';
                document.getElementById('tts-url').value = config.tts.url || 'http://127.0.0.1:7860';
                document.getElementById('tts-external-urls').value = (config.tts.external_urls || []).join('\n');
                if (config.tts.external_timeout_seconds != null) { document.getElementById('tts-external-timeout').value = config.tts.external_timeout_seconds; }
                document.getElementById('tts-device').value = config.tts.device || 'auto';
                document.getElementById('tts-language').value = config.tts.language || 'English';
                document.getElementById('parallel-workers').value = config.tts.parallel_workers || 2;
                if (config.tts.batch_seed != null) {
                    document.getElementById('batch-seed').value = config.tts.batch_seed;
                }
                document.getElementById('compile-codec').checked = !!config.tts.compile_codec;
                if (config.tts.max_new_tokens != null) {
                    document.getElementById('tts-max-new-tokens').value = config.tts.max_new_tokens;
                }
                document.getElementById('batch-group-by-type').checked = !!config.tts.batch_group_by_type;
                document.getElementById('sub-batch-enabled').checked = config.tts.sub_batch_enabled !== false;
                document.getElementById('reproducible-takes').checked = config.tts.reproducible_takes === true;
                toggleSubBatchFields();
                if (config.tts.sub_batch_min_size != null) {
                    document.getElementById('sub-batch-min-size').value = config.tts.sub_batch_min_size;
                }
                if (config.tts.sub_batch_ratio != null) {
                    document.getElementById('sub-batch-ratio').value = config.tts.sub_batch_ratio;
                }
                if (config.tts.sub_batch_max_items != null) {
                    document.getElementById('sub-batch-max-items').value = config.tts.sub_batch_max_items;
                }
                if (config.tts.pause_between_speakers_ms != null) {
                    document.getElementById('pause-between-speakers').value = config.tts.pause_between_speakers_ms;
                }
                if (config.tts.pause_same_speaker_ms != null) {
                    document.getElementById('pause-same-speaker').value = config.tts.pause_same_speaker_ms;
                }
                if (Number.isFinite(config.max_pause_ms)) {
                    maxPauseMs = config.max_pause_ms;
                    for (const id of ['pause-between-speakers', 'pause-same-speaker']) {
                        document.getElementById(id).max = maxPauseMs;
                    }
                }
                if (config.tts.design_text_min_chars != null) {
                    document.getElementById('design-text-min-chars').value = config.tts.design_text_min_chars;
                }
                if (config.tts.design_text_max_chars != null) {
                    document.getElementById('design-text-max-chars').value = config.tts.design_text_max_chars;
                }
                window.setTtsSavedMode?.(config.tts.mode || 'local');
                toggleTTSMode();

                // Load custom prompts if they exist and are non-empty
                if (config.prompts) {
                    if (config.prompts.system_prompt) {
                        document.getElementById('system-prompt').value = config.prompts.system_prompt;
                    }
                    if (config.prompts.user_prompt) {
                        document.getElementById('user-prompt').value = config.prompts.user_prompt;
                    }
                    if (config.prompts.review_system_prompt) {
                        document.getElementById('review-system-prompt').value = config.prompts.review_system_prompt;
                    }
                    if (config.prompts.review_user_prompt) {
                        document.getElementById('review-user-prompt').value = config.prompts.review_user_prompt;
                    }
                    document.getElementById('review-labels-only').checked = config.prompts.review_labels_only === true;
                    renderReviewLabelsOnlyPointer();
                    if (config.prompts.persona_system_prompt) {
                        document.getElementById('persona-system-prompt').value = config.prompts.persona_system_prompt;
                    }
                    if (config.prompts.persona_user_prompt) {
                        document.getElementById('persona-user-prompt').value = config.prompts.persona_user_prompt;
                    }
                    document.getElementById('persona-reference-chars').value = config.prompts.persona_reference_chars ?? 12000;
                    document.getElementById('persona-unknown-network-context').checked = config.prompts.persona_allow_unknown_network_context ?? false;
                    if (config.prompts.persona_advanced_prompt) {
                        document.getElementById('persona-advanced-prompt').value = config.prompts.persona_advanced_prompt;
                    }
                }
                activePromptPreset = (config.prompts && config.prompts.attribution_preset) || 'michel2_full';
                renderPromptPresets(config.prompt_presets || [], activePromptPreset);
                // Review text is persisted in prompts.review_* (unlike the numbered
                // passes, which store it only in presets). Applying the Default
                // review preset on load would replace a saved custom text with the
                // default, so keep the saved text and restore it after rendering.
                // passPromptDefaults.review is deliberately left alone: Default must
                // always restore the checked-in prompt, whether or not the defaults
                // have been fetched yet (e.g. a later Setup load or after Retry).
                const savedReviewText = {
                    system_prompt: document.getElementById('review-system-prompt').value,
                    user_prompt: document.getElementById('review-user-prompt').value
                };
                const reviewDefaultActive = (config.prompts?.review_preset || 'default') === 'default';
                for (const pass of Object.keys(passPromptDefaults)) {
                    renderPassPromptPresets(pass, config.prompts?.[`${pass}_prompt_presets`] || [], config.prompts?.[`${pass}_preset`] || 'default');
                }
                if (reviewDefaultActive) {
                    document.getElementById('review-system-prompt').value = savedReviewText.system_prompt;
                    document.getElementById('review-user-prompt').value = savedReviewText.user_prompt;
                }

                // Apply saved generation values before yielding to the defaults request.
                if (config.generation) { applyGenerationSettings(config.generation); }

                // If review/persona/pass prompts are still empty, fetch defaults.
                if (!document.getElementById('review-system-prompt').value || !document.getElementById('review-user-prompt').value
                    || !document.getElementById('persona-system-prompt').value || !document.getElementById('persona-user-prompt').value
                    || Object.values(passPromptDefaults).some(defaults => Object.values(defaults).some(value => !value))) {
                    await loadMissingPromptDefaults();
                }

                if (!isCurrent()) { return; }

                applyCurrentBookFilename(config.current_file);
                window.loadCharacterAliases?.(false);
                // Show previously loaded file
                if (config.current_file) {
                    document.getElementById('upload-status').innerHTML =
                        `<span class="text-success"><i class="fas fa-check me-1"></i>${escapeHtml(t('setup.config.loaded', 'Loaded: {file}', {file: config.current_file}))}</span>`;
                }
                loadConfig.draftSnapshot = getDraftSnapshot();
            } catch (e) {
                if (!isCurrent()) { return; }
                if (loadConfig.draftSnapshot === undefined) { loadConfig.draftSnapshot = snapshot; }
                console.error("Failed to load config", e);
                document.getElementById('config-warning-msg').textContent =
                    t('setup.config.load-failed', 'Could not load configuration: {error}. Retry before saving settings.', {error: e.message || String(e)});
                document.getElementById('config-warning-banner').style.display = '';
                document.getElementById('config-load-retry').style.display = '';
            }
        }

        // Reset prompts and generation settings to factory defaults
        window.resetPrompts = async () => {
            try {
                const defaults = await API.get('/api/default_prompts');
                const g = defaults.generation;
                if (!g || Object.values(generationControlFields).some(key => g[key] == null)
                    || g.chunk_size == null || !Array.isArray(g.banned_tokens) || !Array.isArray(g.context_rescue_windows)
                    || ['merge_narrators', 'three_pass_quoted_must_be_spoken', 'three_pass_unquoted_must_be_narrator', 'three_pass_keep_whole_batch', 'three_pass_group_rule', 'three_pass_speaker_traits', 'cast_list_incremental'].some(key => typeof g[key] !== 'boolean')) {
                    throw new Error('Generation defaults are unavailable');
                }

                if (typeof defaults.cast_whole_book_prompt !== 'string' || !defaults.cast_whole_book_prompt.trim()
                    || typeof defaults.cast_incremental_prompt !== 'string' || !defaults.cast_incremental_prompt.trim()) {
                    throw new Error(t('setup.prompts.cast-defaults-unavailable', 'Cast prompt defaults are unavailable'));
                }
                for (const pass of Object.keys(passPromptDefaults).filter(pass => pass !== 'cast')) {
                    if (['system_prompt', 'user_prompt'].some(key => typeof defaults[pass + '_' + key] !== 'string' || !defaults[pass + '_' + key].trim())) {
                        throw new Error(t('setup.prompts.experimental-defaults-unavailable', 'Prompt defaults are incomplete. Retry loading prompts before resetting.'));
                    }
                }
                if (!await showConfirm('Reset prompt and generation settings? Your current form edits will be replaced. Click Save Configuration afterward to keep the defaults.', {title: 'Replace prompt settings?', actionLabel: 'Reset form', danger: true})) { return; }

                renderPromptPresets(promptPresets, 'default');
                for (const pass of Object.keys(passPromptDefaults).filter(pass => pass !== 'cast')) {
                    passPromptDefaults[pass] = {system_prompt: defaults[pass + '_system_prompt'], user_prompt: defaults[pass + '_user_prompt']};
                }
                passPromptDefaults.cast = {whole_book_prompt: defaults.cast_whole_book_prompt, incremental_prompt: defaults.cast_incremental_prompt};
                for (const pass of Object.keys(passPromptDefaults)) {
                    renderPassPromptPresets(pass, passPromptPresets[pass], 'default');
                }
                if (defaults.review_system_prompt) {
                    document.getElementById('review-system-prompt').value = defaults.review_system_prompt;
                }
                if (defaults.review_user_prompt) {
                    document.getElementById('review-user-prompt').value = defaults.review_user_prompt;
                }
                if (defaults.persona_system_prompt) {
                    document.getElementById('persona-system-prompt').value = defaults.persona_system_prompt;
                }
                if (defaults.persona_user_prompt) {
                    document.getElementById('persona-user-prompt').value = defaults.persona_user_prompt;
                }
                if (defaults.persona_advanced_prompt) {
                    document.getElementById('persona-advanced-prompt').value = defaults.persona_advanced_prompt;
                }
                document.getElementById('persona-reference-chars').value = defaults.persona_reference_chars ?? 12000;
                document.getElementById('persona-unknown-network-context').checked = defaults.persona_allow_unknown_network_context ?? false;
                document.getElementById('review-labels-only').checked = defaults.review_labels_only === true;
                renderReviewLabelsOnlyPointer();
                applyGenerationSettings(g);
                showToast(t('setup.prompts.defaults-on-form', 'Default prompts and generation settings are on this form. Click Save Configuration to keep them.'), 'success');
            } catch (e) {
                console.error("Failed to fetch default prompts", e);
                showToast(t('setup.prompts.defaults-failed-toast', 'Could not load defaults. Check the Alexandria server, then try Reset to Defaults again.'), 'error');
            }
        };

        // The switch is saved Setup config, so it stays in Prompt studio, but the
        // Script tab is where the other review toggles are looked for (#2045).
        // This line names the current value and points at the original control;
        // openSetupSetting() does the navigating, so there is one jump path.
        function renderReviewLabelsOnlyPointer() {
            const pointer = document.getElementById('review-labels-only-pointer');
            const control = document.getElementById('review-labels-only');
            if (!pointer || !control) { return; }
            const state = control.checked
                ? t('script.review.labels-only.state.on', 'on')
                : t('script.review.labels-only.state.off', 'off');
            pointer.textContent = t('script.review.labels-only.pointer',
                'Labels-only review: {state} — change in Setup → Prompt studio', {state});
        }
        window.renderReviewLabelsOnlyPointer = renderReviewLabelsOnlyPointer;
        renderReviewLabelsOnlyPointer();

        // The whole payload in one place, so a bad field (a non-numeric rescue
        // window, malformed JSON) throws here and is shown, not swallowed.
        function getParallelWorkersInput() {
            return Math.max(1, parseInt(document.getElementById('parallel-workers').value) || 2);
        }

        function getConfigPreviewProposal() {
            const active = getEditedLlmProfile();
            const payload = buildConfigPayload(getParallelWorkersInput());
            return JSON.parse(JSON.stringify({...payload, llm: active, ['llm_' + currentLlmMode]: active}));
        }

        function buildConfigPayload(parallelWorkers) {
            const presetPayload = promptPresetPayload();
            const passPayload = {};
            for (const pass of Object.keys(passPromptDefaults)) {
                const payload = getPassPromptPresetPayload(pass);
                passPayload[pass + '_preset'] = payload.active;
                passPayload[pass + '_prompt_presets'] = payload.own;
            }
            // An untouched slot comes straight from the browser-parsed GET
            // response, whose numbers may already be rounded. Its exact text
            // travelled alongside it; declare that text authoritative so an
            // unrelated save cannot rewrite the stored body.
            const withExactBody = profile => (profile && typeof profile === 'object'
                && typeof profile.provider_extra_body_json === 'string'
                && profile.provider_extra_body_raw !== true)
                ? {...profile, provider_extra_body_raw: true} : profile;
            return {
                llm: withExactBody(llmProfiles[currentLlmMode]),
                llm_mode: currentLlmMode,
                llm_local: withExactBody(llmProfiles.local),
                llm_remote: withExactBody(llmProfiles.remote),
                llm_remote_ssh: document.getElementById('llm-ssh').value.trim() || null,
                llm_failover: document.getElementById('llm-failover').checked,
                tts: {
                    mode: document.getElementById('tts-mode').value,
                    url: document.getElementById('tts-url').value,
                    external_urls: document.getElementById('tts-external-urls').value.split('\n').map(u => u.trim()).filter(Boolean),
                    external_timeout_seconds: getNumFieldValue('tts-external-timeout', 300, true),
                    device: document.getElementById('tts-device').value,
                    language: document.getElementById('tts-language').value,
                    parallel_workers: parallelWorkers,
                    batch_seed: document.getElementById('batch-seed').value ? parseInt(document.getElementById('batch-seed').value) : null,
                    compile_codec: document.getElementById('compile-codec').checked,
                    max_new_tokens: getNumFieldValue('tts-max-new-tokens', 2048, true),
                    batch_group_by_type: document.getElementById('batch-group-by-type').checked,
                    sub_batch_enabled: document.getElementById('sub-batch-enabled').checked,
                    reproducible_takes: document.getElementById('reproducible-takes').checked,
                    ...(typeof getSynthesisWindowConfig === 'function' ? getSynthesisWindowConfig() : {}),
                    ...(typeof getSynthesisRecoveryConfig === 'function' ? getSynthesisRecoveryConfig() : {}),
                    ...(typeof getSpeechVerificationConfig === 'function' ? getSpeechVerificationConfig() : {}),
                    sub_batch_min_size: getNumFieldValue('sub-batch-min-size', 4, true),
                    sub_batch_ratio: getNumFieldValue('sub-batch-ratio', 5),
                    sub_batch_max_items: getNumFieldValue('sub-batch-max-items', 0, true),
                    pause_between_speakers_ms: getNumFieldValue('pause-between-speakers', 500, true),
                    pause_same_speaker_ms: getNumFieldValue('pause-same-speaker', 250, true),
                    ...getDesignTextRangeInput()
                },
                prompts: {
                    system_prompt: document.getElementById('system-prompt').value,
                    user_prompt: document.getElementById('user-prompt').value,
                    attribution_preset: presetPayload.active,
                    review_system_prompt: document.getElementById('review-system-prompt').value,
                    review_user_prompt: document.getElementById('review-user-prompt').value,
                    review_labels_only: document.getElementById('review-labels-only').checked,
                    persona_system_prompt: document.getElementById('persona-system-prompt').value,
                    persona_user_prompt: document.getElementById('persona-user-prompt').value,
                    persona_advanced_prompt: document.getElementById('persona-advanced-prompt').value,
                    persona_reference_chars: Number(document.getElementById('persona-reference-chars').value || 12000),
                    persona_allow_unknown_network_context: document.getElementById('persona-unknown-network-context').checked,
                    ...passPayload
                },
                prompt_presets: presetPayload.own,
                generation: {
                    chunk_size: legacyChunkSize,
                    max_tokens: parseInt(document.getElementById('max-tokens').value) || 4096,
                    max_input_tokens: getOptionalTokenInput('max-input-tokens', 'Global input ceiling'),
                    temperature: getNumFieldValue('temperature', 0.6),
                    top_p: getNumFieldValue('top-p', 0.8),
                    top_k: getNumFieldValue('top-k', 0, true),
                    min_p: getNumFieldValue('min-p', 0),
                    presence_penalty: getNumFieldValue('presence-penalty', 0.0),
                    banned_tokens: document.getElementById('banned-tokens').value
                        ? document.getElementById('banned-tokens').value.split(',').map(t => t.trim()).filter(t => t)
                        : [],
                    merge_narrators: document.getElementById('merge-narrators').checked,
                    three_pass_chunk_size: getNumFieldValue('tp-chunk-size', 3000, true),
                    three_pass_attribute_batch_size: getNumFieldValue('tp-attribute-batch-size', 25, true),
                    three_pass_attribute_target_chars: getNumFieldValue('tp-attribute-target-chars', 0, true),
                    review_target_chars: getNumFieldValue('review-target-chars', 0, true),
                    three_pass_instruct_target_chars: getNumFieldValue('tp-instruct-target-chars', 0, true),
                    three_pass_instruct_context_chars: getNumFieldValue('tp-instruct-context-chars', 0, true),
                    three_pass_attribute_context_chars: getNumFieldValue('tp-attribute-context-chars', 0, true),
                    three_pass_attribute_prompt_variant: (selectedPromptPreset() || {}).variant || 'michel2_full',
                    three_pass_segment_output_ratio: getNumFieldValue('tp-segment-output-ratio', 3.0),
                    three_pass_segment_temperature: getNumFieldValue('tp-segment-temperature', 0.1),
                    three_pass_attribute_temperature: getNumFieldValue('tp-attribute-temperature', 0.1),
                    three_pass_instruct_temperature: getNumFieldValue('tp-instruct-temperature', 0.1),
                    three_pass_segmentation: document.getElementById('tp-segmentation').value || 'auto',
                    three_pass_pass1_format: document.getElementById('tp-pass1-format').value || 'ordinary',
                    three_pass_delivery_direction: document.getElementById('tp-delivery-direction').value || 'off',
                    three_pass_quoted_must_be_spoken: document.getElementById('tp-quoted-must-be-spoken').checked,
                    three_pass_unquoted_must_be_narrator: document.getElementById('tp-unquoted-must-be-narrator').checked,
                    three_pass_keep_whole_batch: document.getElementById('tp-keep-whole-batch').checked,
                    three_pass_group_rule: document.getElementById('tp-group-rule').checked,
                    cast_list_incremental: document.getElementById('cast-list-incremental').checked,
                    cast_list_source_chars: getNumFieldValue('cast-list-source-chars', 30000, true),
                    cast_list_max_tokens: getNumFieldValue('cast-list-max-tokens', 8000, true),
                    three_pass_speaker_traits: document.getElementById('tp-speaker-traits').checked,
                    context_rescue_windows: getIntListInput('context-rescue-windows', 'Context rescue windows', [2000, 4000, 6000]),
                    context_rescue_retries: getNumFieldValue('context-rescue-retries', 2, true)
                }
            };
        }


        document.getElementById('config-form').addEventListener('submit', async (e) => {
            e.preventDefault();
            if (configSavePending) { return; }

            // Validate parallel workers
            let parallelWorkers = getParallelWorkersInput();
        document.getElementById('parallel-workers').value = parallelWorkers;

            // Persist whatever's currently shown into the active profile first,
            // then send both profiles + the active one (mirrored server-side into `llm`).
            try {
                syncCurrentLlmProfile();
            } catch (e) {
                showConfigValidationError(e);
                return;
            }
            let config;
            try {
                config = buildConfigPayload(parallelWorkers);
            } catch (e) {
                showConfigValidationError(e);
                return;
            }
            try {
                const promptSnapshot = getPromptPresetEditorSnapshot('attribution');
                await saveConfigPayload(config, async () => {
                    savedLlmMode = config.llm_mode;
                    savedConfigPromptSnapshot = promptSnapshot;
                    renderActiveLlmModeBadge();
                    showToast(t('setup.config.saved-toast', 'Configuration Saved!'), 'success');
                    await refreshSavedConfigFeedback(true);
                });
            } catch (e) {
                showActionError(t('setup.config.save-failed', 'Configuration save was not confirmed'), e, t('setup.config.save-recovery', 'Review the current saved settings and the error details before saving again. Your form fields remain available.'));
            }
        });

        // --- Script Tab ---
        function renderEpubExtractionReport(report) {
            const panel = document.getElementById('epub-extraction-report-panel');
            const preview = document.getElementById('epub-extraction-report-json');
            if (!panel || !preview) { return; }
            preview.textContent = report ? JSON.stringify(report, null, 2) : '';
            panel.hidden = !report;
            panel.open = false;
        }
        function getReadaloudWarning(upload) {
            const reader = upload.html_reader_warning;
            if (!reader) {
                return getNavigationWarning(upload);
            }
            const notice = reader.command
                ? t('script.upload.html-package-missing', 'The package selectolax is missing or does not load, so the app reads HTML chapters with its older reader. The log names the reason. With Pinokio, stop the app and click Update. With your own Python environment, run this command in it, then restart the app: {command}', reader)
                : t('script.upload.html-older-reader', 'The app reads some HTML chapters with its older reader, because the newer one cannot read them correctly. The log names the reason for each chapter. Chapters: {count}. First: {resource}', reader);
            // Without another warning, readaloud_warning holds only this sentence in English.
            const other = upload.readaloud_warning_key || upload.ambiguous_navigation_encoding;
            return joinUiSentences([other ? getNavigationWarning(upload) : '', notice]);
        }
        function getNavigationWarning(upload) {
            if (upload.readaloud_warning_key === 'script.upload.ambiguous-navigation' || upload.ambiguous_navigation_encoding) {
                const notice = t('script.upload.ambiguous-navigation', 'The EPUB table of contents can be read in two encodings. Check the chapter titles before recording.');
                if (upload.ambiguous_navigation_encoding) {
                    return joinUiSentences([getReadaloudExportWarning(upload), notice]);
                }
                return notice;
            }
            return getReadaloudExportWarning(upload);
        }
        function getReadaloudExportWarning(upload) {
            const values = upload.readaloud_warning_values;
            switch (upload.readaloud_warning_key) {
                case 'script.upload.unsafe-member':
                    return t('script.upload.unsafe-member', 'Read-along export is unavailable. Unsafe EPUB archive member: {member}', values);
                case 'script.upload.missing-nav-target':
                    return t('script.upload.missing-nav-target', 'Read-along export will skip table of contents links to missing files, including {href}.', values);
                case 'script.upload.rebuilt-nav':
                    return t('script.upload.rebuilt-nav', 'Could not use EPUB navigation files {members}. Read-along export will rebuild navigation from the NCX.', values);
                case 'script.upload.replaced-nav':
                    return t('script.upload.replaced-nav', 'Skipped unsafe EPUB navigation file {member}. Using the NCX table of contents.', values);
                case 'script.upload.skipped-navigation':
                    return t('script.upload.skipped-navigation', 'Skipped unsafe EPUB navigation files: {members}', values);
                case 'script.upload.readaloud-warning':
                    return t('script.upload.readaloud-warning', 'Read-along export is unavailable. {detail}', values);
                default:
                    return upload.readaloud_warning || '';
            }
        }
        window.renderEpubExtractionReport = renderEpubExtractionReport;

        let existingUploadsLoadRequest = 0;

        async function loadExistingScriptUploads() {
            const request = ++existingUploadsLoadRequest;
            const status = document.getElementById('existing-uploads-status');
            try {
                const uploads = await API.get('/api/uploads');
                if (request !== existingUploadsLoadRequest) { return; }
                const options = uploads.map(item =>
                    `<option value="${escapeHtml(item.filename)}">${escapeHtml(item.filename)} (${Math.ceil(item.size / 1024)} KB)</option>`
                ).join('');
                document.getElementById('existing-upload-select').innerHTML =
                    `<option value="" data-i18n="script.existing-upload.empty" data-i18n-source="Choose an existing TXT/MD file…">${escapeHtml(t('script.existing-upload.empty', 'Choose an existing TXT/MD file…'))}</option>` + options;
                scriptBatchUploads = uploads;
                renderScriptBatchUploads();
                if (status) { status.innerHTML = ''; }
            } catch (e) {
                if (request !== existingUploadsLoadRequest) { return; }
                console.debug('Existing upload list unavailable', e);
                if (status) {
                    status.innerHTML = `<span class="text-warning">${escapeHtml(t('script.existing-upload.refresh-failed', 'Could not refresh existing uploads. The displayed list may be out of date. Check that Alexandria is running, then retry.'))}</span> <button type="button" class="btn btn-sm btn-outline-secondary" onclick="loadExistingScriptUploads()">${escapeHtml(t('script.existing-upload.retry', 'Retry uploads'))}</button>`;
                }
            }
        }

        window.selectExistingScriptUpload = async () => {
            const select = document.getElementById('existing-upload-select');
            if (!select.value) { return; }
            window.resetDocxPreview?.();
            window.resetCalibreSourceView?.();
            window.resetReadalongViews?.();
            const filename = select.value;
            let book = currentBookFilename;
            const request = {};
            window._bookSelectionEpoch++;
            window._existingUploadSelectionRequest = request;
            const isCurrent = () => window._existingUploadSelectionRequest === request
                && select.value === filename && currentBookFilename === book;
            if (!await ensureCastListEditsDiscardable()) {
                if (isCurrent()) { select.value = currentBookFilename; }
                return;
            }
            if (!isCurrent()) { return; }
            window.renderEpubExtractionReport?.(null);
            const statusEl = document.getElementById('upload-status');
            const selecting = enqueueBookSelection(request, async () => {
                if (!isCurrent()) { return; }
                const result = await API.post('/api/uploads/select', { filename });
                if (!isCurrent()) { return; }
                applyCurrentBookFilename(result.stored_filename);
                book = currentBookFilename;
                if (/^[0-9a-f]{64}$/.test(result.book_identity_token || '')) {
                    window._selectedUploadIdentity = { filename: book, token: result.book_identity_token, request };
                }
                document.getElementById('file-upload').value = '';
                statusEl.innerHTML = `<span class="text-success"><i class="fas fa-check me-1"></i>${escapeHtml(t('script.existing-upload.reusing', 'Reusing: {file}', {file: result.stored_filename}))}</span>`;
                document.getElementById('cast-list-panel').style.display = 'none';
                clearCastListEditor();
                await loadCastList(false);
            });
            try { await selecting; }
            catch (e) {
                if (isCurrent()) { statusEl.innerHTML = `<span class="text-danger">${escapeHtml(getActionErrorMessage(t('script.existing-upload.select-unconfirmed', 'Book selection was not confirmed'), e, t('script.existing-upload.select-recovery', 'Check the current loaded book before selecting another upload.')))}</span>`; }
            } finally {
                if (window._existingUploadSelectionPending === selecting) { window._existingUploadSelectionPending = null; }
            }
        };

        window.openRetainedDocxDetails = async function() {
            const details = document.getElementById('docx-retained-details');
            details.hidden = false;
            details.textContent = t('script.docx.loading-metadata', 'Loading retained DOCX metadata...');
            try {
                const inventory = await API.get('/api/uploads/docx-retained');
                details.textContent = JSON.stringify(inventory, null, 2);
            } catch (error) {
                details.textContent = t('script.docx.inventory-unavailable', 'Retained DOCX inventory unavailable. Retry inspection before offline cleanup.');
            }
        };

        let docxPreviewCandidate = null;
        window.resetDocxPreview = function() {
            docxPreviewCandidate = null;
            document.getElementById('docx-preview-panel').hidden = true;
            document.getElementById('docx-preview-cancel').disabled = false;
            for (const id of ['docx-preview-policy', 'docx-preview-warnings', 'docx-preview-text']) {
                document.getElementById(id).textContent = '';
            }
        };
        function isCurrentDocxPreview(candidate) {
            return docxPreviewCandidate === candidate
                && window._existingUploadSelectionRequest === candidate.request
                && window._bookSelectionEpoch === candidate.epoch
                && currentBookFilename === candidate.book
                && document.getElementById('file-upload').files[0] === candidate.file;
        }
        async function sendDocxUpload(file, digest = null) {
            const body = new FormData();
            body.append('file', file);
            const query = digest === null ? '&docx_preview=true'
                : `&docx_confirmed=true&docx_preview_digest=${encodeURIComponent(digest)}`;
            const response = await fetch('/api/upload?select_active=false' + query, {method: 'POST', body});
            await API._handleError(response);
            return response.json();
        }
        window.previewDocxUpload = async function(file, request) {
            window.resetDocxPreview();
            const candidate = {file, request, epoch: window._bookSelectionEpoch, book: currentBookFilename, accepting: false};
            docxPreviewCandidate = candidate;
            const status = document.getElementById('upload-status');
            try {
                const preview = await sendDocxUpload(file);
                if (!isCurrentDocxPreview(candidate)) { return; }
                if (typeof preview.text !== 'string' || typeof preview.policy_text !== 'string'
                    || !Array.isArray(preview.warnings) || !preview.warnings.every(value => typeof value === 'string')
                    || !/^[0-9a-f]{64}$/.test(preview.preview_digest || '')) {
                    throw new Error(t('script.docx.invalid-preview', 'Invalid DOCX preview response; preview this file again.'));
                }
                candidate.preview = preview;
                document.getElementById('docx-preview-policy').textContent = preview.policy_text;
                document.getElementById('docx-preview-warnings').textContent = preview.warnings.join('\n');
                document.getElementById('docx-preview-text').textContent = preview.text;
                document.getElementById('docx-preview-accept').disabled = false;
                document.getElementById('docx-preview-panel').hidden = false;
                status.textContent = t('script.docx.review-before-accepting', 'Review the entire extracted text before accepting. The current book is unchanged.');
            } catch (error) {
                if (!isCurrentDocxPreview(candidate)) { return; }
                window.resetDocxPreview();
                document.getElementById('file-upload').value = '';
                status.textContent = describeApiError(error);
            }
        };
        window.cancelDocxPreview = function() {
            if (docxPreviewCandidate?.selecting) {
                document.getElementById('upload-status').textContent = t('script.docx.selection-submitted', 'Book selection has already been submitted; wait for its result before selecting another book.');
                return;
            }
            window.resetDocxPreview();
            window._bookSelectionEpoch++;
            window._existingUploadSelectionRequest = {};
            document.getElementById('file-upload').value = '';
            document.getElementById('upload-status').textContent = t('script.docx.preview-cancelled', 'DOCX preview cancelled. No new source selected.');
        };
        window.acceptDocxPreview = async function() {
            const candidate = docxPreviewCandidate;
            if (!candidate || !candidate.preview || candidate.accepting || !isCurrentDocxPreview(candidate)) { return; }
            candidate.accepting = true;
            document.getElementById('docx-preview-accept').disabled = true;
            const status = document.getElementById('upload-status');
            try {
                const uploaded = await sendDocxUpload(candidate.file, candidate.preview.preview_digest);
                if (!isCurrentDocxPreview(candidate)) { return; }
                if (uploaded.preview_digest !== candidate.preview.preview_digest || typeof uploaded.stored_filename !== 'string') {
                    throw new Error('DOCX acceptance receipt did not match the displayed preview.');
                }
                await enqueueBookSelection(candidate.request, async () => {
                    if (!isCurrentDocxPreview(candidate)) { return; }
                    if (!await ensureCastListEditsDiscardable()) {
                        candidate.accepting = false;
                        document.getElementById('docx-preview-accept').disabled = false;
                        return;
                    }
                    if (!isCurrentDocxPreview(candidate)) { return; }
                    candidate.selecting = true;
                    document.getElementById('docx-preview-cancel').disabled = true;
                    status.textContent = t('script.docx.selecting-accepted', 'Selecting the accepted DOCX text...');
                    const selected = await API.post('/api/uploads/select', {filename: uploaded.stored_filename});
                    if (!isCurrentDocxPreview(candidate)) { return; }
                    candidate.selectedBook = selected.stored_filename;
                    applyCurrentBookFilename(selected.stored_filename);
                    if (/^[0-9a-f]{64}$/.test(selected.book_identity_token || '')) {
                        window._selectedUploadIdentity = {filename: currentBookFilename, token: selected.book_identity_token, request: candidate.request};
                    }
                    document.getElementById('existing-upload-select').value = '';
                    status.textContent = t('script.docx.accepted', 'Accepted DOCX text: {file}. Exact original and receipt retained.', {file: selected.stored_filename});
                    document.getElementById('cast-list-panel').style.display = 'none';
                    clearCastListEditor();
                    await loadCastList(false);
                    if (window._existingUploadSelectionRequest !== candidate.request
                        || window._bookSelectionEpoch !== candidate.epoch
                        || currentBookFilename !== selected.stored_filename) { return; }
                    await loadExistingScriptUploads();
                });
            } catch (error) {
                if (!isCurrentDocxPreview(candidate)
                    && !(candidate.selectedBook === currentBookFilename
                        && window._existingUploadSelectionRequest === candidate.request
                        && window._bookSelectionEpoch === candidate.epoch)) { return; }
                window.resetDocxPreview();
                // Same same-file retry rule as the preview catch above:
                // clear the input so picking this DOCX again fires 'change'.
                document.getElementById('file-upload').value = '';
                status.textContent = t('script.docx.accept-unconfirmed', 'DOCX acceptance or selection was not confirmed. Check existing uploads and the current book before retrying. {error}', {error: describeApiError(error)});
            }
        };

        document.getElementById('file-upload').addEventListener('change', async () => {
            window.resetDocxPreview?.();
            window.resetCalibreSourceView?.();
            window.resetReadalongViews?.();
            const fileInput = document.getElementById('file-upload');
            const statusEl = document.getElementById('upload-status');
            if (fileInput.files.length === 0) { return; }
            const file = fileInput.files[0];
            const includeExtractionReport = /\.epub$/i.test(file.name)
                && document.getElementById('epub-extraction-report-enabled')?.checked === true;
            if (!await ensureCastListEditsDiscardable()) { fileInput.value = ''; return; }
            if (fileInput.files[0] !== file) { return; }
            window.renderEpubExtractionReport?.(null);

            const request = {};
            window._bookSelectionEpoch++;
            window._existingUploadSelectionRequest = request;
            const isCurrent = () => window._existingUploadSelectionRequest === request
                && fileInput.files[0] === file;
            statusEl.innerHTML = `<span class="text-info"><i class="fas fa-spinner fa-spin me-1"></i>${escapeHtml(t('script.upload.loading', 'Loading file...'))}</span>`;
            if (/\.docx$/i.test(file.name)) {
                await window.previewDocxUpload(file, request);
                return;
            }
            try {
                await enqueueBookSelection(request, async () => {
                    if (!isCurrent()) { return; }
                    const res = await API.upload(file, {includeExtractionReport});
                    if (!isCurrent()) { return; }
                    applyCurrentBookFilename(res.stored_filename);
                    window.renderEpubExtractionReport?.(res.extraction_report || null);
                    if (/^[0-9a-f]{64}$/.test(res.book_identity_token || '')) {
                        window._selectedUploadIdentity = { filename: currentBookFilename, token: res.book_identity_token, request };
                    }
                    document.getElementById('existing-upload-select').value = '';
                    const fileStatus = res.reused
                        ? t('script.upload.status-reused', 'Reused existing copy: {file}', {file: res.stored_filename})
                        : t('script.upload.status-loaded', 'Loaded: {file}', {file: res.stored_filename});
                    statusEl.innerHTML = `<span class="text-success"><i class="fas fa-check me-1"></i>${escapeHtml(fileStatus)}</span>`;
                    if (res.readaloud_warning) {
                        statusEl.innerHTML += ` <span class="text-warning">${escapeHtml(getReadaloudWarning(res))}</span>`;
                    }
                    document.getElementById('cast-list-panel').style.display = 'none';
                    clearCastListEditor();
                    await loadCastList(false);
                    if (!isCurrent()) { return; }
                    await loadExistingScriptUploads();
                });
            } catch (e) {
                if (!isCurrent()) { return; }
                // Clear the input so re-picking the same file fires 'change'
                // again; otherwise the "try again" message cannot be acted on.
                fileInput.value = '';
                window.renderEpubExtractionReport?.(null);
                statusEl.innerHTML = `<span class="text-danger"><i class="fas fa-times me-1"></i>${escapeHtml(getActionErrorMessage(t('script.upload.unconfirmed', 'Book upload was not confirmed'), e, t('script.upload.unconfirmed-recovery', 'Check the current loaded book and existing uploads before uploading again.')))}</span>`;
            }
        });

        // Generate resumes saved progress for the same text and settings;
        // Start over asks for a fresh run (#597). Same handler, one flag.
        let _scriptStartOver = false;
        let _scriptStartOverDispatch = 0;
        let _scriptStartOverInFlight = false;
        const SCRIPT_RESTART_OWNER_CHANGED = 'The task that was cancelled is no longer the current run.';
        // Start over while a run is active (#613): the server answers 409
        // ("Script generation is running") and the page showed nothing. Now the
        // click means "cancel this run, then start again": confirm, cancel,
        // wait for the task to report not running (bounded), then generate.
        function isScriptStopped(status) {
            return status?.running === false && !status.ownership_unconfirmed;
        }

        function isExpectedScriptStop(status, claimId, startTime) {
            if (!isScriptStopped(status)) { return false; }
            const endedClaim = status.worker_claim_id || status.task_claim_id;
            return endedClaim
                ? endedClaim === claimId
                : Number.isFinite(startTime) && status.start_time === startTime;
        }

        function reportScriptRestartFailure(error) {
            showActionError(t('script.start.restart-failed', 'Start over could not be completed'), error,
                t('script.start.restart-recovery', 'Check the Script task state and start again after it stops.'), 'warning');
        }

        async function waitForScriptToStop(expectedClaimId, {
            isCurrent = () => true, maxMs = 30000, checks = Infinity, intervalMs = 500,
            keepHistoricalStop = () => false, startTime,
        } = {}) {
            const started = Date.now();
            for (let attempt = 0; attempt < checks && Date.now() - started < maxMs && isCurrent(); attempt++) {
                let status;
                try { status = await API.get('/api/status/script'); } catch (e) { return false; }
                if (status?.worker_pending) {
                    await new Promise(r => setTimeout(r, intervalMs));
                    continue;
                }
                if (isScriptStopped(status)) {
                    if (isExpectedScriptStop(status, expectedClaimId, startTime)) {
                        return isCurrent() || keepHistoricalStop() ? status : false;
                    }
                    if (isCurrent()) { throw Error('The terminal status did not identify the run that was cancelled.'); }
                    return false;
                }
                if (!isCurrent() || (status?.task_claim_id && status.task_claim_id !== expectedClaimId)) { return false; }
                await new Promise(r => setTimeout(r, intervalMs));
            }
            return false;
        }

        function matchesScriptRestartOwner(claimId, originalToken) {
            const token = window._scriptRecoveryRunToken || 0;
            const record = window.getScriptAdmissionByToken?.(token);
            if ((record?.restartInvalidated || record?.restartContended)
                && record.restartClaimId === claimId) { return false; }
            // Reattachment can assign the same server owner its first browser token.
            if (record?.claimId) { return record.claimId === claimId; }
            return token === originalToken;
        }

        function bindScriptRestartTarget(scope, record) {
            if (record.restartClaimId && record.restartClaimId !== scope.claimId) {
                delete record.restartStop;
                delete record.restartInvalidated;
                delete record.restartContended;
            }
            record.restartClaimId = scope.claimId;
            record.restartStartTime = scope.startTime;
            scope.record = record;
        }

        async function stopScriptForRestart(claimId, isCurrent, source, waitOptions) {
            if (!claimId || !isCurrent()) { return false; }
            const status = await API.get('/api/status/script').catch(() => null);
            if (!isCurrent() || !status?.running || status.ownership_unconfirmed || status.worker_pending
                || status.task_claim_id !== claimId) { return false; }
            const current = window.getScriptAdmissionByToken?.(window._scriptRecoveryRunToken);
            const pending = current?.source === 'generate' && current.state === 'provisional' ? current : null;
            const target = pending || (current?.claimId === claimId ? current : null);
            if (pending?.restartClaimId && pending.restartClaimId !== claimId) { return false; }
            const scope = {claimId, startTime: status.start_time, record: null};
            if (target) { bindScriptRestartTarget(scope, target); }
            window._scriptRestartScope = scope;
            try {
                try {
                    await API.post('/api/generate_script/cancel', {expected_claim_id: claimId});
                } catch (e) { return false; }
                if (!isCurrent()) { return false; }
                _resetPauseBtn('btn-pause-script');
                const stopped = await waitForScriptToStop(claimId, {
                    ...waitOptions, isCurrent, keepHistoricalStop: () => !!scope.record, startTime: scope.startTime,
                });
                if (!stopped) { return false; }
                const stoppedRun = scope.record;
                if (stoppedRun) {
                    stoppedRun.restartStop = stopped;
                    if (!isCurrentScriptRecoveryRun(stoppedRun.token) && stoppedRun.claimId === claimId
                        && (stoppedRun.state === 'accepted' || stoppedRun.state === 'superseded')) {
                        completeScriptAdmission(stoppedRun, stopped, source);
                    }
                }
                if (!isCurrent()) { return false; }
                const record = window.getScriptAdmissionByToken?.(window._scriptRecoveryAcceptedRun);
                if (record?.claimId === claimId) { window.onScriptTaskTerminal?.(stopped, record.token, source); }
                return stopped;
            } finally {
                window._scriptRestartScope = null;
            }
        }

        function queueScriptRestart(claimId) {
            const runToken = window._scriptRecoveryRunToken;
            window._scriptQueuedRestart = {
                selection: makeScriptRecoveryStatus(window._scriptRecoveryGeneration || 0, true),
                epoch: window._bookSelectionEpoch,
                runToken,
                claimId,
            };
            showToast(t('script.start.restart-queued', 'Start over is queued until the current start finishes.'), 'info');
        }
        document.getElementById('btn-gen-script-fresh').addEventListener('click', async () => {
            if (_scriptStartOverInFlight) { return; }
            if (document.getElementById('script-batch-mode')?.checked) {
                showToast(t('script.start-over.single-book', 'Start over applies to a single book. Turn off Batch Mode to use it.'), 'warning');
                return;
            }
            const book = currentBookFilename;
            const batch = !!document.getElementById('script-batch-mode')?.checked;
            const epoch = window._bookSelectionEpoch;
            const bookEpoch = window._scriptRecoveryBookEpoch || 0;
            const dispatch = _scriptStartOverDispatch;
            const runToken = window._scriptRecoveryRunToken || 0;
            const isCurrent = () => book === currentBookFilename && batch === !!document.getElementById('script-batch-mode')?.checked
                && epoch === window._bookSelectionEpoch && bookEpoch === (window._scriptRecoveryBookEpoch || 0);
            let state;
            try {
                state = await API.get('/api/status/script');
                if (!state) { throw Error('Script status is unavailable'); }
            }
            catch (e) {
                console.error('Could not check Script status before starting over:', e);
                showToast(t('script.start-over.status-unavailable', 'Script status could not be checked. Check that Alexandria is running, then try Start over again.'), 'warning');
                return;
            }
            const running = !!(state.running || state.ownership_unconfirmed);
            if (state.worker_pending) {
                showToast(t('script.start.restart-recovery', 'Check the Script task state and start again after it stops.'), 'warning');
                return;
            }
            const claimId = state.ownership_unconfirmed ? null : state.task_claim_id;
            const ownsConsentRun = () => running
                ? matchesScriptRestartOwner(claimId, runToken)
                : runToken === (window._scriptRecoveryRunToken || 0);
            const question = running
                ? 'Cancel the current run, discard its saved progress, and start again from chunk 1?'
                : 'Discard the saved progress for this text and start again from chunk 1?';
            if (!await showConfirm(question, {title: 'Discard script progress?', actionLabel: 'Start over', danger: true})) { return; }
            if (!isCurrent()) { showToast(t('script.start-over.changed', 'The book or Batch Mode changed. Review it before starting over.'), 'warning'); return; }
            if (_scriptStartOverInFlight || dispatch !== _scriptStartOverDispatch) { return; }
            if (running && (!claimId || !ownsConsentRun())) {
                showToast(t('script.start.restart-recovery', 'Check the Script task state and start again after it stops.'), 'warning');
                return;
            }
            if (!ownsConsentRun()) { return; }
            // Claim the entire handoff before checking the owner or sending Cancel.
            _scriptStartOverInFlight = true;
            _scriptStartOverDispatch++;
            try {
                if (running) {
                    const stopped = await stopScriptForRestart(claimId,
                        () => isCurrent() && ownsConsentRun(), 'start-over');
                    if (!isCurrent()) { return; }
                    if (!ownsConsentRun()) { throw Error(SCRIPT_RESTART_OWNER_CHANGED); }
                    if (!stopped) {
                        showToast(t('script.start-over.not-stopped', 'The run has not stopped yet - try Start over again in a moment.'), 'warning');
                        return;
                    }
                    if (window._scriptGeneratePending) {
                        queueScriptRestart(claimId);
                        return;
                    }
                }
                if (!isCurrent()) { showToast(t('script.start-over.changed', 'The book or Batch Mode changed. Review it before starting over.'), 'warning'); return; }
                _scriptStartOver = true;
                window._scriptStartOver = true;
                window._scriptRestartFromClaimId = running ? claimId : null;
                // the page's own poller re-enables Generate a tick after the run
                // stops; a click on a still-disabled button is silently dropped
                document.getElementById('btn-gen-script').disabled = false;
                document.getElementById('btn-gen-script').click();
            } catch (e) {
                reportScriptRestartFailure(e);
            } finally {
                _scriptStartOverInFlight = false;
            }
        });
        let bookPreflightJob = null;
        let bookPreflightPending = false;

        function renderBookPreflightVisibility() {
            const batch = !!document.getElementById('script-batch-mode')?.checked;
            document.getElementById('btn-gen-script-fresh').style.display = batch ? 'none' : '';
            const controls = document.getElementById('book-preflight-controls');
            if (controls) { controls.hidden = batch && !bookPreflightPending && !bookPreflightJob; }
            document.getElementById('btn-book-preflight').style.display = batch ? 'none' : '';
        }

        function renderBookPreflight(result) {
            const panel = document.getElementById('book-preflight-result');
            panel.style.display = '';
            const stale = result.source_is_current === false
                ? `<div class="text-warning">${escapeHtml(t('script.preflight.source-changed', 'The selected source has changed. This result belongs to the earlier source.'))}</div>` : '';
            const summary = result.summary;
            let details = '';
            if (summary) {
                const plan = summary.planned_calls || {};
                details = `<div>${escapeHtml(t('script.preflight.planned-calls', 'Predicted full-book calls: Step 1 {step1}, Step 2 {step2}, Step 3 {step3}. Retries can add calls.', {step1: plan[1] ?? 0, step2: plan[2] ?? 0, step3: plan[3] ?? 0}))}</div>`;
                details += (summary.samples || []).map(sample => {
                    const codes = Object.entries(sample.failure_codes || {}).map(([code, count]) => `${code}: ${count}`).join(', ');
                    return `<div>${escapeHtml(t('script.preflight.sample-row', '{label} sample, source chunk {chunk}: {status}', {label: sample.label, chunk: sample.chunk_index + 1, status: sample.status}))}${codes ? ` — ${escapeHtml(codes)}` : ''}${sample.error ? ` — ${escapeHtml(formatTaskLogLine(sample.error))}` : ''}</div>`;
                }).join('');
            }
            panel.innerHTML = `<strong>${escapeHtml(t('script.preflight.heading', 'Book test: {status}', {status: result.status}))}</strong> · ${escapeHtml(result.source_filename || '')}${stale}${details}${result.error ? `<div class="text-danger">${escapeHtml(result.error)}</div>` : ''}<div class="text-muted">${escapeHtml(t('script.preflight.guidance', 'Samples use the configured model and prompts. Passing samples does not establish full-book accuracy. Adjust settings or start generation when ready.'))}</div>`;
            document.getElementById('btn-cancel-book-preflight').style.display = result.status === 'running' ? '' : 'none';
            renderBookPreflightVisibility();
        }

        function getLoadedScriptSourceFilename() {
            return currentBookFilename || '';
        }

        window.startBookPreflight = async () => {
            if (bookPreflightPending || bookPreflightJob) { return; }
            if (document.getElementById('script-batch-mode')?.checked) {
                showToast(t('script.preflight.batch-mode', 'Switch off Batch Mode to test one book with the LLM.'), 'warning');
                return;
            }
            const source = getLoadedScriptSourceFilename();
            if (!source) { showToast(t('script.preflight.no-source', 'Select or upload a book before running preflight.'), 'warning'); return; }
            const button = document.getElementById('btn-book-preflight');
            bookPreflightPending = true;
            button.disabled = true;
            try {
                if (!(await confirmIfRemote(t('core.remote.task.book-sample-test', 'this book sample test'), true))) { return; }
                if (document.getElementById('script-batch-mode')?.checked) { return; }
                if (source !== getLoadedScriptSourceFilename()) {
                    showToast(t('script.preflight.book-changed', 'The loaded book changed. Review it before running preflight.'), 'warning'); return;
                }
                const result = await API.post('/api/generate_script/preflight', {
                    strip_front_matter: _isStripFrontMatterChecked(),
                    ...(_isLiteralSourcePreservingChecked() ? {literal_source_preserving: true} : {}),
                    first_person_narrator: document.getElementById('script-first-person-narrator').value.trim() || null
                });
                const job = result.job_id;
                bookPreflightJob = job;
                renderBookPreflight(result);
                _startPolling('book_preflight', () => API.get(`/api/generate_script/preflight/${job}`, {timeoutMs: 10000}), {
                    doneCheck: data => data.job_id === job && data.status !== 'running',
                    onTick: async data => {
                        if (bookPreflightJob !== job || data.job_id !== job) { return; }
                        renderBookPreflight(data);
                        // A Manual LLM waits for answers here, as Generate does (#1920).
                        const status = await API.get('/api/status/script', {timeoutMs: 10000});
                        if (bookPreflightJob === job) { renderManualRequest(status, 'script'); }
                    },
                    onDone: data => {
                        if (bookPreflightJob !== job || data.job_id !== job) { return; }
                        renderManualRequest({ running: false }, 'script');
                        bookPreflightJob = null;
                        button.disabled = false;
                        renderBookPreflightVisibility();
                    }
                });
            } catch (error) {
                showActionError(t('script.preflight.unconfirmed', 'Book test was not confirmed'), error, t('script.preflight.unconfirmed-recovery', 'Review the current book-test status and selected source before testing or cancelling again.'));
            } finally {
                bookPreflightPending = false;
                button.disabled = bookPreflightJob !== null;
                renderBookPreflightVisibility();
            }
        };

        window.cancelBookPreflight = async () => {
            const job = bookPreflightJob;
            if (!job) { return; }
            try {
                await API.post(`/api/generate_script/preflight/${job}/cancel`, {});
                showToast(t('script.preflight.cancel-queued', 'Book-test cancellation queued; waiting for the worker to exit.'), 'info');
            } catch (error) {
                showActionError(t('script.preflight.unconfirmed', 'Book test was not confirmed'), error, t('script.preflight.unconfirmed-recovery', 'Review the current book-test status and selected source before testing or cancelling again.'));
            }
        };
        // End book-preflight controls.

        document.getElementById('btn-gen-script').addEventListener('click', async () => {
            if (document.getElementById('btn-gen-script').disabled) { return; }
            const startOver = window._scriptStartOver === undefined ? _scriptStartOver : window._scriptStartOver;
            const expectedRestartClaimId = window._scriptRestartFromClaimId;
            const restartToken = window._scriptRecoveryRunToken || 0;
            _scriptStartOver = false;
            window._scriptStartOver = false;
            window._scriptRestartFromClaimId = null;
            if (document.getElementById('script-batch-mode').checked) {
                return _startBatchScript();
            }

            const fileInput = document.getElementById('file-upload');
            const statusEl = document.getElementById('upload-status');

            const hasLoadedFile = !!getLoadedScriptSourceFilename();
            if (!hasLoadedFile && fileInput.files.length === 0) {
                statusEl.innerHTML = `<span class="text-danger"><i class="fas fa-exclamation-triangle me-1"></i>${escapeHtml(t('script.upload.select-file', 'Please select a text file first using the file picker above.'))}</span>`;
                return;
            }

            const confirmedSelection = makeScriptRecoveryStatus(
                window._scriptRecoveryGeneration || 0, true);
            const confirmedEpoch = window._bookSelectionEpoch;
            // Single-book runs were never gated: a remote ACTIVE profile is a
            // visible choice in Setup. A remote FAILOVER target is not, so the
            // same prompt covers it here.
            if (!(await ensureScriptStartConfirmed('this script generation', true))) { return; }
            if (!scriptRecoverySelectionMatches(confirmedSelection)
                || confirmedEpoch !== window._bookSelectionEpoch) { return; }
            if (expectedRestartClaimId && !matchesScriptRestartOwner(expectedRestartClaimId, restartToken)) {
                reportScriptRestartFailure(Error(SCRIPT_RESTART_OWNER_CHANGED));
                return;
            }

            const genBtn = document.getElementById('btn-gen-script');
            const cancelBtn = document.getElementById('btn-cancel-script');
            const pauseBtn = document.getElementById('btn-pause-script');
            const retryBtn = document.getElementById('btn-retry-script');
            genBtn.disabled = true;
            retryBtn.style.display = 'none';
            cancelBtn.style.display = 'inline-block';
            pauseBtn.style.display = 'inline-block';
            pauseBtn.innerHTML = `<i class="fas fa-pause me-1"></i>${escapeHtml(t('core.pause.pause', 'Pause'))}`;
            pauseBtn.classList.remove('btn-outline-success');
            pauseBtn.classList.add('btn-outline-warning');
            _resetPauseBtn('btn-pause-script');

            if (window._scriptGeneratePending) {
                if (startOver) { queueScriptRestart(expectedRestartClaimId); }
                return;
            }
            window._scriptGeneratePending = true;
            const submittedSelection = makeScriptRecoveryStatus(
                window._scriptRecoveryGeneration || 0, true);
            const predecessor = expectedRestartClaimId ? window._scriptRecoveryRunToken : 0;
            const runToken = window.reserveScriptRecoveryRun('generate');
            if (predecessor) {
                const replacement = window.getScriptAdmissionByToken?.(runToken);
                if (replacement) { replacement.restartPredecessor = predecessor; }
            }
            let selectionUnverified = false;
            try {
                const options = {
                    strip_front_matter: _isStripFrontMatterChecked(),
                    ...(_isLiteralSourcePreservingChecked() ? {literal_source_preserving: true} : {}),
                    first_person_narrator:
                        document.getElementById('script-first-person-narrator').value.trim() || null,
                    start_over: startOver,
                    ...(expectedRestartClaimId ? {expected_restart_claim_id: expectedRestartClaimId} : {}),
                };
                let result;
                try {
                    result = await API.post('/api/generate_script', options);
                } catch (error) {
                    const proof = error?.data?.discard_confirmation;
                    const isCurrent = () => isCurrentScriptRecoveryRun(runToken)
                        && scriptRecoverySelectionMatches(submittedSelection)
                        && confirmedEpoch === window._bookSelectionEpoch
                        && !document.getElementById('script-batch-mode').checked;
                    if (startOver || error?.status !== 409
                        || error.messageKey !== 'safety.generation.recovery_evidence_refusal'
                        || !/^[0-9a-f]{64}$/.test(proof?.checkpoint_token)
                        || !/^[0-9a-f]{64}$/.test(proof?.book_token)
                        || !isCurrent()) { throw error; }
                    if (!submittedSelection.book
                        || submittedSelection.selection?.token !== proof.book_token
                        || (submittedSelection.selection.filename
                            && submittedSelection.selection.filename !== submittedSelection.book)) {
                        selectionUnverified = true;
                        throw error;
                    }
                    const actionLabel = t('safety.script.run.start-over', 'Start over');
                    const discard = await showConfirm(describeApiError(error), {
                        title: `${actionLabel}: ${submittedSelection.book}`, actionLabel, danger: true,
                    });
                    if (!discard || !isCurrent()) { throw error; }
                    result = await API.post('/api/generate_script', {
                        ...options, start_over: true,
                        legacy_checkpoint_token: proof.checkpoint_token,
                        legacy_book_token: proof.book_token,
                    });
                }
                const record = window.getScriptAdmissionByToken?.(runToken);
                const restartClaimId = record?.restartClaimId;
                const stop = record?.restartStop;
                if (restartClaimId && !isCurrentScriptRecoveryRun(runToken)) {
                    // A newer owner can finish before this acknowledgement.
                    // Record the old admission without changing the active run.
                    if (restartClaimId === result?.task_claim_id) {
                        const acknowledged = acknowledgeScriptAdmission(record.id, restartClaimId);
                        if (acknowledged && stop) { completeScriptAdmission(acknowledged, stop, 'start-over'); }
                    }
                } else if (window.confirmScriptRecoveryRun(runToken, 'generate',
                    !scriptRecoverySelectionMatches(submittedSelection), result?.task_claim_id)) {
                    if (stop && restartClaimId === result?.task_claim_id) {
                        window.onScriptTaskTerminal?.(stop, runToken, 'start-over');
                    } else {
                        pollScriptLogs('script', null, runToken);
                    }
                }
            } catch (e) {
                window.cancelScriptRecoveryRun(runToken);
                const detail = e.message || 'Unknown error';
                if (!window._scriptRecoveryRunActive) {
                    genBtn.disabled = false;
                    cancelBtn.style.display = 'none';
                    pauseBtn.style.display = 'none';
                }
                if (scriptRecoverySelectionMatches(submittedSelection)) {
                    const restart = e?.messageKey && getStartOverRefusalKind(e.messageKey);
                    if (restart) {
                        const message = selectionUnverified
                            ? `${describeApiError(e)} ${t('script.start.reselect-recovery', 'Reselect the book file before clicking Generate Annotated Script again.')}`
                            : describeApiError(e);
                        statusEl.innerHTML = `<span class="text-danger" style="white-space: pre-line"><i class="fas fa-times me-1"></i>${escapeHtml(message)}</span>`;
                    } else if (detail.includes('No input file')) {
                        statusEl.innerHTML = `<span class="text-danger"><i class="fas fa-exclamation-triangle me-1"></i>${escapeHtml(t('script.upload.no-file', 'No file loaded. Please select a text file first.'))}</span>`;
                    } else {
                        const message = getActionErrorMessage(t('script.start.unconfirmed', 'Script generation start was not confirmed'),
                            e, t('script.start.unconfirmed-recovery', 'Check the Script task state, selected book and Test Connection in Setup before starting again.'));
                        statusEl.innerHTML = `<span class="text-danger"><i class="fas fa-times me-1"></i>${escapeHtml(message)}</span>`;
                    }
                }
            } finally {
                window._scriptGeneratePending = false;
                const queued = window._scriptQueuedRestart;
                window._scriptQueuedRestart = null;
                if (queued && !_scriptStartOverInFlight && scriptRecoverySelectionMatches(queued.selection)
                    && queued.epoch === window._bookSelectionEpoch) {
                    _scriptStartOverInFlight = true;
                    _scriptStartOverDispatch++;
                    window._scriptGeneratePending = true;
                    try {
                        const target = window.getScriptAdmissionByToken?.(queued.runToken);
                        const isCurrent = () => scriptRecoverySelectionMatches(queued.selection)
                            && queued.epoch === window._bookSelectionEpoch;
                        let stopped = false;
                        if ((queued.claimId && queued.claimId !== target?.claimId)
                            || (target?.restartClaimId && (target.restartInvalidated || target.claimId !== target.restartClaimId))) {
                            throw Error(SCRIPT_RESTART_OWNER_CHANGED);
                        }
                        if (target?.state === 'accepted') {
                            stopped = await stopScriptForRestart(target.claimId,
                                () => isCurrent() && matchesScriptRestartOwner(target.claimId, target.token),
                                'queued-restart', {checks: 8, intervalMs: 60});
                        } else if (target?.state === 'delivered') {
                            const status = await API.get('/api/status/script');
                            stopped = matchesScriptRestartOwner(target.claimId, target.token)
                                && isExpectedScriptStop(status, target.claimId, target.restartStartTime);
                        }
                        if (!isCurrent()) { return; }
                        if (!stopped || !matchesScriptRestartOwner(target.claimId, target.token)) {
                            throw Error('previous run still active');
                        }
                        window._scriptStartOver = true;
                        _scriptStartOver = true;
                        window._scriptRestartFromClaimId = target.claimId;
                        const launch = document.getElementById('btn-gen-script');
                        if (launch) { launch.disabled = false; launch.click(); }
                    } catch (e) {
                        reportScriptRestartFailure(e);
                        if (!window._scriptRecoveryRunActive) {
                            genBtn.disabled = false;
                            cancelBtn.style.display = 'none';
                            pauseBtn.style.display = 'none';
                        }
                    } finally {
                        window._scriptGeneratePending = false;
                        _scriptStartOverInFlight = false;
                    }
                }
            }
        });

        // Pause is SIGSTOP on the worker, which Windows does not have; the
        // server reports that in GET /api/config capabilities. Every Pause
        // button shares _makePauseResumeHandler, which returns before posting
        // when the button is disabled, and the start paths only touch
        // display/innerHTML - so disabling here is enough to make all six
        // inert without changing any of them (issue #588: "Pause failed" on
        // every click on Windows).
        function applyPauseSupport(capabilities) {
            if (!capabilities || capabilities.pause_resume !== false) { return; }
            const scriptHint = document.getElementById('script-pause-unavailable-help');
            if (scriptHint) { scriptHint.hidden = false; }
            ['btn-pause-script', 'btn-pause-batch-script'].forEach((id) => {
                const btn = document.getElementById(id);
                if (btn) { btn.setAttribute('aria-describedby', 'script-pause-unavailable-help'); }
            });
            document.querySelectorAll('button[onclick^="pauseResume"]').forEach((btn) => {
                btn.disabled = true;
                btn.title = 'Pause is not available on Windows. Use Cancel; a cancelled run resumes from its checkpoint.';
                btn.classList.remove('btn-outline-warning');
                btn.classList.add('btn-outline-secondary');
            });
        }

        // Restores the Pause appearance after a fresh start or cancellation;
        // click handlers read the current server state before choosing an action.
        function _resetPauseBtn(btnId) {
            const btn = document.getElementById(btnId);
            if (!btn) { return; }
            btn.innerHTML = `<i class="fas fa-pause me-1"></i>${escapeHtml(t('core.pause.pause', 'Pause'))}`;
            btn.classList.remove('btn-outline-success');
            btn.classList.add('btn-outline-warning');
        }

        // Shared by every cancel-button handler in this file - posts to the
        // cancel endpoint, runs an optional onSuccess callback, and toasts on
        // failure. Added so a new cancel button doesn't have to remember to
        // copy the try/catch+toast pattern by hand.
        async function cancelTask(url, {
            onSuccess,
            errorMessage = (e) => getActionErrorMessage(t('core.cancel.not-confirmed', 'Cancellation was not confirmed'), e, t('core.cancel.recovery', 'Check the current task state before cancelling again; work may still be running.')),
            toastType = 'warning',
            timeoutMs = null,
            timeoutMessage = null,
        } = {}) {
            try {
                const result = timeoutMs !== null
                    ? await API.post(url, {}, {timeoutMs, ...(timeoutMessage ? {timeoutMessage} : {})})
                    : await API.post(url, {});
                if (onSuccess) { onSuccess(result); }
                return true;
            } catch (e) {
                showToast(errorMessage(e), toastType);
                return false;
            }
        }

        const scriptCancellationRequests = new Map();

        function clearScriptCancellation(taskName) {
            const operation = scriptCancellationRequests.get(taskName);
            if (!operation) { return; }
            scriptCancellationRequests.delete(taskName);
            operation.button.disabled = false;
            operation.hint.hidden = true;
        }

        async function requestScriptCancellation(taskName, url, buttonId, pauseId, label) {
            if (scriptCancellationRequests.get(taskName)?.pending) { return false; }
            const button = document.getElementById(buttonId);
            const hint = document.getElementById('script-cancellation-status');
            const operation = { button, hint, pending: true };
            const unconfirmedMessage = t('safety.script.cancel_unconfirmed', 'Cancellation of {task} was not confirmed. Check the task activity before trying again; work may still be running.', {task: label});
            scriptCancellationRequests.set(taskName, operation);
            button.disabled = true;
            hint.hidden = false;
            hint.textContent = t('script.cancel.requesting', 'Requesting cancellation of {task}…', {task: label});
            const accepted = await cancelTask(url, {
                timeoutMs: 10000,
                timeoutMessage: unconfirmedMessage,
                onSuccess: (result) => {
                    if (scriptCancellationRequests.get(taskName) !== operation) { return; }
                    _resetPauseBtn(pauseId);
                    hint.textContent = ['published_cleanup_stop', 'published_cleanup_stop_requested'].includes(result?.status)
                        ? t('script.cancel.published', 'The script was already published. Waiting for its worker to stop.')
                        : t('script.cancel.stopping', 'Cancelling {task}… Waiting for the worker to stop.', {task: label});
                },
            });
            if (!accepted && scriptCancellationRequests.get(taskName) === operation) {
                operation.pending = false;
                button.disabled = false;
                hint.textContent = unconfirmedMessage;
                window.updateEtaStatus?.();
            }
            return accepted;
        }

        // Same "unknown error" fallback cancelTask's default errorMessage
        // uses, for callers (debounced autosaves) that POST a real body and
        // so can't go through cancelTask itself, which always posts {}.
        function _toastSaveError(action, e) {
            showActionError(t('core.save.failed', 'Failed to save {action}', {action}), e, t('core.save.recovery', 'Review the current saved settings and task state before retrying this action.'), 'warning');
        }

        function _makePauseResumeHandler(pauseUrl, resumeUrl, btnId) {
            // Retry once or twice on 503 ("starting up, retry in a moment") instead of
            // making the user notice the toast and click again themselves.
            const postWithRetry = async (url) => {
                for (let attempt = 0; ; attempt++) {
                    try {
                        return await API.post(url, {});
                    } catch (e) {
                        if (e.status === 503 && attempt < 2) {
                            await new Promise(r => setTimeout(r, 700));
                            continue;
                        }
                        throw e;
                    }
                }
            };
            // The button is presentation; the server supplies action state.
            return async () => {
                const btn = document.getElementById(btnId);
                if (btn.disabled) { return; }
                btn.disabled = true;
                let paused;
                try {
                    try {
                        const taskName = Object.keys(PAUSE_BUTTON_FOR_TASK)
                            .find(task => PAUSE_BUTTON_FOR_TASK[task] === btnId);
                        if (!taskName) { throw new Error(t('core.pause.unknown-task', 'Unknown pause task')); }
                        const status = await API.get(`/api/status/${taskName}`);
                        paused = !!status.paused;
                    } catch (e) {
                        showActionError(t('core.pause.status-failed', 'Task status check failed'), e, t('core.pause.status-recovery', 'Wait for a current status update before trying Pause or Resume again.'), 'warning');
                        return;
                    }
                    if (!paused) {
                        await postWithRetry(pauseUrl);
                        btn.innerHTML = `<i class="fas fa-play me-1"></i>${t('core.pause.resume', 'Resume')}`;
                        btn.classList.remove('btn-outline-warning');
                        btn.classList.add('btn-outline-success');
                    } else {
                        await postWithRetry(resumeUrl);
                        btn.innerHTML = `<i class="fas fa-pause me-1"></i>${t('core.pause.pause', 'Pause')}`;
                        btn.classList.remove('btn-outline-success');
                        btn.classList.add('btn-outline-warning');
                    }
                } catch (e) {
                    showActionError(t('core.pause.not-confirmed', '{action} was not confirmed', {action: paused ? t('core.pause.resume', 'Resume') : t('core.pause.pause', 'Pause')}), e, t('core.pause.recovery', 'Check the current task state before trying Pause or Resume again.'), 'warning');
                } finally {
                    btn.disabled = false;
                }
            };
        }

        const _scriptPauseResume = _makePauseResumeHandler(
            '/api/generate_script/pause', '/api/generate_script/resume', 'btn-pause-script');
        const _batchPauseResume  = _makePauseResumeHandler(
            '/api/generate_script/batch/pause', '/api/generate_script/batch/resume', 'btn-pause-batch-script');

        // #600: the finished part of a running generation into the library,
        // run untouched. Loading it while the run continues is refused by the
        // library (the run would overwrite the active book when it finishes),
        // so the toast says how to use it.
        window.snapshotScript = async () => {
            const suggested = `${getCurrentBookName()} snapshot ${new Date().toISOString().slice(0, 16).replace('T', ' ')}`;
            const book = currentBookFilename;
            const values = await showPresetEditor({title: t('script.snapshot.save-title', 'Save snapshot'), name: suggested, includeDescription: false,
                nameLabel: t('script.snapshot.name', 'Snapshot name'), actionLabel: t('script.snapshot.save-title', 'Save snapshot'),
                helperText: t('script.snapshot.helper', 'Save the finished part of this run to the library as:')});
            if (!values) { return; }
            if (book !== currentBookFilename) { showToast(t('safety.script.snapshot_book_changed', 'The book changed. Review it before saving a snapshot.'), 'warning'); return; }
            const name = values.name;
            try {
                const res = await API.post('/api/generate_script/snapshot', { name });
                showToast(t('script.snapshot.saved', 'Snapshot "{name}" saved: {lines} finished lines ({chunks} chunks split). To work on it now, cancel this run (Generate resumes it later) and load the snapshot from the library.', {name: res.name, lines: res.entries, chunks: res.chunks_done}), 'success', 12000);
            } catch (e) {
                showActionError(t('script.snapshot.unconfirmed', 'Snapshot save was not confirmed'), e, t('script.snapshot.recovery', 'Check the saved snapshots before saving another copy.'), 'warning');
            }
        };

        window.cancelScript = () => requestScriptCancellation('script', '/api/generate_script/cancel',
            'btn-cancel-script', 'btn-pause-script', t('script.cancel.task-script', 'script generation'));
        window.pauseResumeScript      = _scriptPauseResume;

        function scriptRecoveryContextMatches(context) {
            return (window._scriptRecoveryGeneration || 0) === context.generation
                && context.book === currentBookFilename
                && context.bookEpoch === (window._scriptRecoveryBookEpoch || 0)
                && context.selection === (window._selectedUploadIdentity || null);
        }

        function makeScriptRecoveryStatus(generation, recoverable) {
            return {generation, recoverable, book: currentBookFilename,
                bookEpoch: window._scriptRecoveryBookEpoch || 0,
                selection: window._selectedUploadIdentity || null};
        }

        function scriptRecoverySelectionMatches(selection) {
            return !!selection && selection.book === currentBookFilename
                && selection.bookEpoch === (window._scriptRecoveryBookEpoch || 0)
                && selection.selection === (window._selectedUploadIdentity || null);
        }

        function isScriptRecoveryDetailCurrent(detail, book, generation) {
            return !!detail && window._scriptRecoveryDetail === detail
                && book === currentBookFilename
                && (window._scriptRecoveryGeneration || 0) === generation
                && !window._scriptRecoveryPending
                && !window._scriptRecoveryRunActive;
        }

        function isScriptRetryBusy() {
            const settled = window._scriptRecoveryConfirmed;
            const action = window._scriptRetryAction;
            return !settled || settled.recoverable !== true
                || !!window._scriptRecoveryPending || !!window._scriptRecoveryRunActive
                || !scriptRecoverySelectionMatches(settled)
                || (!!action && action.inFlight && scriptRecoverySelectionMatches(action));
        }

        function refreshScriptRetryToolbar() {
            const disabled = isScriptRetryBusy();
            const toolbar = document.getElementById('btn-retry-script');
            if (toolbar) { toolbar.disabled = disabled; }
            const inPanel = document.getElementById('script-recovery-retry');
            if (inPanel) { inPanel.disabled = disabled; }
        }
        window.refreshScriptRetryToolbar = refreshScriptRetryToolbar;

        window._scriptAdmissionSeq = window._scriptAdmissionSeq || 0;
        window._scriptAdmissions = window._scriptAdmissions || {};
        window._scriptAdmissionsByToken = window._scriptAdmissionsByToken || {};

        function createScriptAdmission(source, claimId) {
            const id = ++window._scriptAdmissionSeq;
            // The active run can roll back to an older admission.
            const token = id;
            const record = {
                id, token, source, claimId, state: 'provisional', requestSeq: 0,
                selection: makeScriptRecoveryStatus(window._scriptRecoveryGeneration || 0, true),
                epoch: window._bookSelectionEpoch,
                effects: {log: false, notify: false, release: false, read: false}
            };
            window._scriptAdmissions[id] = record;
            window._scriptAdmissionsByToken[token] = id;
            const scope = window._scriptRestartScope;
            if (scope && !scope.record && claimId === scope.claimId) { bindScriptRestartTarget(scope, record); }
            return record;
        }
        function getScriptAdmissionByToken(token) {
            const id = window._scriptAdmissionsByToken?.[token];
            return id ? (window._scriptAdmissions[id] || null) : null;
        }
        function getScriptAdmission(idOrToken) {
            if (typeof idOrToken === 'number') {
                return window._scriptAdmissions[idOrToken]
                    || window._scriptAdmissions[window._scriptAdmissionsByToken[idOrToken]] || null;
            }
            return null;
        }
        function acknowledgeScriptAdmission(id, claimId) {
            const record = window._scriptAdmissions[id];
            if (!record || !['provisional', 'accepted'].includes(record.state)) { return null; }
            if (claimId && record.claimId && claimId !== record.claimId) { return null; }
            if (claimId) { record.claimId = claimId; }
            const scope = window._scriptRestartScope;
            if (scope && !scope.record && record.claimId === scope.claimId) { bindScriptRestartTarget(scope, record); }
            record.state = 'accepted';
            record.acceptedSeq = ++record.requestSeq;
            return record;
        }
        function acceptScriptAdmission(id, claimId) {
            const record = acknowledgeScriptAdmission(id, claimId);
            if (record) { window._scriptRecoveryAcceptedRun = record.token; }
            return record;
        }
        function fenceScriptAdmission(record, capturedSeq) {
            return !!record && record.state !== 'terminal'
                && record.requestSeq === capturedSeq
                && record.epoch === window._bookSelectionEpoch
                && scriptRecoverySelectionMatches(record.selection);
        }
        window.createScriptAdmission = createScriptAdmission;
        window.getScriptAdmission = getScriptAdmission;
        window.getScriptAdmissionByToken = getScriptAdmissionByToken;
        window._scriptNotifiedTokens = {};
        window.isScriptRunDelivered = token => {
            const record = getScriptAdmissionByToken(token || 0);
            return !!record && record.state === 'delivered';
        };
        window.markScriptNotified = token => {
            const key = token || 0;
            if (window._scriptNotifiedTokens[key]) { return false; }
            window._scriptNotifiedTokens[key] = true;
            return true;
        };
        window.acceptScriptAdmission = acceptScriptAdmission;
        window.fenceScriptAdmission = fenceScriptAdmission;

        function activateScriptRecoveryRun(record) {
            window._scriptRecoveryRunToken = record.token;
            window._scriptRecoveryRunActive = true;
            window._scriptRecoveryRunSelection = record.selection;
            window._scriptRecoveryDetail = null;
            window._scriptRecoveryTerminalToken = 0;
            window._scriptRecoveryTerminalDelivered = false;
        }
        function beginScriptRecoveryRun(source, silent, claimId) {
            const record = createScriptAdmission(source, claimId);
            const token = record.token;
            activateScriptRecoveryRun(record);
            window._scriptRuns = window._scriptRuns || {};
            window._scriptRuns[token] = {source, state: 'provisional', selection: record.selection};
            window._scriptRecoveryRunSource = source;
            if (!silent) {
                const panel = document.getElementById('script-recovery-panel');
                if (panel) { panel.style.display = 'none'; panel.innerHTML = ''; }
                const retryBtn = document.getElementById('btn-retry-script');
                if (retryBtn) { retryBtn.style.display = 'none'; }
                window.refreshScriptRetryToolbar?.();
            }
            return token;
        }
        function confirmScriptRecoveryRun(token, source, silent, claimId) {
            const record = getScriptAdmissionByToken(token);
            const acceptedNow = window._scriptRecoveryAcceptedRun || 0;
            if (!isCurrentScriptRecoveryRun(token)) {
                if (acceptedNow && acceptedNow !== token
                    && !window.isScriptRunDelivered(acceptedNow)) { return false; }
            }
            if (!record || !acceptScriptAdmission(record.id, claimId)) { return false; }
            if (!isCurrentScriptRecoveryRun(token)) { activateScriptRecoveryRun(record); }
            const cleanup = window._scriptTerminalCleanup;
            if (cleanup && cleanup.token !== token) {
                const observation = getScriptAdmissionByToken(cleanup.token);
                if (observation?.state === 'provisional') { observation.state = 'superseded'; }
                window._scriptTerminalCleanup = null;
                cleanup.onReplace?.();
            }
            window._scriptRuns[token] = {source, state: 'accepted', selection: window._scriptRecoveryRunSelection};
            window._scriptRecoveryRunSource = source;
            if (silent) { return true; }
            const genBtn = document.getElementById('btn-gen-script');
            const cancelBtn = document.getElementById('btn-cancel-script');
            const pauseBtn = document.getElementById('btn-pause-script');
            if (genBtn) { genBtn.disabled = true; }
            if (cancelBtn) { cancelBtn.style.display = 'inline-block'; }
            if (pauseBtn) { pauseBtn.style.display = 'inline-block'; }
            _resetPauseBtn('btn-pause-script');
            window.refreshScriptRetryToolbar?.();
            return true;
        }
        function cancelScriptRecoveryRun(token) {
            if ((window._scriptRecoveryRunToken || 0) !== token) { return; }
            const rejected = getScriptAdmissionByToken(token);
            if (rejected?.state === 'provisional') { rejected.state = 'rejected'; }
            const accepted = window._scriptRecoveryAcceptedRun || 0;
            const acceptedRecord = getScriptAdmissionByToken(accepted);
            const observed = getScriptAdmissionByToken(rejected?.observationToken);
            const previous = acceptedRecord?.state === 'accepted' ? acceptedRecord : observed;
            if (previous && previous.token !== token && confirmScriptRecoveryRun(previous.token, previous.source)) {
                window._scriptRecoveryRestoring = false;
                window.refreshScriptRetryToolbar?.();
                return;
            } else {
                window._scriptRecoveryRunActive = false;
                window._scriptRecoveryAcceptedRun = 0;
                if (window._scriptGenerationClaim === window._scriptRecoveryRunClaim) {
                    window._scriptGenerationClaim = Math.max(0, (window._scriptGenerationClaim || 0) - 1);
                }
            }
            window.refreshScriptRetryToolbar?.();
            window._scriptRecoveryRestoring = true;
            window._scriptRecoveryRestorationSettled = false;
            window._scriptRecoveryGeneration = (window._scriptRecoveryGeneration || 0) + 1;
            window.refreshScriptRecovery?.();
            window._scriptRecoveryRestorationGeneration = window._scriptRecoveryGeneration || 0;
            window._scriptRecoveryRestorationSelection = window._scriptRecoveryRunSelection;
        }
        function isCurrentScriptRecoveryRun(token) {
            return !!token && window._scriptRecoveryRunActive
                && (window._scriptRecoveryRunToken || 0) === token;
        }
        window.isCurrentScriptRecoveryRun = isCurrentScriptRecoveryRun;
        window.armScriptRecoveryRunForReattach = () => window._scriptRecoveryRunActive
            ? (window._scriptRecoveryRunToken || 0) : beginScriptRecoveryRun('reattach');
        window.reserveScriptRecoveryRun = (source, silent) => {
            window._scriptGenerationClaim = (window._scriptGenerationClaim || 0) + 1;
            window._scriptRecoveryRunClaim = window._scriptGenerationClaim;
            return beginScriptRecoveryRun(source, silent);
        };
        window.confirmScriptRecoveryRun = confirmScriptRecoveryRun;
        window.cancelScriptRecoveryRun = cancelScriptRecoveryRun;

        function replaceObservedScriptRun(previous, claimId) {
            if (previous.restartClaimId) { previous.restartInvalidated = true; }
            if (window._scriptQueuedRestart?.runToken === previous.token) {
                window._scriptQueuedRestart = null;
            }
            const token = beginScriptRecoveryRun('observe', false, claimId);
            confirmScriptRecoveryRun(token, 'observe');
            deliverSavedScriptStop(previous);
            return token;
        }
        window.observeScriptRecoveryRun = (claimId, confirmedLive) => {
            const accepted = window._scriptRecoveryAcceptedRun || 0;
            const record = getScriptAdmissionByToken(accepted);
            if (record?.state === 'accepted') {
                if (!claimId || !record.claimId || record.claimId === claimId) { return record.token; }
                // The server replaced the accepted job. Any late status or
                // acknowledgement for the old claim now belongs to an old run.
                record.state = scriptTerminalDeliveries[record.id] ? 'delivered' : 'superseded';
                return replaceObservedScriptRun(record, claimId);
            }
            if (!window._scriptRecoveryRunActive) { return beginScriptRecoveryRun('observe', false, claimId); }
            const pending = getScriptAdmissionByToken(window._scriptRecoveryRunToken);
            if (pending?.state !== 'provisional') { return null; }
            if (confirmedLive && pending.restartClaimId && claimId && pending.restartClaimId !== claimId) {
                return replaceObservedScriptRun(pending, claimId);
            }
            // A status request issued before Generate acknowledges may be
            // observing a different server task.
            if (!pending.observationToken) { pending.observationToken = createScriptAdmission('observe', claimId).token; }
            return pending.observationToken;
        };
        window.adoptScriptRecoveryRun = token => {
            if (window._scriptRecoveryAcceptedRun !== token || window._scriptRecoveryRunActive) { return null; }
            return beginScriptRecoveryRun('adopt');
        };

        const scriptTerminalDeliveries = {};
        const scriptNotifiedClaims = new Set();
        function notifyScriptCompletion(data, claimId, runToken) {
            if (claimId && scriptNotifiedClaims.has(claimId)) { return; }
            if (runToken && !window.markScriptNotified(runToken)) { return; }
            if (claimId) { scriptNotifiedClaims.add(claimId); }
            notifyJobDone('script', '', 'finished', data);
        }

        function deliverSavedScriptStop(record) {
            if (record.state === 'superseded' && record.restartStop && record.claimId === record.restartClaimId) {
                completeScriptAdmission(record, record.restartStop, 'start-over');
            }
        }

        function deliverScriptTaskTerminal(data, runToken, source) {
            if (typeof runToken !== 'number' || runToken <= 0) { return; }
            if (data?.running || data?.ownership_unconfirmed) { return; }
            const record = getScriptAdmissionByToken(runToken);
            if (!record || record.state !== 'accepted') { return; }
            if (!isCurrentScriptRecoveryRun(runToken)
                && (window._scriptRecoveryAcceptedRun || 0) !== runToken) { return; }
            completeScriptAdmission(record, data, source);
        }
        function completeScriptAdmission(record, data, source) {
            if (scriptTerminalDeliveries[record.id]) { return; }
            scriptTerminalDeliveries[record.id] = true;
            record.state = 'delivered';
            const runToken = record.token;
            const cleanup = window._scriptTerminalCleanup;
            try {
                if (cleanup && cleanup.token === runToken) {
                    window._scriptTerminalCleanup = null;
                    try { cleanup.fn(data, runToken, source); }
                    catch (e) { console.error('Script terminal cleanup failed', e); }
                }
            } finally {
                try {
                    if (Array.isArray(data?.logs) && data.logs.length
                        && (source === 'start-over' || source === 'queued-restart')
                        && window._scriptRecoveryRunToken === runToken
                        && record.epoch === window._bookSelectionEpoch
                        && scriptRecoverySelectionMatches(record.selection)) {
                        const renderLogs = createTaskLogRenderer(document.getElementById('script-logs'));
                        renderLogs(data);
                    }
                    finishScriptRecoveryRun(runToken);
                    if (data) {
                        const confirmedClaim = data.worker_claim_id === record.claimId ? record.claimId : null;
                        notifyScriptCompletion(data, confirmedClaim, runToken);
                    }
                }
                catch (e) { console.error('Script terminal recovery failed', e); }
            }
        }
        function retireUnverifiedScriptStop(record) {
            if (!isCurrentScriptRecoveryRun(record.token) || record.state !== 'accepted') { return; }
            // A held response can still complete this admission, but cannot restore permission to restart.
            record.restartInvalidated = true;
            record.state = scriptTerminalDeliveries[record.id] ? 'delivered' : 'superseded';
            const cleanup = window._scriptTerminalCleanup;
            if (cleanup?.token === record.token) {
                window._scriptTerminalCleanup = null;
                cleanup.onReplace?.();
            }
            finishScriptRecoveryRun(record.token);
            deliverSavedScriptStop(record);
        }
        window.onScriptTaskTerminal = deliverScriptTaskTerminal;
        window.registerScriptTerminalCleanup = (token, fn, onReplace) => {
            window._scriptTerminalCleanup = {token, fn, onReplace};
        };

        function finishScriptRecoveryRun(runToken) {
            if (!window._scriptRecoveryRunActive) { return; }
            if (typeof runToken === 'number'
                && (window._scriptRecoveryRunToken || 0) !== runToken) { return; }
            const ownsSelection = scriptRecoverySelectionMatches(window._scriptRecoveryRunSelection);
            window._scriptRecoveryTerminalToken = runToken || (window._scriptRecoveryRunToken || 0);
            window._scriptRecoveryTerminalDelivered = true;
            window._scriptRecoveryRunActive = false;
            const action = window._scriptRetryAction;
            if (action) { action.inFlight = false; }
            const cancelBtn = document.getElementById('btn-cancel-script');
            const pauseBtn = document.getElementById('btn-pause-script');
            const genBtn = document.getElementById('btn-gen-script');
            if (cancelBtn) { cancelBtn.style.display = 'none'; }
            if (pauseBtn) { pauseBtn.style.display = 'none'; }
            window.syncSnapshotButton?.({ running: false });
            if (genBtn && !scriptBatchPoller) { genBtn.disabled = false; }
            if (ownsSelection) {
                const panel = document.getElementById('script-recovery-panel');
                if (panel) { panel.style.display = 'none'; panel.innerHTML = ''; }
            }
            window._scriptRecoveryDetail = null;
            window._scriptRecoveryGeneration = (window._scriptRecoveryGeneration || 0) + 1;
            window._scriptRecoveryPending = false;
            window.refreshScriptRetryToolbar?.();
            refreshScriptRecovery();
        }

        function captureScriptRecoveryOwnership() {
            const generation = (window._scriptRecoveryGeneration || 0) + 1;
            window._scriptRecoveryGeneration = generation;
            window._scriptRecoveryPending = true;
            const context = makeScriptRecoveryStatus(generation, false);
            return {
                generation,
                current: () => scriptRecoveryContextMatches(context) && window._scriptRecoveryGeneration === generation,
                settle: () => { if (window._scriptRecoveryGeneration === generation) { window._scriptRecoveryPending = false; } }
            };
        }

        function captureScriptRetryAdmission() {
            const context = makeScriptRecoveryStatus(window._scriptRecoveryGeneration || 0, false);
            const retryGeneration = (window._scriptRetryGeneration || 0) + 1;
            let action = null;
            let statusAtClaim = null;
            let generationAtClaim = 0;
            let generationClaimAtClaim = 0;
            let submissionToken = window._scriptRecoveryRunToken || 0;
            let submitted = false;
            const current = () => scriptRecoveryContextMatches(context) && !window._scriptRecoveryPending;
            const confirmed = () => {
                const settled = window._scriptRecoveryConfirmed;
                return !!settled && settled.recoverable === true && scriptRecoverySelectionMatches(settled);
            };
            return {
                current,
                confirmed,
                claim: () => {
                    if (!current() || !confirmed() || window._scriptRecoveryRunActive
                        || window._scriptRecoveryRestoring) { return false; }
                    const restoration = window._scriptRecoveryRestorationSelection;
                    if (restoration && !scriptRecoverySelectionMatches(restoration)) { return false; }
                    const active = window._scriptRetryAction;
                    if (active && active.inFlight && scriptRecoverySelectionMatches(active)) { return false; }
                    statusAtClaim = window._scriptRecoveryConfirmed;
                    generationAtClaim = window._scriptRecoveryGeneration || 0;
                    generationClaimAtClaim = window._scriptGenerationClaim || 0;
                    action = makeScriptRecoveryStatus(context.generation, true);
                    action.inFlight = true;
                    window._scriptRetryAction = action;
                    window._scriptRetryGeneration = retryGeneration;
                    window.refreshScriptRetryToolbar?.();
                    return true;
                },
                isLatestRetry: () => (window._scriptRetryGeneration || 0) === retryGeneration,
                selectionCurrent: () => !!action && scriptRecoverySelectionMatches(action),
                statusSuperseded: () => !!statusAtClaim && window._scriptRecoveryConfirmed !== statusAtClaim,
                readSuperseded: () => (window._scriptRecoveryGeneration || 0) !== generationAtClaim,
                claimCurrent: () => (window._scriptGenerationClaim || 0) === generationClaimAtClaim,
                submissionToken: () => submissionToken,
                restored: () => !!window._scriptRecoveryRestorationSettled
                    && (window._scriptRecoveryRestorationGeneration || 0) > generationAtClaim
                    && (window._scriptRecoveryRestorationGeneration || 0) === (window._scriptRecoveryGeneration || 0),
                reclaim: () => !!action && window._scriptRetryAction === action && action.inFlight
                    && scriptRecoverySelectionMatches(action) && !window._scriptRecoveryRunActive
                    && (window._scriptGenerationClaim || 0) === generationClaimAtClaim,
                markSubmitted: () => { submitted = true; },
                wasSubmitted: () => submitted,
                release: () => {
                    if (action) { action.inFlight = false; }
                    window.refreshScriptRetryToolbar?.();
                }
            };
        }

        async function refreshScriptRecovery() {
            const owner = captureScriptRecoveryOwnership();
            const retryBtn = document.getElementById('btn-retry-script');
            const panel = document.getElementById('script-recovery-panel');
            window._scriptRecoveryDetail = null;
            if (retryBtn) { retryBtn.style.display = 'none'; }
            window.refreshScriptRetryToolbar?.();
            if (panel) {
                panel.style.display = '';
                panel.innerHTML = `<div class="card-body small text-muted" role="status" aria-live="polite">${escapeHtml(t('script.recovery.status-checking', 'Checking recovery status…'))}</div>`;
            }
            try {
                const recovery = await readScriptRecoveryStatus(true);
                if (!owner.current()) { return; }
                owner.settle();
                window._scriptRecoveryRestoring = false;
                window._scriptRecoveryRestorationSettled = true;
                window._scriptRecoveryRestorationSelection = null;
                if (window._scriptRecoveryRunActive) { return; }
                const action = getScriptRecoveryAction(recovery);
                window._scriptRecoveryConfirmed = makeScriptRecoveryStatus(owner.generation, action === 'retry');
                window.refreshScriptRetryToolbar?.();
                retryBtn.style.display = action === 'retry' ? 'inline-block' : 'none';
                if (action === 'restart') {
                    renderStartOverRequired(recovery);
                    return;
                }
                if (action === 'retry') {
                    const resumeAtPass = recovery.failed_pass
                        ? t('script.recovery.can-resume-at', 'Generation can resume from its checkpoint at {pass}.', {pass: recovery.failed_pass})
                        : t('script.recovery.can-resume', 'Generation can resume from its checkpoint.');
                    showToast(resumeAtPass, 'warning');
                    renderScriptRecovery(recovery.detail || null);
                } else {
                    renderScriptRecovery(null);
                }
            } catch (e) {
                if (!owner.current()) { return; }
                owner.settle();
                window._scriptRecoveryRestorationSettled = true;
                window._scriptRecoveryRestorationSelection = null;
                if (window._scriptRecoveryRunActive) { return; }
                window._scriptRecoveryConfirmed = makeScriptRecoveryStatus(owner.generation, false);
                window.refreshScriptRetryToolbar?.();
                if (getStartOverRefusalKind(e?.messageKey)) {
                    // A restart refusal is a read answer, not a failed read (#2797).
                    renderStartOverRequired({message_key: e.messageKey, detail: describeApiError(e)});
                    return;
                }
                if (panel) {
                    panel.style.display = '';
                    panel.innerHTML = `<div class="card-body small text-danger" role="status" aria-live="polite">${escapeHtml(getActionErrorMessage(
                        t('script.recovery.status-unreadable', 'Recovery status could not be read'), e,
                        t('script.recovery.status-unreadable-detail', 'This does not mean the run is unrecoverable. Use Check recovery status to read the checkpoint state before starting generation again.')))}</div>
                        <div class="card-body border-top"><button type="button" class="btn btn-sm btn-outline-secondary" onclick="refreshScriptRecovery()">${escapeHtml(t('script.recovery.status-unreadable-check', 'Check recovery status'))}</button></div>`;
                }
                showActionError(t('script.recovery.status-unreadable', 'Recovery status could not be read'), e,
                    t('script.recovery.status-unreadable-recovery', 'Retry stays unavailable until the status is confirmed. Use Check recovery status in the recovery panel before starting generation again.'), 'warning');
            }
        }

        function renderStartOverRequired(recovery) {
            const panel = document.getElementById('script-recovery-panel');
            if (!panel) { return; }
            window._scriptRecoveryDetail = null;
            const kind = getStartOverRefusalKind(recovery.message_key);
            const sourceCut = kind === 'source';
            const setupChanged = kind === 'setup';
            const refused = kind === 'refused';
            const title = sourceCut
                ? t('script.recovery.source-cut-title', 'Saved chunk boundary splits a phrase')
                : setupChanged
                    ? t('script.recovery.setup-changed-title', 'Setup changed since this run started')
                    : refused
                        ? t('script.recovery.refused-title', 'This run cannot resume')
                        : t('script.recovery.cast-changed-title', 'Approved cast changed');
            const explanation = sourceCut
                ? t('safety.generation.recovery_source_cut', 'A saved chunk boundary splits a destination. Use Start over with a chunk size that keeps the phrase together.')
                : setupChanged || refused
                    ? recovery.detail
                    : recovery.detail || t('script.recovery.cast-changed-detail', 'The approved cast changed since this run started, so it cannot resume; start a new run. The saved checkpoint was preserved.');
            const guidance = sourceCut || setupChanged || refused ? '' : t('script.recovery.cast-changed-guidance', 'Your checkpoint, manifest and cast were preserved. Use Start over to generate again with the approved cast.');
            showToast(explanation, 'warning', 12000);
            panel.style.display = '';
            panel.innerHTML = `
                <div role="status" aria-live="polite" aria-atomic="true">
                    <div class="card-header"><strong>${escapeHtml(title)}</strong></div>
                    <div class="card-body">
                        <p style="white-space: pre-line">${escapeHtml(explanation)}</p>
                        ${guidance ? `<p class="small text-muted">${escapeHtml(guidance)}</p>` : ''}
                        <button type="button" class="btn btn-outline-warning" onclick="document.getElementById('btn-gen-script-fresh').click()"><i class="fas fa-undo me-1" aria-hidden="true"></i>${escapeHtml(t('script.recovery.cast-changed-start-over', 'Start over'))}</button>
                    </div>
                </div>`;
        }

        // Failed-request recovery panel (issue #522 s23): where it failed, every
        // attempt with its HTTP status and category, the source, the exact
        // prompt, and the three ways out — resume, paste a segmentation, or
        // narrate the chunk as-is (split only at its quote marks).
        function renderScriptRecovery(detail) {
            const panel = document.getElementById('script-recovery-panel');
            if (!panel) {
                return;
            }
            if (!detail) {
                window._scriptRecoveryDetail = null;
                panel.style.display = 'none';
                panel.innerHTML = '';
                return;
            }
            window._scriptRecoveryDetail = detail;
            const last = detail.last_error || {};
            const lastCause = formatScriptLlmError(last.message_key, last.message_values);
            const lastErrorText = lastCause || last.error;
            const formatFailureCodes = (record, category) => {
                const codes = Array.isArray(record.failure_codes) ? record.failure_codes : [];
                const labels = codes.map(code => {
                    const rules = record.quote_rules && Object.hasOwn(record.quote_rules, code)
                        ? record.quote_rules[code] : null;
                    return Array.isArray(rules) && rules.length ? `${code} (${rules.join(', ')})` : code;
                });
                if (category && !codes.includes(category)) {
                    labels.unshift(category);
                }
                return labels.join(', ');
            };
            const stopMessage = (() => {
                switch (detail.stop_reason) {
                    case 'deterministic_repeat': return t('script.recovery.stop-repeat', 'At temperature zero, another retry would repeat the same request.');
                    case 'retries_exhausted': return t('script.recovery.stop-retries', 'The retry limit was reached.');
                    case 'split_exhausted': return t('script.recovery.stop-split', 'The chunk could not be split further.');
                    case 'token_budget_exhausted': return t('script.recovery.stop-tokens', 'The reply reached the token limit.');
                    case 'reasoning_overflow': return t('script.recovery.stop-reasoning', 'The model ran out of tokens while reasoning.');
                    case 'source_cut': return t('script.recovery.stop-cut', 'A chunk boundary needs review.');
                    case 'recombination_rejected': return t('script.recovery.stop-join', 'The combined parts failed validation.');
                    case 'api_error': return t('script.recovery.stop-api', 'The model request failed.');
                    default: return '';
                }
            })();
            const attemptRows = (detail.attempts || []).map(a => {
                const attemptError = formatScriptLlmError(a.message_key, a.message_values) || a.error || '';
                return `
                <tr>
                    <td>${escapeHtml(String(a.attempt ?? ''))}</td>
                    <td>${escapeHtml(a.outcome || '')}</td>
                    <td>${a.http_status != null ? escapeHtml(String(a.http_status)) : '—'}</td>
                    <td>${escapeHtml(a.error_category || formatFailureCodes(a))}</td>
                    <td>${a.finish_reason ? escapeHtml(a.finish_reason) : ''}${a.completion_tokens != null ? ' · ' + escapeHtml(t('script.recovery.tokens-unit', '{count} tok', {count: a.completion_tokens})) : ''}</td>
                    <td>${a.next_retry_seconds != null ? escapeHtml(t('script.recovery.seconds-unit', '{count} s', {count: a.next_retry_seconds})) : '—'}</td>
                    <td class="text-truncate" style="max-width: 24em;" title="${escapeHtml(attemptError)}">${escapeHtml(attemptError)}</td>
                </tr>`;
            }).join('');
            const profile = detail.retry_profile || {};
            const isAttribute = detail.failed_pass === 'attribute';
            const where = isAttribute
                ? escapeHtml(t('script.recovery.where-batch', 'batch of {entries} entries (script entries {first}–{last})', {entries: (detail.batch_entries || []).length, first: String((detail.batch_indices || [])[0] ?? '?'), last: String((detail.batch_indices || []).slice(-1)[0] ?? '?')}))
                : escapeHtml(t('script.recovery.where-chunk', 'chunk {chunk} of {total}', {chunk: String(detail.failed_chunk), total: String(detail.chunks_total)}));
            const pasteHint = isAttribute
                ? `${t('script.recovery.attribute-hint', 'Speakers JSON, one per batch entry (n as shown). NARRATOR lines stay NARRATOR.')} <code>[{"n":0,"speaker":"NAME"}, …]</code>`
                : `${t('script.recovery.segment-hint', 'Segmentation JSON, every word of the source, in order.')} <code>[{"type":"NARRATOR"|"SPOKEN"${detail.model_system ? '|"SYSTEM"' : ''},"text":"..."}]</code>`;
            const skipLabel = isAttribute ? t('script.recovery.skip-attribute', 'Mark speakers UNKNOWN') : t('script.recovery.skip-segment', 'Narrate as-is');
            panel.style.display = '';
            panel.innerHTML = `
                <div class="card-header"><strong>${t('script.recovery.title', 'Script generation needs your help')}</strong></div>
                <div class="card-body">
                    <p>${t('script.recovery.intro', 'Generation stopped because the model did not return a usable result. Review this section, then retry, use Copy prompt with another model, paste a result for validation, or use the fallback action below.')}</p>
                    ${lastCause ? `<p class="mb-2" data-recovery-cause>${escapeHtml(lastCause)}</p>` : ''}
                    <details class="mb-3">
                        <summary>${t('script.recovery.technical', 'Technical details')}</summary>
                    <strong><i class="fas fa-triangle-exclamation me-1"></i>${escapeHtml(t('script.recovery.stopped-at', 'Generation stopped at {pass} · {where}', {pass: detail.failed_pass || t('script.recovery.pass-segment', 'segment'), where}))}</strong>
                    <span class="small text-muted">${escapeHtml(t('script.recovery.profile-line', '{done} chunks accepted · retries {limit}, backoff {seconds}s ×{multiplier} ±{jitter}%, on exhaustion: {mode}', {done: String(detail.chunks_done), limit: String(profile.api_retry_limit ?? t('script.recovery.default', 'default')), seconds: String(profile.retry_initial_delay_seconds), multiplier: String(profile.retry_multiplier), jitter: Math.round((profile.retry_jitter || 0) * 100), mode: profile.on_api_exhaustion || 'fail'}))}</span>
                    <div class="small mb-2">${escapeHtml(t('script.recovery.last-error', 'Last error: {category}', {category: lastCause || formatFailureCodes(detail, last.category) || detail.reason || t('script.recovery.unknown', 'unknown')}))}${last.http_status != null ? ' ' + escapeHtml(t('script.recovery.http', '(HTTP {status})', {status: String(last.http_status)})) : ''}${!lastCause && lastErrorText ? ` — ${escapeHtml(lastErrorText)}` : ''}${isAttribute && detail.roster ? `<br>${escapeHtml(t('script.recovery.roster', 'Roster: {names}', {names: detail.roster.join(', ')}))}` : ''}</div>
                    ${stopMessage ? `<div class="small mb-2">${escapeHtml(stopMessage)}</div>` : ''}
                    <div class="table-responsive mb-2">
                        <table class="table table-sm small mb-0">
                            <thead><tr><th>#</th><th>${t('script.recovery.col-outcome', 'Outcome')}</th><th>${t('script.recovery.col-http', 'HTTP')}</th><th>${t('script.recovery.col-category', 'Category / codes')}</th><th>${t('script.recovery.col-finish', 'Finish')}</th><th>${t('script.recovery.col-retry', 'Next retry')}</th><th>${t('script.recovery.col-error', 'Error')}</th></tr></thead>
                            <tbody>${attemptRows || `<tr><td colspan="7" class="text-muted">${t('script.recovery.no-attempts', 'No attempt records for this chunk.')}</td></tr>`}</tbody>
                        </table>
                    </div>
                    </details>
                    <div class="row g-2">
                        <div class="col-md-6">
                            <label class="form-label small mb-1">${isAttribute ? t('script.recovery.batch-entries', 'Batch entries') : t('script.recovery.source-chunk', 'Source chunk')}</label>
                            <textarea class="form-control font-monospace" rows="8" readonly style="font-size: 0.8em;">${escapeHtml(detail.source || '')}</textarea>
                        </div>
                        <div class="col-md-6">
                            <label class="form-label small mb-1" for="script-recovery-inject">${pasteHint}</label>
                            <textarea class="form-control font-monospace" id="script-recovery-inject" rows="8" style="font-size: 0.8em;" placeholder='${isAttribute ? '[{"n": 0, "speaker": "NAME"}]' : '[{"type": "SPOKEN", "text": "..."}, {"type": "NARRATOR", "text": "..."}]'}'></textarea>
                        </div>
                    </div>
                    <div id="script-recovery-findings" class="small text-danger mt-2"></div>
                    <div class="d-flex flex-wrap gap-2 mt-2">
                        <button id="script-recovery-retry" class="btn btn-sm btn-primary" onclick="retryScriptGeneration()"${isScriptRetryBusy() ? ' disabled' : ''}><i class="fas fa-rotate-right me-1"></i>${t('script.recovery.retry', 'Retry this chunk')}</button>
                        <button class="btn btn-sm btn-outline-secondary" onclick="onCopyRecoveryPrompt()"><i class="fas fa-copy me-1"></i>${t('script.recovery.copy-prompt', 'Copy prompt')}</button>
                        <button class="btn btn-sm btn-outline-success" onclick="onInjectRecoverySegmentation()"><i class="fas fa-file-import me-1"></i>${t('script.recovery.apply-segmentation', 'Validate & apply segmentation')}</button>
                        <button class="btn btn-sm btn-outline-warning" onclick="onSkipRecoveryChunk()"><i class="fas fa-forward me-1"></i>${skipLabel}</button>
                    </div>
                </div>`;
        }

        async function onCopyRecoveryPrompt() {
            const detail = window._scriptRecoveryDetail;
            if (!detail || !detail.prompt || window._scriptRecoveryPending || window._scriptRecoveryRunActive) {
                return;
            }
            const text = `SYSTEM:\n${detail.prompt.system}\n\nUSER:\n${detail.prompt.user}`;
            await copyToClipboard(text, t('core.copy.subject-prompt', 'Prompt'));
        }

        function renderRecoveryFindings(detail) {
            const el = document.getElementById('script-recovery-findings');
            if (!el) {
                return;
            }
            if (!detail) {
                el.innerHTML = '';
                return;
            }
            const findings = (detail.findings || []).map(f => `<li>${escapeHtml(f.message || f.code || JSON.stringify(f))}${f.entry_number ? ` ${escapeHtml(t('script.recovery.entry-number', '(entry {number})', {number: String(f.entry_number)}))}` : ''}</li>`).join('');
            el.innerHTML = `<div>${escapeHtml(detail.message || t('script.recovery.rejected', 'Rejected.'))}</div>${findings ? `<ul class="mb-0">${findings}</ul>` : ''}`;
        }

        async function onInjectRecoverySegmentation() {
            const detail = window._scriptRecoveryDetail;
            const book = currentBookFilename;
            const generation = window._scriptRecoveryGeneration || 0;
            const box = document.getElementById('script-recovery-inject');
            if (!box || !isScriptRecoveryDetailCurrent(detail, book, generation)) {
                return;
            }
            let entries;
            try {
                entries = JSON.parse(box.value);
            } catch (e) {
                renderRecoveryFindings({ message: t('script.recovery.not-json', 'Not valid JSON: {message}', {message: e.message}) });
                return;
            }
            if (!Array.isArray(entries)) {
                renderRecoveryFindings({ message: t('script.recovery.expected-array', 'Expected a JSON array of entries, each with a type and a text.') });
                return;
            }
            try {
                const result = await API.post('/api/generate_script/inject', { chunk: detail.failed_chunk, entries });
                if (!isScriptRecoveryDetailCurrent(detail, book, generation)) { return; }
                renderRecoveryFindings(null);
                showToast(t('script.recovery.accepted', 'Accepted ({resolution}). Resume to continue.', {resolution: result.resolution}), 'success');
                await refreshScriptRecovery();
            } catch (e) {
                if (!isScriptRecoveryDetailCurrent(detail, book, generation)) { return; }
                renderRecoveryFindings(e.detail && typeof e.detail === 'object' ? e.detail : { message: describeApiError(e) });
            }
        }

        async function onSkipRecoveryChunk() {
            const detail = window._scriptRecoveryDetail;
            const book = currentBookFilename;
            const generation = window._scriptRecoveryGeneration || 0;
            if (!isScriptRecoveryDetailCurrent(detail, book, generation)) {
                return;
            }
            const question = detail.failed_pass === 'attribute'
                ? t('script.recovery.skip-question-attribute', 'Label every spoken line in this batch UNKNOWN and continue? You can fix speakers in the Editor afterwards.')
                : t('script.recovery.skip-question-segment', 'Put chunk {chunk} into the script split only at its quote marks (no speaker attribution beyond NARRATOR/SPOKEN)? Nothing is dropped.', {chunk: detail.failed_chunk});
            const chunk = detail.failed_chunk;
            const pass = detail.failed_pass;
            if (!await showConfirm(question, {title: t('script.recovery.fallback-title', 'Continue with fallback script?'), actionLabel: t('script.recovery.fallback-action', 'Use fallback'), danger: false})) { return; }
            if (!isScriptRecoveryDetailCurrent(detail, book, generation)
                || detail.failed_chunk !== chunk || detail.failed_pass !== pass) {
                showToast(t('safety.script.recovery_changed_review', 'The book or recovery section changed. Review the latest recovery details before continuing.'), 'warning'); return;
            }
            try {
                const result = await API.post('/api/generate_script/skip', { chunk });
                if (!isScriptRecoveryDetailCurrent(detail, book, generation)) { return; }
                showToast(t('script.recovery.accepted', 'Accepted ({resolution}). Resume to continue.', {resolution: result.resolution}), 'success');
                await refreshScriptRecovery();
            } catch (e) {
                if (!isScriptRecoveryDetailCurrent(detail, book, generation)) { return; }
                renderRecoveryFindings(e.detail && typeof e.detail === 'object' ? e.detail : { message: describeApiError(e) });
            }
        }

        window.retryScriptGeneration = async () => {
            const admission = captureScriptRetryAdmission();
            if (!admission.current() || !admission.claim()) { return; }
            const retryBtn = document.getElementById('btn-retry-script');
            retryBtn.disabled = true;
            try {
                const recovery = await readScriptRecoveryStatus();
                if ((!admission.current() && !admission.restored()) || !admission.confirmed()
                    || !admission.isLatestRetry() || !admission.reclaim()
                    || !admission.claimCurrent()) { return; }
                if (getScriptRecoveryAction(recovery) !== 'retry') {
                    showToast(t('script.recovery.retry-withheld', 'Recovery is no longer confirmed. Check recovery status before resuming.'), 'warning');
                    refreshScriptRecovery();
                    return;
                }
                const payload = {};
                if (recovery.legacy_confirmation) {
                    const confirmed = await showConfirm(
                        formatUiSafetyText('safety.script.legacy_checkpoint', 'This older checkpoint does not record which book it belongs to. Resume only if you recognize it as progress for the currently selected book. The source and generation settings must still match.'),
                        {title: t('safety.script.legacy_checkpoint.title', 'Confirm older checkpoint'), actionLabel: t('script.recovery.resume-checkpoint', 'Resume this checkpoint')});
                    if (!confirmed) { return; }
                    if ((!admission.current() && !admission.restored()) || !admission.confirmed()
                    || !admission.isLatestRetry() || !admission.reclaim()
                    || !admission.claimCurrent()) { return; }
                    payload.legacy_checkpoint_token = recovery.legacy_confirmation.checkpoint_token;
                    payload.legacy_book_token = recovery.legacy_confirmation.book_token;
                }
                if ((!admission.current() && !admission.restored()) || !admission.confirmed()
                    || !admission.isLatestRetry() || !admission.reclaim()
                    || !admission.claimCurrent()) { return; }
                admission.markSubmitted();
                const result = await API.post('/api/generate_script/retry', payload);
                const acceptedNow = window._scriptRecoveryAcceptedRun || 0;
                if (acceptedNow && acceptedNow !== admission.submissionToken()
                    && !window.isScriptRunDelivered(acceptedNow)) { return; }
                const runToken = window.reserveScriptRecoveryRun('retry', !admission.selectionCurrent());
                const selectionCurrent = admission.selectionCurrent();
                if (window.confirmScriptRecoveryRun(runToken, 'retry', !selectionCurrent, result?.task_claim_id)) {
                    if (selectionCurrent) { retryBtn.style.display = 'none'; }
                    pollScriptLogs('script', null, runToken);
                }
            } catch (e) {
                if (!admission.selectionCurrent() || !admission.isLatestRetry() || !admission.claimCurrent()) { return; }
                if (!admission.wasSubmitted()
                    && (admission.statusSuperseded() || admission.readSuperseded())) { return; }
                showActionError(t('script.recovery.resume-failed', 'Script resume was not confirmed'), e, t('script.recovery.resume-recovery', 'Check the Script task state, recovery panel and Test Connection in Setup before resuming again.'), 'warning');
                refreshScriptRecovery();
            } finally {
                admission.release();
            }
        };

        // --- Script Batch Mode ---
        let scriptBatchQueue = [];
        let scriptBatchUploads = [];
        let scriptBatchPoller = null;

        // Checkboxes instead of a native <select multiple> - selecting a
        // subset of a multi-select normally requires ctrl/shift-click, which
        // doesn't work over a remote-desktop session with no modifier keys.
        // Reuses _renderScriptCheckboxList (also used by the review-batch and
        // cast-bulk pickers) via its keyField/renderLabel/onchange/emptyMessage
        // options instead of a parallel duplicate implementation.
        function renderScriptBatchUploads() {
            _renderScriptCheckboxList(scriptBatchUploads, {
                containerId: 'script-existing-uploads',
                checkClass: 'script-batch-upload-check',
                idPrefix: 'script-batch-upload-',
                keyField: 'filename',
                onchange: 'onScriptBatchFilesChange()',
                emptyMessage: t('script.batch.no-uploads', 'No existing uploads found.'),
                renderLabel: (item) => `${escapeHtml(item.filename)} (${Math.ceil(item.size / 1024)} KB)`,
            });
        }

        window.toggleScriptBatchMode = () => {
            const isBatch = document.getElementById('script-batch-mode').checked;
            document.getElementById('script-single-area').style.display = isBatch ? 'none' : 'block';
            document.getElementById('script-batch-area').style.display  = isBatch ? 'block' : 'none';
            document.getElementById('script-batch-status-msg').style.display = isBatch ? '' : 'none';
            renderBookPreflightVisibility();
        };

        window.onScriptBatchFilesChange = () => {
            const files = document.getElementById('script-batch-files').files;
            const existing = [...document.querySelectorAll('.script-batch-upload-check:checked')];
            const tbody = document.getElementById('script-batch-queue-body');
            const narratorDrafts = new Map(scriptBatchQueue.map((item, index) => [
                item.file || item.storedFilename,
                document.getElementById(`script-batch-narrator-${index}`)?.value || ''
            ]));
            tbody.innerHTML = '';
            scriptBatchQueue = [];
            document.getElementById('script-batch-selected-count').textContent =
                t('script.batch.selected-count', '{count} selected', {count: files.length + existing.length});

            if (!files.length && !existing.length) {
                document.getElementById('script-batch-queue-container').style.display = 'none';
                return;
            }
            document.getElementById('script-batch-queue-container').style.display = 'block';

            [...files].forEach((file, i) => {
                const row = document.createElement('tr');
                row.innerHTML = `
                    <td title="${escapeHtml(file.name)}" style="max-width:350px;overflow-wrap:anywhere;white-space:normal;">${escapeHtml(file.name)}</td>
                    <td><input class="form-control form-control-sm" id="script-batch-narrator-${i}" maxlength="100" placeholder="${escapeHtml(t('script.batch.narrator-placeholder', 'Exact character name'))}"></td>
                    <td id="script-batch-status-${i}"><span class="badge bg-secondary">${t('core.task-status.pending', 'pending')}</span></td>
                `;
                tbody.appendChild(row);
                document.getElementById(`script-batch-narrator-${i}`).value = narratorDrafts.get(file) || '';
                scriptBatchQueue.push({ file });
            });
            existing.forEach((checkbox) => {
                const i = scriptBatchQueue.length;
                const row = document.createElement('tr');
                row.innerHTML = `
                    <td title="${escapeHtml(checkbox.dataset.name)}" style="max-width:350px;overflow-wrap:anywhere;white-space:normal;">${escapeHtml(checkbox.dataset.name)} <span class="text-muted">${t('script.batch.existing', '(existing)')}</span></td>
                    <td><input class="form-control form-control-sm" id="script-batch-narrator-${i}" maxlength="100" placeholder="${escapeHtml(t('script.batch.narrator-placeholder', 'Exact character name'))}"></td>
                    <td id="script-batch-status-${i}"><span class="badge bg-secondary">${t('core.task-status.pending', 'pending')}</span></td>
                `;
                tbody.appendChild(row);
                document.getElementById(`script-batch-narrator-${i}`).value = narratorDrafts.get(checkbox.dataset.name) || '';
                scriptBatchQueue.push({ storedFilename: checkbox.dataset.name });
            });
        };

        window.scriptBatchSelectAll = (on) => _selectAllCheckboxes(
            'script-batch-upload-check', on, onScriptBatchFilesChange);

        window.scriptBatchSort = (mode) => {
            // `name` is only needed transiently for _sortScriptList's
            // comparator (it ignores the upload extension and duplicate
            // suffix when finding a book's volume number - "Volume
            // 10_3.txt" is volume 10) - dropped again before persisting
            // back into scriptBatchUploads since nothing else reads it.
            const sortable = scriptBatchUploads.map(item => ({
                name: item.filename.replace(/\.[^.]+$/, '').replace(/_\d+$/, ''),
                filename: item.filename,
                size: item.size,
            }));
            _sortScriptList(sortable, mode);
            scriptBatchUploads = sortable.map(({ filename, size }) => ({ filename, size }));
            renderScriptBatchUploads();
            onScriptBatchFilesChange();
        };

        let scriptBatchStartOperation = null;
        window.cancelBatchScript = () => {
            if (scriptBatchStartOperation && !['started', 'unconfirmed'].includes(scriptBatchStartOperation.phase)) {
                scriptBatchStartOperation.cancelled = true;
                document.getElementById('script-batch-status-msg').innerHTML =
                    `<span class="text-muted">${t('script.batch.cancelling-prep', 'Cancelling batch preparation…')}</span>`;
                return;
            }
            return requestScriptCancellation('batch_script', '/api/generate_script/batch/cancel',
                'btn-cancel-batch-script', 'btn-pause-batch-script', t('script.cancel.task-batch-script', 'batch script generation'));
        };

        window.pauseResumeBatchScript = _batchPauseResume;


        async function _startBatchScript() {
            if (scriptBatchStartOperation) { return; }
            if (!scriptBatchQueue.length) { showToast(t('script.batch.no-files', 'No files selected'), 'warning'); return; }
            if (!(await ensureScriptStartConfirmed(t('core.remote.task.batch-script', 'this batch script generation')))) { return; }
            if (scriptBatchStartOperation) { return; }
            const queue = scriptBatchQueue;
            const narratorValues = queue.map((_, index) => document.getElementById(`script-batch-narrator-${index}`).value);
            const collisionPolicy = document.getElementById('script-collision-policy').value;
            const operation = { cancelled: false, phase: 'preparing' };
            const isCurrentQueue = () => !operation.cancelled && scriptBatchQueue === queue
                && collisionPolicy === document.getElementById('script-collision-policy').value
                && queue.every((_, index) => narratorValues[index] === document.getElementById(`script-batch-narrator-${index}`)?.value);
            const ensureCurrentQueue = () => {
                if (!isCurrentQueue() && !operation.cancelled) {
                    operation.cancelled = true;
                    showToast(t('safety.script.batch_selection_changed', 'The batch selection changed during preparation. Check the queue and start again.'), 'warning');
                }
                return !operation.cancelled;
            };
            scriptBatchStartOperation = operation;
            let started = false;
            let startUnconfirmed = false;

            const btn = document.getElementById('btn-gen-script');
            const pauseBtn = document.getElementById('btn-pause-batch-script');
            const statusMsg = document.getElementById('script-batch-status-msg');
            btn.disabled = true;
            pauseBtn.style.display = 'none';
            _resetPauseBtn('btn-pause-batch-script');
            document.getElementById('btn-cancel-batch-script').style.display = 'inline-block';
            statusMsg.innerHTML = `<span class="text-info"><i class="fas fa-spinner fa-spin me-1"></i>${t('script.batch.uploading', 'Uploading files…')}</span>`;
            statusMsg.style.display = '';

            const logEl = document.getElementById('script-logs');
            logEl.innerHTML = '';

            try {
                // Upload files in parallel; map preserves queue order for `tasks`.
                const tasks = await Promise.all(queue.map(async (item, index) => {
                    const firstPersonNarrator =
                        document.getElementById(`script-batch-narrator-${index}`).value.trim() || null;
                    if (item.storedFilename) {
                        return {
                            filename: item.storedFilename,
                            first_person_narrator: firstPersonNarrator,
                        };
                    }
                    const res = await API.upload(item.file, {selectActive: false});
                    // Use stored_filename if provided (handles epub→txt), otherwise fall back
                    return {
                        filename: res.stored_filename || res.filename,
                        first_person_narrator: firstPersonNarrator,
                    };
                }));
                if (!ensureCurrentQueue()) { return; }

                const batchRequest = {
                    tasks, collision_policy: collisionPolicy,
                    strip_front_matter: _isStripFrontMatterChecked(),
                    ...(_isLiteralSourcePreservingChecked() ? {literal_source_preserving: true} : {}),
                    build_cast_lists: document.getElementById('script-batch-build-cast-lists').checked
                };
                const preflight = await API.post('/api/generate_script/batch/preflight', batchRequest);
                if (!ensureCurrentQueue()) { return; }
                const scripts = [...new Set(preflight.books.flatMap(book => book.scripts))];
                const fallback = preflight.fallback_reason
                    ? '\n' + t('script.batch.safety-adjustment', 'Safety adjustment: {reason}', {reason: preflight.fallback_reason}) : '';
                const overCeiling = preflight.books.filter(book => book.exceeds_output_ceiling);
                if (overCeiling.length) {
                    const suggested = Math.min(...overCeiling.map(book => book.suggested_chunk_size));
                    showToast(t('script.batch.over-ceiling', '"Step 1: text per request" ({size} characters) is more than this model can write back in one reply ({books}). Set it to {suggested} or below in Setup, or raise the profile Output ceiling / Baseline Response Tokens.', {size: preflight.chunk_size, books: overCeiling.map(book => book.filename).join(', '), suggested}), 'error');
                    statusMsg.innerHTML = `<span class="text-danger">${t('script.batch.over-ceiling-status', 'Not started: the text-per-request setting is more than this model can write back in one reply.')}</span>`;
                    btn.disabled = false;
                    pauseBtn.style.display = 'none';
                    document.getElementById('btn-cancel-batch-script').style.display = 'none';
                    return;
                }
                const preflightHeading = preflight.book_count === 1
                    ? t('script.batch.preflight-heading.one', 'Batch preflight ({count} book):', {count: preflight.book_count})
                    : t('script.batch.preflight-heading.many', 'Batch preflight ({count} books):', {count: preflight.book_count});
                const approved = await showConfirm(
                    preflightHeading + '\n' +
                    t('script.batch.preflight-concurrency', 'Concurrency: {workers} (LM Studio loaded for {loaded})', {workers: preflight.workers, loaded: preflight.loaded_parallel}) + '\n' +
                    t('script.batch.preflight-context', 'Context per worker: {tokens} tokens', {tokens: preflight.per_slot_context.toLocaleString()}) + '\n' +
                    t('script.batch.preflight-largest', 'Largest predicted request: {tokens} tokens', {tokens: preflight.worst_request_tokens.toLocaleString()}) + '\n' +
                    t('script.batch.preflight-scripts', 'Writing systems detected: {systems}', {systems: scripts.join(', ') || t('script.batch.preflight-none', 'none')}) + fallback + '\n\n' +
                    t('script.batch.preflight-start', 'Start generation?'),
                    {title: t('script.batch.start-title', 'Start batch generation?'), actionLabel: t('script.batch.start-action', 'Start generation'), danger: false});
                if (!ensureCurrentQueue()) { return; }
                if (!approved) {
                    statusMsg.innerHTML = `<span class="text-muted">${t('script.batch.cancelled-after-preflight', 'Batch cancelled after preflight.')}</span>`;
                    btn.disabled = false;
                    pauseBtn.style.display = 'none';
                    document.getElementById('btn-cancel-batch-script').style.display = 'none';
                    return;
                }

                statusMsg.innerHTML = `<span class="text-info"><i class="fas fa-spinner fa-spin me-1"></i>${t('script.batch.processing', 'Processing…')}</span>`;
                operation.phase = 'starting';
                await API.post('/api/generate_script/batch/start', batchRequest);
                started = true;
                operation.phase = 'started';
                pauseBtn.style.display = 'inline-block';
                _pollScriptBatchLogs();
                if (operation.cancelled) { await cancelBatchScript(); }
            } catch (e) {
                if (operation.phase === 'starting') {
                    const refused = Number.isInteger(e.status) && e.status >= 400 && e.status < 500 && e.status !== 408;
                    operation.phase = refused ? 'refused' : 'unconfirmed';
                    statusMsg.innerHTML = refused
                        ? `<span class="text-danger">${t('script.batch.start-refused', 'Batch start was refused. Review the error before trying again.')}</span>`
                        : `<span class="text-warning">${t('safety.script.batch_start_unconfirmed', 'Batch start is unconfirmed. Checking task activity; generation may have started.')}</span>`;
                    showActionError(t('script.batch.start-unconfirmed', 'Batch start was not confirmed'), e, t('script.batch.start-recovery', 'Check the batch task activity before starting another batch; work may still be running.'));
                    if (!refused) {
                        startUnconfirmed = true;
                        _pollScriptBatchLogs();
                        if (operation.cancelled) { await cancelBatchScript(); }
                    }
                } else if (!operation.cancelled) {
                    statusMsg.innerHTML = `<span class="text-danger">${t('script.batch.prep-failed', 'Batch preparation failed before generation started. Review the error and try again.')}</span>`;
                    showActionError(t('script.batch.start-failed', 'Failed to start batch'), e, t('script.batch.start-failed-recovery', 'Check the batch task state, selected books and Test Connection in Setup before starting another batch.'));
                }
            } finally {
                if (scriptBatchStartOperation === operation) { scriptBatchStartOperation = null; }
                if (!started && !startUnconfirmed) {
                    btn.disabled = false;
                    pauseBtn.style.display = 'none';
                    document.getElementById('btn-cancel-batch-script').style.display = 'none';
                    if (operation.cancelled && operation.phase === 'preparing') {
                        statusMsg.innerHTML = `<span class="text-muted">${t('script.batch.cancelled-before-start', 'Batch cancelled before generation started.')}</span>`;
                    }
                }
            }
        }

        loadExistingScriptUploads();

        function _pollScriptBatchLogs() {
            const logEl = document.getElementById('script-logs');
            const renderLogs = createTaskLogRenderer(logEl);
            // scriptBatchPoller is read elsewhere (pollLogs('script', ...)'s
            // onDone callbacks) to decide whether the single-script Generate
            // button should re-enable - it's a plain "is batch_script
            // currently polling" flag, not the timer id; the actual poll
            // loop is owned by _startPolling.
            scriptBatchPoller = true;

            _startPolling('batch_script', () => API.get('/api/status/batch_script', {timeoutMs: 10000}), {
                doneCheck: state => !state.running,
                onTick: state => {
                    renderLogs(state);

                    syncPauseButton('batch_script', state);
                    // manual transport: a batch (its cast lists included) waits on
                    // the user too; pollLogs does this for the single-book tasks
                    renderManualRequest(state, 'batch_script');
                    if (state.tasks) {
                        state.tasks.forEach((taskStatus, i) => {
                            const el = document.getElementById(`script-batch-status-${i}`);
                            if (!el) { return; }
                            const colours = { pending: 'secondary', running: 'primary', done: 'success', skipped: 'secondary', failed: 'danger', cancelled: 'warning' };
                            el.innerHTML = `<span class="badge bg-${colours[taskStatus.status] || 'secondary'}">${escapeHtml(taskStatusLabel(taskStatus.status))}</span>`;
                        });
                    }
                },
                onDone: (state) => {
                    scriptBatchPoller = null;
                    clearScriptCancellation('batch_script');
                    renderManualRequest({ running: false }, 'batch_script');
                    _showTaskRecoveryPanel('script-batch-recovery-panel', 'batch_script', state,
                        t('script.batch.recovery-hint', 'Inspect the log. If a failed book has a validated checkpoint, resume it from there.'));
                    notifyJobDone('batch_script', '', 'finished', state);
                    document.getElementById('btn-gen-script').disabled = false;
                    document.getElementById('btn-pause-batch-script').style.display = 'none';
                    document.getElementById('btn-cancel-batch-script').style.display = 'none';
                    const tasks = state.tasks || [];
                    const done = tasks.filter(task => task.status === 'done').length;
                    const failed = tasks.filter(task => task.status === 'failed').length;
                    const cancelled = tasks.filter(task => task.status === 'cancelled').length;
                    // A collision skip never attempted the book, so count it separately.
                    const skipped = tasks.filter(task => task.status === 'skipped').length;
                    const tone = failed ? 'text-warning' : 'text-muted';
                    const summary = failed
                        ? t('script.batch.finished', 'Batch finished — {done} completed, {skipped} skipped, {failed} failed, {cancelled} cancelled. Failed books may have validated checkpoints.', {done, skipped, failed, cancelled})
                        : t('script.batch.finished-clean', 'Batch finished — {done} completed, {skipped} skipped, {failed} failed, {cancelled} cancelled.', {done, skipped, failed, cancelled});
                    document.getElementById('script-batch-status-msg').innerHTML =
                        `<span class="${tone}">${escapeHtml(summary)}</span>`;
                    loadSavedScripts();
                }
            });
        }

        // --- Single review (with pause/cancel + character-name merging) ---
        function _isReviewDedupeChecked() {
            const cb = document.getElementById('review-dedupe-speakers');
            return cb ? cb.checked : true;
        }
        function _isReviewForceChecked() {
            const cb = document.getElementById('review-force-rerun');
            return cb ? cb.checked : false;
        }
        function _isLiteralSourcePreservingChecked() {
            const cb = document.getElementById('script-literal-source-preserving');
            return cb ? cb.checked : false;
        }
        function _isStripFrontMatterChecked() {
            const cb = document.getElementById('script-strip-front-matter');
            return cb ? cb.checked : true;
        }
        let reviewRestartSnapshot = null;
        let reviewRestartRequest = 0;

        function getReviewRestartNames() {
            return document.getElementById('review-batch-mode')?.checked
                ? Array.from(document.querySelectorAll('.review-batch-check:checked')).map(field => field.dataset.name)
                : ['(active script)'];
        }

        function syncReviewRestartButtons() {
            const batch = !!document.getElementById('review-batch-mode')?.checked;
            const names = getReviewRestartNames();
            const available = (reviewRestartSnapshot?.checkpoints || []).some(row => names.includes(row.book));
            for (const [id, batchButton, startId] of [
                ['btn-review-fresh', false, 'btn-review-script'],
                ['btn-review-contextual-fresh', false, 'btn-review-script-contextual'],
                ['btn-review-batch-fresh', true, 'btn-review-batch-start']
            ]) {
                const button = document.getElementById(id);
                const startButton = document.getElementById(startId);
                if (!button || !startButton) { continue; }
                button.disabled = startButton.disabled;
                button.style.display = available && batch === batchButton && !button.disabled ? '' : 'none';
            }
        }

        async function refreshReviewRestart() {
            const request = ++reviewRestartRequest;
            const book = currentBookFilename;
            reviewRestartSnapshot = null;
            syncReviewRestartButtons();
            try {
                const snapshot = await API.get('/api/review/checkpoints');
                if (request !== reviewRestartRequest || book !== currentBookFilename) { return; }
                reviewRestartSnapshot = snapshot;
                syncReviewRestartButtons();
            } catch (error) {
                if (request !== reviewRestartRequest || book !== currentBookFilename) { return; }
                showActionError(t('script.review.progress-failed', 'Could not check saved review progress'), error,
                    t('script.review.progress-recovery', 'Reopen the Script tab after checking the app connection.'));
            }
        }

        async function confirmReviewRestart() {
            const book = currentBookFilename;
            const batch = document.getElementById('review-batch-mode')?.checked;
            const names = JSON.stringify(getReviewRestartNames());
            const isCurrent = () => book === currentBookFilename
                && batch === document.getElementById('review-batch-mode')?.checked
                && names === JSON.stringify(getReviewRestartNames());
            await refreshReviewRestart();
            if (!isCurrent()) { throw new Error(t('script.review.restart-changed', 'The book or selection changed. Review it before starting over.')); }
            const snapshot = reviewRestartSnapshot;
            if (!snapshot?.book_token || !snapshot.checkpoints.some(row => getReviewRestartNames().includes(row.book))) { return null; }
            const question = t('script.review.restart-confirm', 'Discard the saved review progress for the selected script(s) and start again from batch 1? The current script, source and all accepted corrections and user edits are kept.');
            if (!await showConfirm(question, {title: t('script.review.restart-title', 'Discard review progress?'),
                actionLabel: t('script.review.start-over', 'Start over'), danger: true})) { return null; }
            if (!isCurrent()) { throw new Error(t('script.review.restart-changed', 'The book or selection changed. Review it before starting over.')); }
            return {start_over: true, book_token: snapshot.book_token};
        }

        function _showReviewControls(show) {
            document.getElementById('btn-pause-review').style.display = show ? 'inline-block' : 'none';
            document.getElementById('btn-cancel-review').style.display = show ? 'inline-block' : 'none';
            if (show) { _resetPauseBtn('btn-pause-review'); }
        }
        function _disableReviewButtons(disabled) {
            document.getElementById('btn-review-script').disabled = disabled;
            document.getElementById('btn-review-script-contextual').disabled = disabled;
            syncReviewRestartButtons();
        }
        function _onReviewDone(status) {
            _showReviewControls(false);
            _disableReviewButtons(false);
            refreshReviewRestart();
            const panel = document.getElementById('review-recovery-panel');
            const logs = status?.logs || [];
            const failed = isTaskFailed(status);
            const failureMessage = (typeof status?.failure_message === 'string' ? status.failure_message : '').trim();
            if (failed && status?.failure_kind === 'resume_misaligned') {
                for (const id of ['btn-review-fresh', 'btn-review-contextual-fresh']) {
                    const fresh = document.getElementById(id);
                    if (fresh) { fresh.style.display = ''; }
                }
            }
            if (panel) {
                panel.style.display = failed ? '' : 'none';
                if (failed) {
                    const last = failureMessage || logs.filter(Boolean).slice(-1)[0] || t('script.review.unknown-error', 'Unknown review error');
                    panel.innerHTML = `${escapeHtml(t('script.review.stopped', 'Review stopped with an error: {log}.', {log: last}))} ` +
                        `<a href="/api/logs/review?download=true" target="_blank" rel="noopener">${t('script.review.download-log', 'Download full log.')}</a> ` +
                        t('script.review.inspect-log', 'Inspect the log, correct the source or profile, and retry.');
                }
            }
        }

        async function startReview(startOver = false) {
            try {
                const restart = startOver ? await confirmReviewRestart() : {};
                if (!restart || !(await confirmIfRemote(t('core.remote.task.review', 'this review'), true))) { return; }
                _disableReviewButtons(true);
                _showReviewControls(true);
                await API.post('/api/review_script', { dedupe_speakers: _isReviewDedupeChecked(), force_review: _isReviewForceChecked(), ...restart });
                pollScriptLogs('review', _onReviewDone);
            } catch (e) {
                _onReviewDone({status: 'failed', logs: [describeApiError(e)]});
                showActionError(t('script.review.start-failed', 'Failed to start review'), e, t('script.review.start-recovery', 'Check the current review task state and Test Connection in Setup before starting another review.'));
            }
        }
        document.getElementById('btn-review-script').addEventListener('click', () => startReview());
        document.getElementById('btn-review-fresh').addEventListener('click', () => startReview(true));

        // The toggle and the per-mode values persist the way this SPA remembers
        // other review controls: in localStorage, behind try so a storage-blocked
        // browser still gets a working toggle (test_ui_review_fixes enforces this).
        const REVIEW_CONTEXT_STORAGE_KEY = 'alexandria.review-context';
        // One authority for each mode's limit/default; the single-book field,
        // the correction toast and the Python routes must all agree on these.
        const REVIEW_CONTEXT_MODES = {
            entries: {limit: 100, default: 4},
            chars: {limit: 1000000, default: 2000}
        };
        function getReviewContextPreference() {
            let stored = null;
            try { stored = JSON.parse(localStorage.getItem(REVIEW_CONTEXT_STORAGE_KEY) || '{}'); } catch (error) { /* storage blocked or corrupt */ }
            if (stored && typeof stored === 'object') { return stored; }
            return {};
        }
        function saveReviewContextPreference(preference) {
            try { localStorage.setItem(REVIEW_CONTEXT_STORAGE_KEY, JSON.stringify(preference)); } catch (error) { /* storage blocked */ }
        }
        function getReviewContextMode() {
            const mode = getReviewContextPreference().mode;
            return mode === 'chars' ? 'chars' : 'entries';
        }
        function getReviewContextValue(mode) {
            const stored = getReviewContextPreference();
            const fallback = REVIEW_CONTEXT_MODES[mode].default;
            const raw = mode === 'chars' ? stored.chars : stored.entries;
            const parsed = parseInt(raw, 10);
            return Number.isFinite(parsed) ? parsed : fallback;
        }
        function renderReviewContextModeButton() {
            const button = document.getElementById('btn-review-context-mode');
            const field = document.getElementById('review-context-window');
            const mode = getReviewContextMode();
            const limit = REVIEW_CONTEXT_MODES[mode].limit;
            if (field) {
                field.max = String(limit);
                field.value = String(getReviewContextValue(mode));
            }
            const label = document.getElementById('review-contextual-label');
            if (label) {
                if (mode === 'chars') {
                    label.textContent = t('script.review.contextual.chars', 'Contextual Review (+/- N characters)');
                } else {
                    label.textContent = t('script.review.contextual.entries', 'Contextual Review (+/- N entries)');
                }
            }
            if (!button) { return; }
            button.setAttribute('aria-pressed', mode === 'chars' ? 'true' : 'false');
            if (mode === 'chars') {
                button.textContent = t('script.review.context-mode.chars', 'Characters');
                button.setAttribute('aria-label', t('script.review.context-mode.aria.chars',
                    'Context measured in characters. Activate to switch to entries.'));
            } else {
                button.textContent = t('script.review.context-mode.entries', 'Entries');
                button.setAttribute('aria-label', t('script.review.context-mode.aria.entries',
                    'Context measured in entries. Activate to switch to characters.'));
            }
        }
        function toggleReviewContextMode() {
            const mode = getReviewContextMode();
            const next = mode === 'chars' ? 'entries' : 'chars';
            const preference = getReviewContextPreference();
            const field = document.getElementById('review-context-window');
            if (field) {
                const parsed = parseInt(field.value, 10);
                if (Number.isFinite(parsed)) { preference[mode] = parsed; }
            }
            preference.mode = next;
            saveReviewContextPreference(preference);
            renderReviewContextModeButton();
        }

        function applyReviewContextWindow(field, minimum, defaultValue, mode) {
            const singleBook = mode === undefined;
            const contextMode = mode || getReviewContextMode();
            const limit = REVIEW_CONTEXT_MODES[contextMode].limit;
            const rawWindow = parseInt(field.value, 10);
            const windowSize = Number.isFinite(rawWindow) ? Math.max(minimum, Math.min(rawWindow, limit)) : defaultValue;
            const corrected = !Number.isFinite(rawWindow) || Number(field.value) !== windowSize;
            field.value = String(windowSize);
            if (singleBook) {
                const preference = getReviewContextPreference();
                if (contextMode === 'chars') { preference.chars = windowSize; } else { preference.entries = windowSize; }
                saveReviewContextPreference(preference);
            }
            if (corrected) { showToast(t('script.review.context-corrected', 'Context Window must be {minimum}–{maximum}; using {size}', {minimum, maximum: limit, size: windowSize}), 'warning'); }
            return windowSize;
        }

        async function startContextualReview(startOver = false) {
            try {
                const restart = startOver ? await confirmReviewRestart() : {};
                if (!restart) { return; }
                if (!(await confirmIfRemote(t('core.remote.task.contextual-review', 'this contextual review'), true))) { return; }
                const contextField = document.getElementById('review-context-window');
                const windowSize = applyReviewContextWindow(contextField, 1, getReviewContextValue(getReviewContextMode()));
                const contextMode = getReviewContextMode();
                _disableReviewButtons(true);
                _showReviewControls(true);
                const result = await API.post('/api/review_script_contextual', { window_size: windowSize, context_mode: contextMode, dedupe_speakers: _isReviewDedupeChecked(), force_review: _isReviewForceChecked(), ...restart });
                const estimateEl = document.getElementById('review-context-estimate');
                if (estimateEl) {
                    estimateEl.innerText = result.estimated_calls
                        ? t('script.review.estimate', 'Estimated LLM calls: ~{calls} for {entries} entries with batches of {size}.', {calls: result.estimated_calls, entries: result.total_entries, size: result.batch_size})
                        : t('script.review.contextual-started', 'Contextual review started.');
                }
                pollScriptLogs('review', _onReviewDone);
            } catch (e) {
                _onReviewDone({status: 'failed', logs: [describeApiError(e)]});
                showActionError(t('script.review.contextual-failed', 'Failed to start contextual review'), e, t('script.review.contextual-recovery', 'Check the review task state, context window and Test Connection in Setup before starting another review.'));
            }
        }
        document.getElementById('btn-review-script-contextual').addEventListener('click', () => startContextualReview());
        document.getElementById('btn-review-contextual-fresh').addEventListener('click', () => startContextualReview(true));
        document.getElementById('btn-review-context-mode').addEventListener('click', toggleReviewContextMode);
        renderReviewContextModeButton();

        const _reviewPauseResume = _makePauseResumeHandler(
            '/api/review_script/pause', '/api/review_script/resume', 'btn-pause-review');
        const _batchReviewPauseResume = _makePauseResumeHandler(
            '/api/review_script/batch/pause', '/api/review_script/batch/resume', 'btn-pause-batch-review');
        window.pauseResumeReview = _reviewPauseResume;
        window.pauseResumeBatchReview = _batchReviewPauseResume;
        window.cancelReview = () => cancelTask('/api/review_script/cancel', {
            onSuccess: () => _resetPauseBtn('btn-pause-review'),
        });
        window.cancelBatchReview = () => cancelTask('/api/review_script/batch/cancel', {
            onSuccess: () => _resetPauseBtn('btn-pause-batch-review'),
        });

        // --- Batch review ---
        let reviewBatchSelected = [];
        let reviewBatchScripts = [];   // current saved-script list, kept so we can re-sort without refetching

        window.toggleReviewBatchMode = () => {
            const mode = document.getElementById('review-batch-mode');
            const singleArea = document.getElementById('review-single-area');
            const batchArea = document.getElementById('review-batch-area');
            const batchStart = document.getElementById('btn-review-batch-start');
            if (!mode || !singleArea || !batchArea || !batchStart) { return; }
            const isBatch = mode.checked;
            singleArea.style.display = isBatch ? 'none' : 'block';
            batchArea.style.display = isBatch ? 'block' : 'none';
            batchStart.style.display = isBatch ? 'inline-block' : 'none';
            if (isBatch) { syncBatchReviewOptions(); loadReviewBatchScripts(); }
            refreshReviewRestart();
        };

        {
            const key = 'alexandria.review-checkboxes';
            const boxes = Array.from(document.querySelectorAll('[data-review-option]'));
            const batchModeId = 'review-batch-mode';
            const batchMode = document.getElementById(batchModeId);
            const merge = document.getElementById('review-dedupe-speakers');
            const discover = document.getElementById('review-batch-find-nicknames');
            const twoPass = document.getElementById('review-batch-bidirectional');
            const batchOptions = [merge, discover, twoPass];
            const hasBatchOptions = batchOptions.every(Boolean);

            // Enabling a dependent option enables its prerequisites. Otherwise
            // an unchecked prerequisite wins, including on entry to batch mode.
            const getBatchOptions = (values, changed) => {
                const checked = box => values?.[box.id] ?? box.checked;
                const bothWays = checked(twoPass);
                const enableBoth = changed === twoPass && bothWays;
                const find = checked(discover) || enableBoth;
                const dedupe = checked(merge) || enableBoth || (changed === discover && find);
                return [dedupe, dedupe && find, dedupe && find && bothWays];
            };
            window.syncBatchReviewOptions = changed => {
                if (!batchMode?.checked || !hasBatchOptions) { return; }
                [merge.checked, discover.checked, twoPass.checked] = getBatchOptions(null, changed);
            };

            const getSavedOptions = () => {
                let raw;
                try { raw = localStorage.getItem(key); } catch (error) { return null; }
                let saved;
                try { saved = JSON.parse(raw); } catch (error) { /* corrupt preference */ }
                const values = saved && typeof saved === 'object' && !Array.isArray(saved) ? saved : {};
                for (const box of boxes) {
                    if (typeof values[box.id] !== 'boolean') { values[box.id] = box.defaultChecked; }
                }
                // Start edits from the same consistent state a reload displays.
                if (hasBatchOptions && values[batchModeId] === true) {
                    [values[merge.id], values[discover.id], values[twoPass.id]] = getBatchOptions(values);
                }
                return values;
            };

            const saved = getSavedOptions();
            for (const box of boxes) {
                box.checked = saved?.[box.id] ?? box.defaultChecked;
            }
            if (batchMode?.checked) { toggleReviewBatchMode(); }

            // A batch edit can change other options before the user leaves batch mode.
            const pending = [];
            const save = ({currentTarget}) => {
                const batchEdit = batchMode?.checked &&
                    (currentTarget === batchMode || batchOptions.includes(currentTarget));
                pending.push({box: currentTarget, checked: currentTarget.checked, batchEdit});
                const values = getSavedOptions();
                if (!values) { return; }
                let syncBatch = false;
                for (const {box, checked, batchEdit} of pending) {
                    values[box.id] = checked;
                    if (hasBatchOptions && (batchEdit || values[batchModeId] === true)) {
                        [values[merge.id], values[discover.id], values[twoPass.id]] =
                            getBatchOptions(values, batchEdit ? box : null);
                        syncBatch ||= batchEdit;
                    }
                }
                if (syncBatch) {
                    [merge.checked, discover.checked, twoPass.checked] =
                        [values[merge.id], values[discover.id], values[twoPass.id]];
                }
                if (setLocalStorageValue(key, JSON.stringify(values))) { pending.length = 0; }
            };
            for (const box of boxes) {
                box.addEventListener('change', save);
            }
        }

        // --- Shared helpers for saved-script checkbox pickers (Batch Review,
        // Cast bulk-apply) so the fetch/render/sort logic isn't duplicated. ---

        // Fetch /api/scripts into `containerId`'s picker, handing the result to
        // `onLoaded` (which should store it and call the matching render function).
        async function _loadScriptList(containerId, onLoaded) {
            const container = document.getElementById(containerId);
            const request = {};
            container._scriptListRequest = request;
            const isCurrent = () => container._scriptListRequest === request
                && container === document.getElementById(containerId);
            try {
                const scripts = await API.get('/api/scripts');
                if (!isCurrent()) { return; }
                onLoaded(scripts);
            } catch (e) {
                if (!isCurrent()) { return; }
                container.innerHTML = `<span class="text-danger small">${escapeHtml(getActionErrorMessage(t('script.saved.load-failed', 'Could not load saved scripts'), e, t('script.saved.load-recovery', 'Check that Alexandria is running, then refresh the saved-script list before choosing a book.')))}</span>`;
            }
        }

        // Render `scripts` into a saved-script checkbox picker, preserving any
        // checkboxes the user already ticked (re-rendering rebuilds the inputs,
        // so capture selection first). `extra(i)` optionally renders trailing
        // per-row markup (e.g. a status indicator).
        function _renderScriptCheckboxList(items, { containerId, checkClass, idPrefix, extra,
                                                     keyField = 'name', renderLabel, onchange,
                                                     emptyMessage }) {
            const container = document.getElementById(containerId);
            if (!items.length) {
                container.innerHTML = `<span class="text-muted small">${escapeHtml(emptyMessage ||
                    t('script.saved.none', 'No saved scripts found. Generate or save scripts first.'))}</span>`;
                return;
            }
            const checked = new Set(
                Array.from(document.querySelectorAll(`.${checkClass}:checked`)).map(cb => cb.dataset.name)
            );
            container.innerHTML = items.map((item, i) => {
                const key = item[keyField];
                const label = renderLabel ? renderLabel(item)
                    : `${escapeHtml(item.name)} ${item.has_voice_config ? `<span class="badge bg-info ms-1">${t('script.saved.voices-badge', 'voices')}</span>` : ''}`;
                return `
                <div class="form-check${extra ? ' d-flex align-items-center justify-content-between' : ''}">
                    <div>
                        <input class="form-check-input ${checkClass}" type="checkbox" id="${idPrefix}${i}" data-name="${escapeHtml(key)}"${onchange ? ` onchange="${onchange}"` : ''} ${checked.has(key) ? 'checked' : ''}>
                        <label class="form-check-label small" for="${idPrefix}${i}">${label}</label>
                    </div>
                    ${extra ? extra(i) : ''}
                </div>`;
            }).join('');
        }

        // Shared by every checkbox-list picker's "Select all"/"Clear" pair
        // (script-batch-uploads, review-batch, cast-bulk). `onchange` is
        // optional - programmatically setting `.checked` doesn't fire a
        // checkbox's own inline onchange handler, so callers that need a
        // refresh after a bulk toggle (script-batch-uploads) pass one; the
        // others don't need it, same as before this helper existed.
        function _selectAllCheckboxes(checkClass, on, onchange) {
            document.querySelectorAll(`.${checkClass}`).forEach(cb => { cb.checked = on; });
            if (onchange) { onchange(); }
        }

        // Trailing number in a script name for numeric ("1→10") sorting,
        // e.g. "arc_8_-_volume_37" → 37. Names without a number sort last.
        function _getScriptVolumeNum(name) {
            const m = String(name).match(/(\d+)(?!.*\d)/);
            return m ? parseInt(m[1], 10) : Number.POSITIVE_INFINITY;
        }

        // Sort `list` (array of {name, ...}) in place per the A→Z / Z→A / 1→10 /
        // 10→1 / Reverse sort buttons shared by the saved-script pickers.
        function _sortScriptList(list, mode) {
            if (!list.length) { return; }
            const byName = (a, b) => a.name.localeCompare(b.name, undefined, { sensitivity: 'base' });
            const byNum  = (a, b) => _getScriptVolumeNum(a.name) - _getScriptVolumeNum(b.name) || byName(a, b);
            switch (mode) {
                case 'az':       list.sort(byName); break;
                case 'za':       list.sort(byName).reverse(); break;
                case 'num-asc':  list.sort(byNum); break;
                case 'num-desc': list.sort(byNum).reverse(); break;
                case 'reverse':  list.reverse(); break;
            }
        }

        async function loadReviewBatchScripts() {
            if (!document.getElementById('review-batch-list')) { return; }
            await _loadScriptList('review-batch-list', (scripts) => {
                reviewBatchScripts = scripts;
                renderReviewBatchList();
                window.refreshReviewRestart?.();
            });
        }

        function renderReviewBatchList() {
            _renderScriptCheckboxList(reviewBatchScripts, {
                containerId: 'review-batch-list',
                checkClass: 'review-batch-check',
                idPrefix: 'rb-check-',
                onchange: 'syncReviewRestartButtons()',
                extra: (i) => `<span class="small" id="rb-status-${i}"></span>`,
            });
        }

        window.reviewBatchSort = (mode) => {
            _sortScriptList(reviewBatchScripts, mode);
            renderReviewBatchList();
        };

        window.reviewBatchSelectAll = (on) => {
            _selectAllCheckboxes('review-batch-check', on);
            window.syncReviewRestartButtons?.();
        };

        async function startBatchReview(startOver = false) {
            const names = Array.from(document.querySelectorAll('.review-batch-check:checked')).map(cb => cb.dataset.name);
            if (!names.length) { showToast(t('script.review.batch.select-one', 'Select at least one script to review.'), 'warning'); return; }
            let restart = {};
            try {
                if (startOver) { restart = await confirmReviewRestart(); }
                if (!restart) { return; }
            } catch (error) {
                showActionError(t('script.review.start-failed', 'Failed to start review'), error,
                    t('script.review.start-recovery', 'Check the current review task state and Test Connection in Setup before starting another review.'));
                return;
            }
            if (!(await confirmIfRemote(t('core.remote.task.batch-review', 'this batch review')))) { return; }
            reviewBatchSelected = names;
            const contextWindow = applyReviewContextWindow(document.getElementById('review-batch-context-window'), 0, 0, 'entries');

            const startBtn = document.getElementById('btn-review-batch-start');
            const pauseBtn = document.getElementById('btn-pause-batch-review');
            const cancelBtn = document.getElementById('btn-cancel-batch-review');
            const statusMsg = document.getElementById('review-batch-status-msg');
            startBtn.disabled = true;
            syncReviewRestartButtons();
            pauseBtn.style.display = 'inline-block';
            cancelBtn.style.display = 'inline-block';
            _resetPauseBtn('btn-pause-batch-review');
            statusMsg.style.display = '';
            statusMsg.innerHTML = `<span class="text-info"><i class="fas fa-spinner fa-spin me-1"></i>${t('script.review.batch.starting', 'Starting batch review…')}</span>`;

            try {
                await API.post('/api/review_script/batch/start', {
                    script_names: names,
                    context_window: contextWindow,
                    dedupe_speakers: _isReviewDedupeChecked(),
                    force_review: _isReviewForceChecked(),
                    find_nicknames: document.getElementById('review-batch-find-nicknames').checked,
                    bidirectional: document.getElementById('review-batch-bidirectional').checked,
                    ...restart,
                });
                pollReviewBatch();
            } catch (e) {
                startBtn.disabled = false;
                refreshReviewRestart();
                pauseBtn.style.display = 'none';
                cancelBtn.style.display = 'none';
                statusMsg.innerHTML = `<span class="text-danger">${escapeHtml(getActionErrorMessage(t('script.review.batch.start-unconfirmed', 'Batch review start was not confirmed'), e, t('script.review.batch.start-recovery', 'Check the batch review task state, selected books and Test Connection in Setup before starting again.')))}</span>`;
            }
        }

        // --- Nickname discovery + alias editor ---
        const _nickPauseResume = _makePauseResumeHandler(
            '/api/find_nicknames/pause', '/api/find_nicknames/resume', 'btn-pause-nick');
        window.pauseResumeNicknames = _nickPauseResume;
        window.cancelNicknames = () => cancelTask('/api/find_nicknames/cancel', {
            onSuccess: () => _resetPauseBtn('btn-pause-nick'),
        });

        async function findNicknames() {
            if (!(await confirmIfRemote(t('core.remote.task.nicknames', 'this nickname discovery'), true))) { return; }
            const btn = document.getElementById('btn-find-nicknames');
            btn.disabled = true;
            document.getElementById('btn-pause-nick').style.display = 'inline-block';
            document.getElementById('btn-cancel-nick').style.display = 'inline-block';
            _resetPauseBtn('btn-pause-nick');
            try {
                await API.post('/api/find_nicknames', {});
                pollScriptLogs('nicknames', async (status) => {
                    _showTaskRecoveryPanel('nickname-recovery-panel', 'nicknames', status,
                        t('script.nicknames.recovery-hint', 'Inspect the log, correct aliases if needed, and retry.'));
                    btn.disabled = false;
                    document.getElementById('btn-pause-nick').style.display = 'none';
                    document.getElementById('btn-cancel-nick').style.display = 'none';
                    await loadCharacterAliases(true, status);
                });
            } catch (e) {
                btn.disabled = false;
                document.getElementById('btn-pause-nick').style.display = 'none';
                document.getElementById('btn-cancel-nick').style.display = 'none';
                showActionError(t('script.nicknames.start-failed', 'Failed to start nickname discovery'), e, t('script.nicknames.start-recovery', 'Check the nickname task state and Test Connection in Setup before starting nickname discovery again.'));
            }
        }

        // Cast list (#653): one request over the whole book lists everyone who
        // speaks, people the book never names included. Generation uses it when
        // the selected book has one; the table below edits it.
        let castListLoaded = false;
        let castListRequest = 0;
        let castListEditorSnapshot = null;
        let castListMutationPending = false;

        function applyCastListMutationState(pending, message = '') {
            castListMutationPending = pending;
            const fields = document.getElementById('cast-list-fields');
            if (fields) { fields.disabled = pending; fields.ariaBusy = String(pending); }
            const status = document.getElementById('cast-list-editor-status');
            if (status) { status.textContent = message; }
        }

        function getCastListEditorSnapshot() {
            return JSON.stringify(Array.from(document.querySelectorAll('#cast-list-rows .cast-list-row'), row => [
                row.querySelector('.cast-list-name').value,
                row.querySelector('.cast-list-aliases').value,
            ]));
        }

        function clearCastListEditor() {
            castListRequest++;
            castListLoaded = false;
            castListEditorSnapshot = null;
            document.getElementById('cast-list-panel').innerHTML = '';
        }

        async function ensureCastListEditsDiscardable() {
            if (typeof globalThis.ensureCharacterRosterEditsDiscardable === 'function' && !await globalThis.ensureCharacterRosterEditsDiscardable()) { return false; }
            if (castListMutationPending) {
                showToast(t('script.cast_list.pending-switch', 'Wait for the cast-list request to finish before switching books.'), 'warning');
                return false;
            }
            if (castListEditorSnapshot === null || document.getElementById('cast-list-panel').style.display === 'none') { return true; }
            const snapshot = getCastListEditorSnapshot();
            if (snapshot === castListEditorSnapshot) { return true; }
            const book = currentBookFilename;
            if (!await showConfirm(formatUiSafetyText('safety.script.cast_list.discard', 'Discard unsaved cast-list changes?'), {title: t('safety.script.cast_list.discard.title', 'Discard cast edits?'), actionLabel: t('safety.script.cast_list.discard.action', 'Discard edits'), danger: true})) { return false; }
            if (book !== currentBookFilename || snapshot !== getCastListEditorSnapshot()) {
                showToast(t('safety.script.cast_list.book_changed', 'The book or cast edits changed. Review them before switching books.'), 'warning');
                return false;
            }
            return true;
        }

        async function buildCastList() {
            const source = getLoadedScriptSourceFilename();
            if (!source) { showToast(t('script.cast_list.no-book', 'Select or upload a book before building its cast list.'), 'warning'); return; }
            if (!(await confirmIfRemote(t('core.remote.task.cast-list', 'this cast list (the complete book; experimental mode uses sequential requests with the accumulated roster and aliases)')))) { return; }
            if (source !== getLoadedScriptSourceFilename()) {
                showToast(t('safety.script.cast_list.book_changed_build', 'The loaded book changed. Review it before building its cast list.'), 'warning'); return;
            }
            const btn = document.getElementById('btn-build-cast-list');
            const cancelBtn = document.getElementById('btn-cancel-cast-list');
            btn.disabled = true;
            cancelBtn.style.display = 'inline-block';
            try {
                await API.post('/api/cast_list/build', { strip_front_matter: _isStripFrontMatterChecked() });
                pollScriptLogs('cast_list', async () => {
                    btn.disabled = false;
                    cancelBtn.style.display = 'none';
                    await loadCastList(true);
                });
            } catch (e) {
                btn.disabled = false;
                cancelBtn.style.display = 'none';
                showActionError(t('script.cast_list.start-failed', 'Failed to start the cast list'), e, t('script.cast_list.start-recovery', 'Check the cast-list task state, selected book and Test Connection in Setup before starting again.'));
            }
        }

        window.cancelCastList = () => cancelTask('/api/cast_list/cancel', {
            onSuccess: () => {
                document.getElementById('btn-build-cast-list').disabled = false;
                document.getElementById('btn-cancel-cast-list').style.display = 'none';
            },
        });

        function renderCastListStatus(result) {
            const status = document.getElementById('cast-list-status');
            const warnings = getCastIdentityCollisionWarnings(result && result.identity_collisions)
                .map(warning => `<div class="alert alert-warning py-1 px-2 small mt-1 mb-0">${escapeHtml(warning)}</div>`)
                .join('');
            if (result && result.cast) {
                const message = result.edited
                    ? t('script.cast_list.status-edited', "Generate will use this book's cast list ({count} people, edited).", {count: result.count})
                    : t('script.cast_list.status', "Generate will use this book's cast list ({count} people).", {count: result.count});
                status.innerHTML = `<span class="text-success"><i class="fas fa-check me-1"></i>${escapeHtml(message)}</span>${warnings}`;
            } else {
                status.textContent = t('script.cast_list.status-none', 'No cast list for this book. Generation finds speakers on its own; people the book never names come out as UNKNOWN.');
            }
        }

        function getCastIdentityCollisionWarnings(collisions) {
            return (Array.isArray(collisions) ? collisions : []).map(row => {
                const variants = (Array.isArray(row.variants) ? row.variants : []).join(' / ');
                if (row.kind === 'alias') {
                    const owners = Object.entries(row.owners || {})
                        .map(([alias, owner]) => `${alias} → ${owner}`).join('; ');
                    return t('script.cast_list.identity-review.alias',
                        'Cast identity review: the aliases {variants} share one identity after accent folding but belong to different cast members ({owners}). Nothing was merged; check these rows by hand.',
                        {variants, owners});
                }
                if (row.kind === 'alias_canonical') {
                    return t('script.cast_list.identity-review.alias-canonical',
                        'Cast identity review: {variants} share one identity after accent folding but one is an alias and the other a cast name. Nothing was merged; check these rows by hand.',
                        {variants});
                }
                return t('script.cast_list.identity-review.canonical',
                    'Cast identity review: {variants} share one identity after accent folding. They stay separate cast members with their own voices; nothing was merged.',
                    {variants});
            });
        }

        function getCastListRowHtml(entry) {
            const aliases = (entry.aliases || []).join(', ');
            return `
                <div class="input-group input-group-sm mb-1 cast-list-row">
                    <input type="text" class="form-control cast-list-name" aria-label="${escapeHtml(t('script.cast_list.name-aria', 'Cast name'))}" placeholder="${escapeHtml(t('script.cast_list.name-placeholder', 'NAME or THE DESCRIPTION'))}" value="${escapeHtml(entry.name || '')}">
                    <input type="text" class="form-control cast-list-aliases" aria-label="${escapeHtml(t('script.cast_list.aliases-aria', 'Aliases for {name}', {name: entry.name || t('script.cast_list.new-member', 'new cast member')}))}" placeholder="${escapeHtml(t('script.cast_list.aliases-placeholder', 'other names, comma-separated'))}" value="${escapeHtml(aliases)}">
                    <button class="btn btn-outline-danger" type="button" aria-label="${escapeHtml(t('script.cast_list.remove-aria', 'Remove {name} from cast', {name: entry.name || t('script.cast_list.new-member-short', 'new member')}))}" onclick="this.closest('.cast-list-row').remove()"><i class="fas fa-times"></i></button>
                </div>`;
        }

        async function loadCastList(show) {
            document.getElementById('cast-list-status').removeAttribute('data-i18n');
            const panel = document.getElementById('cast-list-panel');
            const editorSnapshot = getCastListEditorSnapshot();
            if (show && (castListMutationPending || (castListEditorSnapshot !== null && panel.style.display !== 'none' && editorSnapshot !== castListEditorSnapshot))) {
                showToast(t('safety.script.cast_list.edits-kept', 'Your cast-list edits are still here. Save them before refreshing the editor.'), 'warning');
                return;
            }
            const book = currentBookFilename;
            const request = ++castListRequest;
            castListLoaded = false;
            let result;
            try {
                result = await API.get('/api/cast_list');
            } catch (e) {
                if (request !== castListRequest || book !== currentBookFilename) { return; }
                if (!book && !window._selectedUploadIdentity && editorSnapshot === '[]'
                        && e.status === 400 && e.messageKey === 'error.generation.no_input') {
                    setUiMessage(document.getElementById('cast-list-status'), 'script.cast_list.empty', 'No book selected. Choose a source above to begin.');
                    return;
                }
                document.getElementById('cast-list-status').textContent = getActionErrorMessage(
                    t('script.cast_list.refresh-unconfirmed', 'Cast-list refresh was not confirmed'), e,
                    t('script.cast_list.refresh-recovery', 'Existing editor rows were kept. Retry loading this book’s cast list before relying on it for generation.'));
                if (show) { showActionError(t('script.cast_list.refresh-unconfirmed', 'Cast-list refresh was not confirmed'), e, t('script.cast_list.refresh-recovery-toast', 'Existing editor rows were kept. Retry loading the current book’s cast list.')); }
                return;
            }
            if (request !== castListRequest || book !== currentBookFilename) { return; }
            castListLoaded = true;
            renderCastListStatus(result);
            if (typeof refreshScriptIngestFacts === 'function' && currentTabName === 'script') { void refreshScriptIngestFacts(); }
            if (!show) { return; }
            if (castListMutationPending || editorSnapshot !== getCastListEditorSnapshot()) {
                showToast(t('safety.script.cast_list.edits_changed', 'Your cast-list edits changed while loading. They have been kept.'), 'warning');
                return;
            }
            const cast = (result && result.cast) || [];
            panel.style.display = 'block';
            panel.innerHTML = `
                <fieldset id="cast-list-fields" class="border rounded p-2">
                    <div class="small fw-bold mb-1">${t('script.cast_list.title', 'Cast list')} <span class="text-muted">${t('script.cast_list.help', '(each person gets their own voice; aliases are the same person)')}</span></div>
                    <div id="cast-list-rows">
                        ${cast.length ? cast.map(getCastListRowHtml).join('') : `<div class="text-muted small mb-1">${t('script.cast_list.none', 'No cast list yet. Build one, or add people by hand.')}</div>`}
                    </div>
                    <div class="d-flex gap-2 mt-1">
                        <button class="btn btn-sm btn-outline-secondary" type="button" onclick="addCastListRow()"><i class="fas fa-plus me-1"></i>${t('script.cast_list.add', 'Add')}</button>
                        <button class="btn btn-sm btn-success" type="button" onclick="saveCastList()"><i class="fas fa-save me-1"></i>${t('script.cast_list.save', 'Save cast list')}</button>
                        <button class="btn btn-sm btn-outline-danger" type="button" onclick="deleteCastList()"><i class="fas fa-trash me-1"></i>${t('script.cast_list.delete', 'Delete')}</button>
                    </div>
                    <div id="cast-list-editor-status" class="small mt-1" role="status"></div>
                </fieldset>`;
            castListEditorSnapshot = getCastListEditorSnapshot();
        }

        window.addCastListRow = () => {
            const rows = document.getElementById('cast-list-rows');
            const placeholder = rows.querySelector('.text-muted');
            if (placeholder) { placeholder.remove(); }
            rows.insertAdjacentHTML('beforeend', getCastListRowHtml({ name: '', aliases: [] }));
        };

        async function saveCastList() {
            if (castListMutationPending) { return; }
            if (!castListLoaded) {
                showToast(t('script.cast_list.reload-first', 'Reload the cast list before saving.'), 'error');
                return;
            }
            const cast = [];
            for (const row of document.querySelectorAll('#cast-list-rows .cast-list-row')) {
                const name = row.querySelector('.cast-list-name').value.trim();
                const aliases = row.querySelector('.cast-list-aliases').value
                    .split(',').map(a => a.trim()).filter(a => a);
                if (!name && aliases.length) {
                    showToast(t('script.cast_list.aliases-need-name', 'Every row with aliases needs a name.'), 'error');
                    return;
                }
                if (name) { cast.push({ name, aliases }); }
            }
            if (!cast.length) {
                showToast(t('script.cast_list.empty-save', 'The cast list is empty; use Delete to remove it.'), 'error');
                return;
            }
            const book = currentBookFilename;
            const savedSnapshot = getCastListEditorSnapshot();
            try {
                applyCastListMutationState(true, t('script.cast_list.saving', 'Saving cast list…'));
                const res = await API.post('/api/cast_list', { cast });
                if (book !== currentBookFilename) { return; }
                castListEditorSnapshot = savedSnapshot;
                renderCastListStatus({ cast, count: res.count, edited: true,
                    identity_collisions: res.identity_collisions });
                showToast(t('script.cast_list.saved', 'Saved {count} people. Generate will use them.', {count: res.count}), 'success');
            } catch (e) {
                showActionError(t('script.cast_list.save-unconfirmed', 'Cast-list save was not confirmed'), e, t('script.cast_list.save-recovery', 'Keep your edited rows and check the saved cast list before saving again.'));
            } finally {
                applyCastListMutationState(false);
            }
        }

        async function deleteCastList() {
            if (castListMutationPending) { return; }
            const book = currentBookFilename;
            try {
                applyCastListMutationState(true, t('script.cast_list.confirming-delete', 'Confirming cast deletion…'));
                if (!await showConfirm(formatUiSafetyText('safety.script.cast_list.delete', 'Delete this book’s cast list? Generation will find speakers on its own, and unnamed speakers may be labelled UNKNOWN.'), {title: t('safety.script.cast_list.delete.title', 'Delete book cast list?'), actionLabel: t('safety.script.cast_list.delete.action', 'Delete cast list'), danger: true})) { return; }
                if (book !== currentBookFilename) {
                    showToast(t('safety.script.cast_list.delete.book_changed', 'The current book changed. Review its cast list before deleting.'), 'warning');
                    return;
                }
                applyCastListMutationState(true, t('script.cast_list.deleting', 'Deleting cast list…'));
                await API.del('/api/cast_list');
                document.getElementById('cast-list-panel').style.display = 'none';
                await loadCastList(false);
                showToast(t('script.cast_list.deleted', 'Cast list deleted.'), 'success');
            } catch (e) {
                showActionError(t('script.cast_list.delete-unconfirmed', 'Cast-list deletion was not confirmed'), e, t('script.cast_list.delete-recovery', 'Reload the cast list to check whether it was deleted before trying Delete again.'));
            } finally {
                applyCastListMutationState(false);
            }
        }

        let characterAliasesLoaded = false;
        let characterAliasesRequest = 0;

        function clearCharacterAliases() {
            characterAliasesRequest++;
            characterAliasesLoaded = false;
            document.getElementById('nickname-aliases-panel').innerHTML = '';
        }

        async function loadCharacterAliases(show, status = null) {
            const panel = document.getElementById('nickname-aliases-panel');
            const request = ++characterAliasesRequest;
            characterAliasesLoaded = false;
            let aliases = {};
            let discoveries = [];
            try {
                // Only a successful worker publishes a result, even when it found no new pairs.
                const includeReasons = !status || (Array.isArray(status.discovered_aliases)
                    && !['failed', 'cancelled'].includes(status.status));
                const result = await API.get(includeReasons ? '/api/character_aliases?include_reasons=true' : '/api/character_aliases');
                if (Array.isArray(result?.discovered_aliases)) {
                    aliases = result.aliases;
                    discoveries = result.discovered_aliases;
                } else {
                    aliases = result;
                }
            } catch (e) {
                if (request !== characterAliasesRequest) { return; }
                console.error('Failed to load character aliases:', e);
                if (show) {
                    showActionError(t('script.aliases.load-failed', 'Could not load character aliases'), e, t('script.aliases.load-recovery', 'Retry loading aliases before editing or saving them. The displayed list may be out of date.'));
                }
                return;
            }
            if (request !== characterAliasesRequest) { return; }
            characterAliasesLoaded = true;
            const entries = Object.entries(aliases || {});
            if (show || discoveries.length) { panel.style.display = 'block'; }
            const reasons = new Map(discoveries.map(item => [item.variant, item]));
            panel.innerHTML = `
                <div class="border rounded p-2">
                    <div class="small fw-bold mb-1">${t('script.aliases.title', 'Character aliases')} <span class="text-muted">${t('script.aliases.help', '(applied automatically when you run Review)')}</span></div>
                    <div id="nick-alias-rows">
                        ${entries.length ? entries.map(([a, c]) => getAliasRowHtml(a, c, reasons.get(a))).join('') : `<div class="text-muted small mb-1">${t('script.aliases.none', 'No aliases yet. Run "Find Nicknames" or add rows manually.')}</div>`}
                    </div>
                    <div class="d-flex gap-2 mt-1">
                        <button class="btn btn-sm btn-outline-secondary" type="button" onclick="addAliasRow()"><i class="fas fa-plus me-1"></i>${t('script.aliases.add', 'Add')}</button>
                        <button class="btn btn-sm btn-success" type="button" onclick="saveCharacterAliases()"><i class="fas fa-save me-1"></i>${t('script.aliases.save', 'Save aliases')}</button>
                    </div>
                </div>`;
        }

        function getAliasRowHtml(a, c, found) {
            const reason = found?.canonical === c && found.evidence;
            const removeLabel = a ? t('script.aliases.remove-aria', 'Remove alias {alias}', {alias: a})
                : t('script.aliases.remove-new-aria', 'Remove new alias');
            return `
                <div class="mb-1 nick-alias-row" oninput="this.querySelector('.nick-reason')?.remove()">
                    <div class="input-group input-group-sm">
                        <input type="text" class="form-control nick-alias" aria-label="${escapeHtml(t('script.aliases.alias-aria', 'Alias or nickname'))}" placeholder="${escapeHtml(t('script.aliases.alias-placeholder', 'alias / nickname'))}" value="${escapeHtml(a)}">
                        <span class="input-group-text">&rarr;</span>
                        <input type="text" class="form-control nick-canonical" aria-label="${escapeHtml(t('script.aliases.canonical-aria', 'Canonical character name'))}" placeholder="${escapeHtml(t('script.aliases.canonical-placeholder', 'canonical name'))}" value="${escapeHtml(c)}">
                        <button class="btn btn-outline-danger" type="button" aria-label="${escapeHtml(removeLabel)}" onclick="this.closest('.nick-alias-row').remove()"><i class="fas fa-times"></i></button>
                    </div>
                    ${reason ? `<small class="nick-reason d-block text-break">${escapeHtml(t('script.aliases.reason', 'Reason: {reason}', {reason}))}</small>` : ''}
                </div>`;
        }

        window.addAliasRow = () => {
            const rows = document.getElementById('nick-alias-rows');
            const placeholder = rows.querySelector('.text-muted');
            if (placeholder) { placeholder.remove(); }
            rows.insertAdjacentHTML('beforeend', getAliasRowHtml('', ''));
        };

        async function saveCharacterAliases() {
            if (!characterAliasesLoaded) {
                showToast(t('script.aliases.reload-first', 'Reload character aliases before saving.'), 'error');
                return;
            }
            const map = Object.create(null);
            for (const row of document.querySelectorAll('#nick-alias-rows .nick-alias-row')) {
                const a = row.querySelector('.nick-alias').value.trim();
                const c = row.querySelector('.nick-canonical').value.trim();
                if ((a && !c) || (!a && c)) {
                    showToast(t('script.aliases.both-required', 'Fill in both alias and canonical name before saving.'), 'error');
                    return;
                }
                if (a && c) { map[a] = c; }
            }
            try {
                const res = await API.post('/api/character_aliases', map);
                showToast(res.count === 1
                    ? t('script.aliases.saved.one', 'Saved {count} alias. Run Review to apply.', {count: res.count})
                    : t('script.aliases.saved.many', 'Saved {count} aliases. Run Review to apply.', {count: res.count}), 'success');
            } catch (e) {
                showActionError(t('script.aliases.save-unconfirmed', 'Alias save was not confirmed'), e, t('script.aliases.save-recovery', 'Keep your edited rows and check the saved aliases before saving again.'));
            }
        }

        // One-line "N changes: X text, Y speaker, ..." breakdown for a finished book's badge tooltip.
        function _formatBookStats(stats) {
            const changes = t('script.review.stats.changes', '{changes} changes: {text} text, {speaker} speaker, {instruct} instruct, +{added}/-{removed} entries', {changes: stats.total_changes, text: stats.text_changed, speaker: stats.speaker_changed, instruct: stats.instruct_changed, added: stats.entries_added, removed: stats.entries_removed});
            let txt = stats.partial ? joinUiSentences([t('script.review.stats.partial', '(partial — not every pass completed)'), changes]) : changes;
            if (stats.annotations_changed) { txt += t('script.review.stats.annotations', ', {count} annotation correction(s)', {count: stats.annotations_changed}); }
            if (stats.narrators_merged) { txt += t('script.review.stats.narrators-merged', ', {count} narrators merged', {count: stats.narrators_merged}); }
            if (stats.speakers_merged) { txt += t('script.review.stats.speakers-merged', ', {count} speakers merged', {count: stats.speakers_merged}); }
            if (stats.batches_failed) { txt += t('script.review.stats.batches-failed', ', {count} batch(es) failed', {count: stats.batches_failed}); }
            if (stats.batches_skipped_vram) { txt += t('script.review.stats.batches-skipped', ', {count} batch(es) skipped (VRAM)', {count: stats.batches_skipped_vram}); }
            if (stats.accounting_warning) { txt += ` — ${stats.accounting_warning}`; }
            return txt;
        }

        function _formatTotalsLine(label, totals) {
            if (!totals || !totals.books_done) { return t('script.review.totals.none', '{label}: no books finished yet', {label}); }
            let txt = t('script.review.totals.line', '{label}: {books} book(s), {changes} total change(s) ({text} text, {speaker} speaker, {instruct} instruct, +{added}/-{removed} entries)', {label, books: totals.books_done, changes: totals.total_changes, text: totals.text_changed, speaker: totals.speaker_changed, instruct: totals.instruct_changed, added: totals.entries_added, removed: totals.entries_removed});
            if (totals.annotations_changed) { txt += t('script.review.stats.annotations', ', {count} annotation correction(s)', {count: totals.annotations_changed}); }
            if (totals.batches_failed) { txt = joinUiSentences([txt, t('script.review.totals.batches-failed', '— {count} batch(es) failed', {count: totals.batches_failed})]); }
            if (totals.accounting_warning) { txt += ` — ${totals.accounting_warning}`; }
            return txt;
        }

        function _updateReviewBatchTotals(state) {
            const el = document.getElementById('review-batch-totals');
            if (!el) { return; }
            const fwd = state.totals_fwd, bwd = state.totals_bwd;
            const aliasesBwd = state.aliases_bwd || [];
            if (!(fwd && fwd.books_done) && !(bwd && bwd.books_done) && !aliasesBwd.length) {
                el.style.display = 'none';
                return;
            }
            let html = '';
            if (state.bidirectional) {
                html += `<div>${escapeHtml(_formatTotalsLine(t('script.review.totals.forward', 'Forward pass'), fwd))}</div>`;
                html += `<div>${escapeHtml(_formatTotalsLine(t('script.review.totals.backward', 'Backward pass (hindsight)'), bwd))}</div>`;
            } else {
                html += `<div>${escapeHtml(_formatTotalsLine(t('script.review.totals.all', 'Totals'), fwd))}</div>`;
            }
            if (aliasesBwd.length) {
                html += `<div class="mt-1"><strong>${escapeHtml(t('script.review.totals.new-characters', 'New characters found on the backward pass ({count}):', {count: aliasesBwd.length}))}</strong></div>`;
                html += '<ul class="mb-0 ps-3">' + aliasesBwd.map(a =>
                    `<li>'${escapeHtml(a.variant)}' &rarr; '${escapeHtml(a.canonical)}' <span class="text-muted">(${escapeHtml(a.book)})</span></li>`
                ).join('') + '</ul>';
            }
            el.innerHTML = html;
            el.style.display = '';
        }

        function _showTaskRecoveryPanel(panelId, taskName, status, action) {
            const panel = document.getElementById(panelId);
            const logs = status?.logs || [];
            const failed = isTaskFailed(status);
            if (!panel) { return; }
            panel.style.display = failed ? '' : 'none';
            if (failed) {
                const last = logs.filter(Boolean).slice(-1)[0] || t('script.task.unknown-error', 'Unknown {task} error', {task: getTaskLabel(taskName)});
                panel.innerHTML = `${escapeHtml(t('script.task.stopped', '{task} stopped with an error: {log}.', {task: getTaskLabel(taskName), log: last}))} ` +
                    `<a href="/api/logs/${encodeURIComponent(taskName)}?download=true" target="_blank" rel="noopener">${t('script.task.download-log', 'Download full log.')}</a> ${escapeHtml(action)}`;
            }
        }

        function getBatchOutcome(items, expectedCount = items.length) {
            const completed = items.filter(item => item.status === 'done').length;
            const failed = items.filter(item => ['failed', 'error'].includes(item.status)).length;
            const cancelled = items.filter(item => item.status === 'cancelled').length;
            const unfinished = Math.max(0, expectedCount - completed - failed - cancelled);
            return { completed, failed, cancelled, unfinished,
                complete: expectedCount > 0 && completed === expectedCount };
        }

        function pollReviewBatch() {
            const logEl = document.getElementById('script-logs');
            const renderLogs = createTaskLogRenderer(logEl);
            _startPolling('batch_review', () => API.get('/api/status/batch_review', {timeoutMs: 10000}), {
                doneCheck: state => !state.running,
                onTick: state => {
                    renderLogs(state);
                    syncPauseButton('batch_review', state);
                    const colours = { pending: 'secondary', running: 'primary', done: 'success', incomplete: 'warning', failed: 'danger', cancelled: 'warning' };
                    (state.tasks || []).forEach(taskStatus => {
                        // Map by name (the list shows all scripts; only selected ones are tasks)
                        const cb = document.querySelector(`.review-batch-check[data-name="${CSS.escape(taskStatus.name)}"]`);
                        if (!cb) { return; }
                        const el = document.getElementById(cb.id.replace('rb-check-', 'rb-status-'));
                        if (el) {
                            el.innerHTML = `<span class="badge bg-${colours[taskStatus.status] || 'secondary'}">${escapeHtml(taskStatusLabel(taskStatus.status))}</span>`;
                            el.title = taskStatus.stats ? _formatBookStats(taskStatus.stats) : '';
                            if (taskStatus.failure_message && typeof el.insertAdjacentText === 'function') {
                                el.title = (el.title ? el.title + ' — ' : '') + taskStatus.failure_message;
                                el.insertAdjacentText('beforeend', ' ' + taskStatus.failure_message);
                            }
                        }
                    });
                    _updateReviewBatchTotals(state);
                },
                onDone: (state) => {
                    _showTaskRecoveryPanel('review-batch-recovery-panel', 'batch_review', state,
                        t('script.review.batch.recovery-hint', 'Inspect the failed books and retry the batch.'));
                    notifyJobDone('batch_review', '', 'finished', state);
                    document.getElementById('btn-review-batch-start').disabled = false;
                    refreshReviewRestart();
                    document.getElementById('btn-pause-batch-review').style.display = 'none';
                    document.getElementById('btn-cancel-batch-review').style.display = 'none';
                    const outcome = getBatchOutcome(state.tasks || []);
                    const stateLabel = outcome.complete ? t('script.review.batch.state.complete', 'complete') : state.status === 'cancelled' || outcome.cancelled ? t('script.review.batch.state.stopped', 'stopped') : t('script.review.batch.state.incomplete', 'incomplete');
                    const tone = outcome.complete ? 'text-success' : 'text-warning';
                    document.getElementById('review-batch-status-msg').innerHTML =
                        `<span class="${tone}">${escapeHtml(t('script.review.batch.finished', 'Batch review {state}: {completed} completed, {failed} failed, {cancelled} cancelled, {unfinished} unfinished.', {state: stateLabel, completed: outcome.completed, failed: outcome.failed, cancelled: outcome.cancelled, unfinished: outcome.unfinished}))}</span>`;
                }
            });
        }

        // --- Persona Generation ---
        function toggleAdvancedPersonaOptions() {
            const advanced = document.getElementById('advanced-persona-toggle');
            const options = document.getElementById('advanced-persona-options');
            if (advanced && options) {
                options.style.display = advanced.checked ? 'flex' : 'none';
            }
            if (window._voicesByName) { refreshVoicesScope(); }
        }

        function getPersonaContextLines() {
            const select = document.getElementById('persona-context-lines');
            const custom = document.getElementById('persona-context-custom');
            const raw = select && select.value === 'custom' ? custom?.value : select?.value;
            return Math.max(1, Math.min(parseInt(raw || '10', 10) || 10, 200));
        }

        function onPersonaContextChange() {
            const select = document.getElementById('persona-context-lines');
            const custom = document.getElementById('persona-context-custom');
            if (custom) {
                custom.style.display = select && select.value === 'custom' ? '' : 'none';
            }
        }

        // Which characters Generate Personas / Suggest LoRA Voices act on (#602).
        // "new" = the ones /api/voices reports as persona_pending (no entry in
        // voice_config.json); "all" re-rolls every persona and preview, so it
        // offers to save the current voices to the library first.
        function _voicesScopeState() {
            const rows = Object.values(window._voicesByName || {});
            const advanced = !!document.getElementById('advanced-persona-toggle')?.checked;
            const isPending = voice => voice.persona_pending || (advanced && voice.persona_states_pending);
            const pending = rows.filter(isPending).map(v => v.name);
            const have = rows.filter(v => !v.persona_pending ||
                Object.keys(v.config?.versions || {}).length > 0).map(v => v.name);
            return { pending, have, total: rows.length };
        }

        function refreshVoicesScope() {
            const select = document.getElementById('voices-scope');
            if (!select) { return; }
            const { pending, have, total } = _voicesScopeState();
            select.options[0].textContent = t('voice.scope.pending', 'Only characters without a voice yet ({count})', {count: pending.length});
            select.options[1].textContent = t('voice.scope.all', 'All characters (regenerate {count})', {count: total});
            if (!select.dataset.userSet) {
                select.value = (pending.length >= 1 && have.length >= 1) ? 'new' : 'all';
            }
            onVoicesScopeChange(true);
        }

        function _keepCastName() {
            if (window._selectedCast) { return window._selectedCast; }
            return getCurrentBookName('current book');
        }

        function onVoicesScopeChange(fromRefresh = false) {
            const select = document.getElementById('voices-scope');
            if (!fromRefresh) { select.dataset.userSet = '1'; }
            const { have } = _voicesScopeState();
            const wrap = document.getElementById('voices-keep-wrap');
            const show = select.value === 'all' && have.length > 0;
            wrap.style.display = show ? '' : 'none';
            if (show) { document.getElementById('voices-keep-cast').textContent = _keepCastName(); }
        }

        function voicesScopeIsNew() {
            return (document.getElementById('voices-scope')?.value || 'all') === 'new';
        }

        // Before an "all characters" run: the current voices into a cast, so a
        // regenerate never silently destroys them. -> false when the save
        // failed and the run must not start.
        async function keepCurrentVoicesIfAsked() {
            const wrap = document.getElementById('voices-keep-wrap');
            const box = document.getElementById('voices-keep-in-library');
            if (!wrap || wrap.style.display === 'none' || !box.checked) { return true; }
            const { have } = _voicesScopeState();
            if (!have.length) { return true; }
            const cast = _keepCastName();
            try {
                // Only the unkeyed "Cast already exists" 409 means the cast is
                // there. A keyed 409 (a busy library) must stop the run.
                try { await API.post('/api/voice_library/casts', { name: cast, exist_ok: true }); } catch (e) { if (e.status !== 409 || e.messageKey) { throw e; } }
                const res = await API.post('/api/voice_library/save', { cast, characters: have, cast_specific: [] });
                const saved = res && res.saved;
                const savedCount = saved ? ((saved.cast?.length || 0) + (saved.shared?.length || 0)) : have.length;
                showToast(t('voice.library.saved', 'Saved {count} current voices to the library as "{cast}".', {count: savedCount, cast}), savedCount > 0 ? 'success' : 'warning');
                if (typeof loadCastLibrary === 'function') { try { await loadCastLibrary(); } catch (e) { /* display only */ } }
                return !!res;
            } catch (e) {
                showActionError(t('voice.library.save-failed', 'Not started: saving current voices to the library failed'), e, t('voice.library.save-failed-recovery', 'Check the cast library for the saved voices before starting again. Keep the save-to-library option enabled to protect the current assignments.'));
                return false;
            }
        }

        async function generatePersonas() {
            if (!claimTaskStart('persona')) { return; }
            let started = false;
            const statusSpan = document.getElementById('persona-status');
            const cancelButton = document.getElementById('btn-cancel-personas');
            const advancedToggle = document.getElementById('advanced-persona-toggle');
            const batchInput = document.getElementById('persona-batch-size');
            try {
                if (!(await confirmIfRemote(t('core.remote.task.persona-generation', 'this persona generation'), true))) { return; }
                const advanced = !!(advancedToggle && advancedToggle.checked);
                const batchSize = Math.max(1, Math.min(parseInt(batchInput?.value || '40', 10) || 40, 200));
                const contextLines = getPersonaContextLines();
                const newOnly = voicesScopeIsNew();
                if (!newOnly && !(await keepCurrentVoicesIfAsked())) { return; }
                statusSpan.innerHTML = `<i class="fas fa-spinner fa-spin me-1"></i>${escapeHtml(advanced ? t('voice.persona.starting-advanced', 'Starting advanced...') : t('voice.persona.starting', 'Starting...'))}`;
                if (cancelButton) {
                    cancelButton.style.display = '';
                }
                await API.post('/api/generate_personas', { advanced, batch_size: batchSize, context_lines: contextLines, new_only: newOnly });
                started = true;
                pollPersonaStatus();
            } catch (e) {
                showActionError(t('voice.persona.start-failed', 'Failed to start persona generation'), e, t('voice.persona.start-failed-recovery', 'Check the persona task status before starting again. For an LLM refusal, use Setup → Test Connection and review the selected model.'));
                statusSpan.innerText = '';
                if (cancelButton) {
                    cancelButton.style.display = 'none';
                }
            } finally {
                if (!started) { releaseTaskStart('persona'); }
            }
        }

        async function cancelPersonas() {
            await cancelTask('/api/cancel_persona', {
                onSuccess: () => {
                    const statusSpan = document.getElementById('persona-status');
                    if (statusSpan) { statusSpan.innerText = t('core.cancel.cancelling', 'Cancelling...'); }
                },
                errorMessage: (e) => getActionErrorMessage(t('voice.persona.cancel-unconfirmed', 'Persona cancellation is unconfirmed'), e, t('voice.persona.cancel-recovery', 'Check the persona task status before cancelling again; generation may still be running.')),
                toastType: 'error',
            });
        }

        function renderPersonaRecoveryTargets() {
            const field = document.getElementById('persona-recovery-state');
            if (!field) { return; }
            const speaker = document.getElementById('persona-recovery-speaker')?.value.trim();
            const states = window._voicesByName?.[speaker]?.persona_states || [];
            const token = typeof _voiceCardsBookToken === 'undefined' ? '' : _voiceCardsBookToken;
            const previous = field.dataset.bookToken === token && field.dataset.speaker === speaker ? field.value : '';
            field.innerHTML = (states.length ? `<option value="" disabled>${escapeHtml(t('voices.recovery.choose-state', 'Choose base or state persona'))}</option>` : '')
                + `<option value="__base__" data-i18n="voices.recovery.base" data-i18n-source="Base character persona">${escapeHtml(t('voices.recovery.base', 'Base character persona'))}</option>`
                + states.map(state => `<option value="${escapeHtml(state.version_id)}">${escapeHtml(t('voices.recovery.state-option', '{gender} · {age} · state {number}', {gender: state.gender, age: state.age_group.replaceAll('_', ' '), number: state.state_number}))}</option>`).join('');
            field.value = states.length ? (previous === '__base__' || states.some(state => state.version_id === previous) ? previous : '') : '__base__';
            field.dataset.bookToken = token;
            field.dataset.speaker = speaker;
        }

        window.openStatePersonaRecovery = function openStatePersonaRecovery(button) {
            const card = button.closest('.voice-card');
            if (!card?.dataset.version) { return; }
            document.getElementById('persona-recovery-speaker').value = card.dataset.voice;
            renderPersonaRecoveryTargets();
            document.getElementById('persona-recovery-state').value = card.dataset.version;
            document.getElementById('persona-recovery-panel').open = true;
            document.getElementById('persona-recovery-json').focus();
        };

        window.recoverPersona = async function recoverPersona(resume = false) {
        const speaker = document.getElementById('persona-recovery-speaker')?.value.trim();
        const personaJson = document.getElementById('persona-recovery-json')?.value.trim();
        const status = document.getElementById('persona-recovery-status');
        if (!speaker || !personaJson) {
            if (status) { status.textContent = t('voices.recovery.required', 'Speaker and persona JSON are required.'); }
            return;
        }
        try {
            const field = document.getElementById('persona-recovery-state');
            const selected = field?.value;
            const states = window._voicesByName?.[speaker]?.persona_states || [];
            if (field && states.length && !selected) { throw new Error('Choose the base persona or the exact character state to recover.'); }
            const state = selected && selected !== '__base__' ? states.find(state => state.version_id === selected) : null;
            if (selected && selected !== '__base__' && !state) { throw new Error('The selected character state changed. Reload Voices.'); }
            const payload = {speaker, persona_json: personaJson, resume};
            if (state) {
                const token = field.dataset.bookToken;
                await flushVoiceSaves();
                if (!token || token !== _voiceSaveSnapshot?.book_token || field.value !== selected
                        || document.getElementById('persona-recovery-speaker').value.trim() !== speaker) {
                    throw new Error('The book or recovery target changed. Reload Voices and select the state again.');
                }
                Object.assign(payload, {state_version: state.version_id, book_token: token});
            }
            await API.post('/api/persona/recover', payload);
            if (status) { status.textContent = resume ? t('voices.recovery.validated-resumed', 'Validated and resumed.') : t('voices.recovery.validated-saved', 'Validated and saved.'); }
            await loadVoices();
            showToast(t('voices.recovery.recovered', 'Persona recovered for {speaker}.', {speaker}), 'success');
        } catch (e) {
            if (status) { status.textContent = getActionErrorMessage(t('voices.recovery.failed', 'Persona recovery failed'), e, t('voices.recovery.failed-recovery', 'Keep the pasted JSON. Check the speaker and validation details before correcting and submitting it again.')); }
            showActionError(t('voices.recovery.failed', 'Persona recovery failed'), e, t('voices.recovery.retry-recovery', 'Keep the pasted persona JSON. Check the speaker and validation details, then correct the JSON before submitting again.'));
        }
    };

    window.copyPersonaPrompt = async function copyPersonaPrompt() {
        const speaker = document.getElementById('persona-recovery-speaker')?.value.trim() || 'the character';
        const system = document.getElementById('persona-system-prompt')?.value.trim()
            || 'Return JSON only with description and ref_text.';
        const userTemplate = document.getElementById('persona-user-prompt')?.value.trim()
            || 'Create a persona for {speaker}. Return exactly {"description":"...","ref_text":"..."}.';
        const samples = document.getElementById('persona-recovery-samples')?.value.trim() || '(none provided)';
        const narration = document.getElementById('persona-recovery-narration')?.value.trim() || '(none provided)';
        const selected = document.getElementById('persona-recovery-state')?.value;
        const state = window._voicesByName?.[speaker]?.persona_states?.find(state => state.version_id === selected);
        const scope = state ? `\nUse only this state's supplied evidence: ${state.gender}, ${state.age_group}, segment ${state.state_number}.` : '';
        const prompt = `${system}\n\n${userTemplate.replaceAll('{speaker}', speaker)
            .replaceAll('{sample_lines}', samples).replaceAll('{narrator_context}', narration)
            .replaceAll('{ref_candidates}', '(No numbered list in this request: copy \'ref_text\' exactly from one character line.)')}${scope}`;
        await copyToClipboard(prompt, t('core.copy.subject-persona-prompt', 'Persona prompt'));
    };

        let personaVoiceRefreshRequest = 0;
        let personaVoiceRefreshPending = false;
        async function refreshPersonaVoiceResources(afterTask = false) {
            if (personaVoiceRefreshPending && !afterTask) { return false; }
            const request = ++personaVoiceRefreshRequest;
            const book = currentBookFilename;
            const isCurrent = () => request === personaVoiceRefreshRequest && book === currentBookFilename;
            const status = document.getElementById('persona-refresh-status');
            const retry = document.getElementById('persona-refresh-retry');
            personaVoiceRefreshPending = true;
            retry.disabled = true;
            status.textContent = t('voices.refresh.refreshing', 'Refreshing Voices after the persona task…');
            let refreshedResources = [];
            const failedResources = new Set();
            try {
                try {
                    const result = await loadVoices();
                    if (!result) { throw new Error('Voice refresh did not return a result'); }
                    refreshedResources = result.refreshedResources;
                    (result.failedResources || []).forEach(path => failedResources.add(path));
                } catch (error) {
                    failedResources.add('/api/voice_config/snapshot');
                    console.debug('voices refresh failed', error);
                }
                for (const [key, path] of [['_designedVoicesCache', '/api/voice_design/list'], ['_cloneVoicesCache', '/api/clone_voices/list']]) {
                    if (!isCurrent()) { return false; }
                    if (refreshedResources.includes(path)) { continue; }
                    try {
                        const list = await API.get(path);
                        if (!isCurrent()) { return false; }
                        if (!Array.isArray(list)) { throw new Error('Voice resource list is malformed'); }
                        window[key] = list;
                        failedResources.delete(path);
                    } catch (error) {
                        failedResources.add(path);
                        console.debug('persona voice resource refresh failed', error);
                    }
                }
                if (!isCurrent()) { return false; }
                const complete = failedResources.size === 0;
                status.textContent = complete ? ''
                    : t('voices.refresh.incomplete', 'The persona task has ended, but Voices or its reference lists could not be fully refreshed. Previously loaded lists are kept. Check that Alexandria is running, then retry the Voices refresh; this does not regenerate personas.');
                retry.hidden = complete;
                return complete;
            } finally {
                if (request === personaVoiceRefreshRequest) {
                    personaVoiceRefreshPending = false;
                    retry.disabled = false;
                    if (book !== currentBookFilename) {
                        status.textContent = t('voices.refresh.book-changed', 'The book changed during the Voices refresh. Review the current book, then retry the Voices refresh.');
                        retry.hidden = false;
                    }
                }
            }
        }

        async function pollPersonaStatus() {
            claimTaskStart('persona');
            const logEl = document.getElementById('voices-logs');
            const renderLogs = createTaskLogRenderer(logEl);
            const statusSpan = document.getElementById('persona-status');
            const cancelButton = document.getElementById('btn-cancel-personas');
            _startPolling('persona', () => API.get('/api/status/persona', {timeoutMs: 10000}), {
                intervalMs: 1500,
                doneCheck: status => !status.running,
                onTick: status => {
                    const advanced = !!(document.getElementById('advanced-persona-toggle')?.checked);
                    renderManualRequest(status, 'persona');
                    statusSpan.innerText = status.ownership_unconfirmed ? getTaskOwnershipMessage(status)
                        : status.running ? (advanced ? t('voices.status.running-advanced', 'Advanced running...') : t('voices.status.running', 'Running...')) : t('voices.status.finished', 'Finished');
                    if (cancelButton) {
                        cancelButton.style.display = status.running ? '' : 'none';
                    }
                    renderLogs(status);
                },
                onDone: async (status) => {
                    releaseTaskStart('persona');
                    notifyJobDone('persona', '', 'finished', status);
                    renderManualRequest({ running: false }, 'persona');
                    const failed = isTaskFailed(status);
                    const recoveryPanel = document.getElementById('persona-recovery-panel');
                    const recoveryStatus = document.getElementById('persona-recovery-status');
                    if (failed) {
                        if (recoveryPanel) { recoveryPanel.open = true; }
                        const recoveryContext = document.getElementById('persona-recovery-context');
                        const lastLog = (status.logs || []).filter(Boolean).slice(-1)[0] || 'Unknown persona-generation error';
                        if (recoveryContext) {
                            recoveryContext.textContent = t('voices.recovery.stage-error', 'Stage: persona generation · Error: {error} · Next action: paste validated persona JSON below, then resume.', {error: lastLog});
                            recoveryContext.style.display = '';
                        }
                        if (recoveryStatus) {
                            recoveryStatus.textContent = t('voices.recovery.stopped', 'Persona generation stopped with an error. Copy the prompt, paste validated JSON, and resume manually.');
                        }
                    }
                    const refreshed = await refreshPersonaVoiceResources(true);
                    showToast(failed ? t('voices.persona.stopped-toast', 'Persona generation stopped; manual recovery is available.')
                        : refreshed ? t('voices.persona.ended-refreshed', 'Persona task ended. Voices refreshed.') : t('voices.persona.ended-refresh-needed', 'Persona task ended; the Voices refresh needs attention.'), failed || !refreshed ? 'warning' : 'success');
                    statusSpan.innerText = '';
                    if (cancelButton) {
                        cancelButton.style.display = 'none';
                    }
                }
            });
        }

        // --- Voices Tab ---
        const AVAILABLE_VOICES = ["Aiden", "Dylan", "Eric", "Ono_anna", "Ryan", "Serena", "Sohee", "Uncle_fu", "Vivian"];

        function getVoiceCandidateMarkup(candidates, activeCandidate) {
            if (candidates && !Array.isArray(candidates) && (typeof candidates !== 'object' || Object.keys(candidates).length > 0)) {
                return `<div class="small text-warning mt-2" role="status">${escapeHtml(t('voice.candidate.damaged', 'Saved voices on this card are damaged. Restore voice_config.json from a backup before editing this character.'))}</div>`;
            }
            const valid = Array.isArray(candidates) ? candidates.filter(candidate => !!candidate && typeof candidate === 'object' && !Array.isArray(candidate)) : [];
            return valid.length ? `<div class="small mt-2"><strong>${t('voice.candidate.saved-title', 'Saved candidates')}</strong>${getCandidatesNewestFirst(valid).map(candidate => `<div class="d-flex align-items-center gap-1 mt-1"><span class="text-truncate" title="${escapeHtml(candidate.candidate_id || '')}">${escapeHtml(getCandidateLabel(candidate))}${candidate.rank ? ` · #${candidate.rank}` : ''}${candidate.type === 'clone' && candidate.ref_text ? ` · “${escapeHtml(String(candidate.ref_text).slice(0, 40))}${String(candidate.ref_text).length > 40 ? '…' : ''}”` : ''}</span>${getCandidateAudioUrl(candidate) ? `<button class="btn btn-sm btn-outline-primary py-0 candidate-play" type="button" data-label="${escapeHtml(getCandidateLabel(candidate))}" aria-label="${escapeHtml(t('voice.candidate.play-aria', 'Play candidate {candidate}', {candidate: getCandidateLabel(candidate)}))}" onclick="toggleCandidatePlayback(this, ${getInlineStringArgument(candidate.candidate_id || '')})"><i class="fas fa-play"></i></button>` : ''}<button class="btn btn-sm ${candidate.favorite ? 'btn-warning' : 'btn-outline-warning'} py-0" type="button" data-voice-focus-key="${escapeHtml('candidate-favorite:' + (candidate.candidate_id || ''))}" aria-label="${escapeHtml(candidate.favorite ? t('voice.candidate.unfavourite-aria', 'Unfavourite candidate {candidate}', {candidate: candidate.candidate_id || ''}) : t('voice.candidate.favourite-aria', 'Favourite candidate {candidate}', {candidate: candidate.candidate_id || ''}))}" onclick="favoriteVoiceCandidate(this, ${getInlineStringArgument(candidate.candidate_id || '')}, ${candidate.favorite ? 'false' : 'true'})">★</button>${candidate.candidate_id && candidate.candidate_id === activeCandidate ? `<button class="btn btn-sm btn-success py-0" type="button" disabled aria-label="${escapeHtml(t('voice.candidate.in-use-aria', 'Candidate {candidate} is in use', {candidate: candidate.candidate_id}))}">${t('voice.candidate.in-use', 'In use')}</button>` : `<button class="btn btn-sm btn-outline-success py-0" type="button" aria-label="${escapeHtml(t('voice.candidate.use-aria', 'Use candidate {candidate}', {candidate: candidate.candidate_id || ''}))}" onclick="selectVoiceCandidate(this, ${getInlineStringArgument(candidate.candidate_id || '')})">${t('voice.candidate.use', 'Use')}</button>`}<button class="btn btn-sm btn-outline-danger py-0" type="button" aria-label="${escapeHtml(t('voice.candidate.delete-aria', 'Delete candidate {candidate}', {candidate: candidate.candidate_id || ''}))}" onclick="deleteVoiceCandidate(this, ${getInlineStringArgument(candidate.candidate_id || '')})">×</button></div>`).join('')}</div>` : '';
        }

        // Newest first (#1300). Candidates are stored in saving order, so the list
        // is reversed - except that a run of ranked suggestions (auto-suggest
        // saves #1..#n together) keeps its rank order; a rank that does not grow
        // starts a new run, so two suggestion batches never merge.
        function getCandidatesNewestFirst(candidates) {
            const runs = [];
            for (const candidate of candidates) {
                const run = runs[runs.length - 1];
                const previous = run ? run[run.length - 1] : null;
                if (candidate.rank && previous && previous.rank && candidate.rank > previous.rank) {
                    run.push(candidate);
                } else {
                    runs.push([candidate]);
                }
            }
            return runs.reverse().flat();
        }

        // #1298: a saved candidate reads as when it was saved, biggest unit first
        // (design-YYYYMMDD-HHMMSS, local time). Its id stays the identity and
        // shows on hover; a candidate saved before times were kept shows its id.
        function getCandidateLabel(candidate) {
            const id = candidate.candidate_id || '';
            const saved = candidate.saved_at ? new Date(candidate.saved_at) : null;
            if (!saved || Number.isNaN(saved.getTime())) {
                return id;
            }
            const two = number => String(number).padStart(2, '0');
            const prefix = id.includes('-') ? id.slice(0, id.indexOf('-')) : 'design';
            return `${prefix}-${saved.getFullYear()}${two(saved.getMonth() + 1)}${two(saved.getDate())}`
                + `-${two(saved.getHours())}${two(saved.getMinutes())}${two(saved.getSeconds())}`;
        }

        // #1299: what a saved candidate sounds like - its reference audio, or a
        // LoRA adapter's preview. null when there is nothing to play.
        function getCandidateAudioUrl(candidate) {
            if (candidate.ref_audio) {
                return getLocalAudioUrl(String(candidate.ref_audio), Date.now());
            }
            const adapterId = candidate.adapter_id || candidate.candidate_id;
            const model = (candidate.type === 'lora' || candidate.type === 'builtin_lora') ? getLoraModelsById().get(adapterId) : null;
            return model && model.preview_audio_url ? model.preview_audio_url : null;
        }

        function getLibraryVoiceReference(refAudio) {
            const path = String(refAudio || '').replace(/\\/g, '/').replace(/^(?:\.\/)+/, '');
            for (const [type, directory, voices] of [
                ['clone', 'clone_voices', window._cloneVoicesCache || []],
                ['design', 'designed_voices', window._designedVoicesCache || []],
            ]) {
                const voice = voices.find(v => path === `${directory}/${v.filename}`);
                if (voice) { return {type, id: voice.id}; }
            }
            return null;
        }

        // One look for every Voices-tab preview button: Stop and the solid
        // colour while playing, Play and the outline colour otherwise.
        window.setVoicePreviewButton = function setVoicePreviewButton(button, playing, label, colour) {
            button.innerHTML = playing ? '<i class="fas fa-stop"></i>' : '<i class="fas fa-play"></i>';
            button.setAttribute('aria-label', label);
            button.classList.toggle('btn-' + colour, playing);
            button.classList.toggle('btn-outline-' + colour, !playing);
        };

        function setCandidatePlayButton(button, playing) {
            window.setVoicePreviewButton(button, playing, playing
                ? t('voice.candidate.stop-aria', 'Stop candidate {candidate}', {candidate: button.dataset.label})
                : t('voice.candidate.play-aria', 'Play candidate {candidate}', {candidate: button.dataset.label}), 'primary');
        }

        // One voice preview plays at a time on the Voices tab: a saved
        // candidate or a voice card's reference recording (#1933). Pressing the
        // playing button stops it, pressing another stops it and starts that
        // one, and the end of the audio turns the button back to Play.
        // getUrl runs after any stop; render(button, playing) draws the button.
        window.toggleVoicePreviewPlayback = async function toggleVoicePreviewPlayback(button, getUrl, render, failureMessage) {
            const current = window._voicePreviewPlayback;
            if (current) {
                stopVoicePreviewPlayback(current);
                if (current.button === button) {
                    return;
                }
            }
            const url = getUrl();
            if (!url) {
                return;
            }
            const audio = new Audio(url);
            const playback = {audio, button, render, stopped: false};
            window._voicePreviewPlayback = playback;
            render(button, true);
            const finish = () => {
                if (window._voicePreviewPlayback === playback) {
                    window._voicePreviewPlayback = null;
                    render(button, false);
                }
            };
            audio.addEventListener('ended', finish);
            try {
                await audio.play();
            } catch (error) {
                finish();
                // Stop pressed before the audio started aborts play(); that is
                // the user's choice, not a failure to report.
                if (!playback.stopped) {
                    showToast(failureMessage, 'warning');
                }
            }
        };

        function stopVoicePreviewPlayback(playback) {
            playback.stopped = true;
            playback.audio.pause();
            playback.render(playback.button, false);
            window._voicePreviewPlayback = null;
        }

        // A redrawn voice list or a cleared reference removes or hides the
        // playing button; stop its audio rather than leave it with no Stop.
        window.stopOrphanedVoicePreview = function stopOrphanedVoicePreview() {
            const current = window._voicePreviewPlayback;
            if (current && (!current.button.isConnected || current.button.style.display === 'none')) {
                stopVoicePreviewPlayback(current);
            }
        };

        window.toggleCandidatePlayback = function toggleCandidatePlayback(button, candidateId) {
            return window.toggleVoicePreviewPlayback(button, () => {
                const card = button.closest('.voice-card');
                const candidate = (getVoiceCardMetadata(card).candidates || [])
                    .find(item => item && item.candidate_id === candidateId);
                const url = candidate ? getCandidateAudioUrl(candidate) : null;
                if (!url) {
                    showToast(t('voice.candidate.no-audio', 'This candidate has no audio to play.'), 'warning');
                }
                return url;
            }, setCandidatePlayButton,
            t('voice.candidate.play-failed', 'Could not play this candidate. Check that Alexandria is running, then try Play again.'));
        };

        // Gender/age per line (#653): one tag per character - the most common
        // values, "ageless" when marked, and any big change in order (a time
        // skip, a gender change). Model text, so every value is escaped.
        function getTraitBadgeHtml(traits) {
            if (!traits) { return ''; }
            const label = (state) => [state.gender, state.age_group]
                .filter(value => value && value !== 'unknown').map(value => value.replace('_', ' ')).join(' · ');
            const states = (traits.states || []).map(label).filter(text => text);
            const text = states.length ? states.join(' → ') : label(traits);
            if (!text && !traits.ageless) { return ''; }
            const shown = [text, traits.ageless ? t('voice.trait.ageless', 'ageless') : ''].filter(part => part).join(' · ');
            return `<span class="badge bg-light text-dark border ms-2" title="${escapeHtml(t('voice.trait.title', 'Model-inferred from {lines} script lines; review against the source', {lines: Number(traits.lines) || 0}))}">${escapeHtml(t('voice.trait.label', 'Script estimate: {traits}', {traits: shown}))}</span>`;
        }


        function getVoiceCardMetadata(card) {
            const base = window._voicesByName?.[card.dataset.voice]?.config || {};
            return card.dataset.version ? (base.versions?.[card.dataset.version] || {}) : base;
        }

        function getVoiceCardKey(card) {
            return card.dataset.voice + (card.dataset.version ? '::' + card.dataset.version : '');
        }

        function getVoiceCardDescription(card) {
            const type = card.querySelector('.voice-type:checked')?.value || 'design';
            const field = type === 'design' ? '.design-description' : type === 'clone' ? '.persona-description' : null;
            return (field ? card.querySelector(field)?.value : null) ?? getVoiceCardMetadata(card).description ?? '';
        }

        // The one check before any state-card request: pending saves are
        // flushed, and the book and card are still the ones the user acted on
        // (the token is read when the action starts). Never a silent return.
        async function ensureStateCardCurrent(card, token = _voiceCardsBookToken) {
            await flushVoiceSaves();
            if (!token || token !== _voiceSaveSnapshot?.book_token || card?.isConnected === false) {
                throw new Error('The book or state card changed. Reload Voices before trying again.');
            }
            return token;
        }

        async function sendVoiceTarget(method, control, path, payload = {}) {
            const card = control.closest('.voice-card');
            if (!card?.dataset.version) { return method === 'del' ? API.del(path) : API.post(path, payload); }
            const token = await ensureStateCardCurrent(card);
            if (method === 'del') {
                return API.del(`${path}?version_id=${encodeURIComponent(card.dataset.version)}&book_token=${encodeURIComponent(token)}`);
            }
            return API.post(path, {...payload, version_id: card.dataset.version, book_token: token});
        }

        async function postVoiceTarget(control, path, payload = {}) { return sendVoiceTarget('post', control, path, payload); }

        async function deleteVoiceTarget(control, path) { return sendVoiceTarget('del', control, path); }

        // Stale or pending state cards keep only the controls marked
        // data-stale-allowed (generate / recover); a marker, not handler names.
        function disableStaleCardControls(markup) {
            return markup.replace(/<(input|select|textarea|button)\b([^>]*)>/g, (tag, kind, attributes) =>
                (/\sdata-stale-allowed(\s|=|$)/.test(attributes) ? tag : `<${kind}${attributes} disabled>`));
        }

        function getStateVoiceCardsMarkup(voices, bookId = window._voiceRosterBookToken || '') {
            let index = 0;
            return voices.map(voice => {
                const base = createVoiceCard(voice, index++, bookId);
                if (!voice.persona_states?.length) { return base; }
                const states = voice.persona_states.map(state => {
                    const config = voice.config?.versions?.[state.version_id] || {};
                    const label = t('voice.state.card-label', '{name} ({gender} · {age}) — state {number}', {name: voice.name, gender: state.gender, age: state.age_group.replaceAll('_', ' '), number: state.state_number});
                    const stale = state.current !== true;   // the server's rule (#1040 review C37)
                    const markup = createVoiceCard({...voice, version_id: state.version_id, display_name: label,
                        config, state_stale: stale, state_line_count: state.line_count, traits: null, persona_states: voice.persona_states}, index++, bookId);
                    // Generate the persona first; pending/stale forms cannot publish invented versions.
                    return stale ? disableStaleCardControls(markup) : markup;
                }).join('');
                return `<div class="voice-character-group" data-voice="${escapeHtml(voice.name)}"><details class="mb-3 voice-base-details"><summary>${escapeHtml(t('voice.state.base-summary', '{name}: base voice and manual versions', {name: voice.name}))}</summary>${base}</details>${states}</div>`;
            }).join('');
        }


        function setVoiceReviewVisibility(shown, persist = true) {
            document.getElementById('voices-tab')?.classList.toggle('voice-reviews-hidden', !shown);
            const toggle = document.getElementById('voices-show-reviews');
            if (toggle) { toggle.checked = shown; }
            if (persist) {
                try { localStorage.setItem('alex-voice-reviews-shown', String(shown)); } catch (error) {}
            }
        }

        function restoreVoiceReviewVisibility() {
            let shown = true;
            try { shown = localStorage.getItem('alex-voice-reviews-shown') !== 'false'; } catch (error) {}
            setVoiceReviewVisibility(shown, false);
        }

        function getVoiceReviewButtonsMarkup(config) {
            const actions = [
                ['approved', uiMessageMarkup('voice.card.approve-persona', 'Approve persona'), uiMessageMarkup('voice.card.approve-voice', 'Approve voice'), uiMessageMarkup('voice.card.persona-approved', 'Persona approved'), uiMessageMarkup('voice.card.voice-approved', 'Voice approved')],
                ['reviewed', uiMessageMarkup('voice.card.review-persona', 'Review persona'), uiMessageMarkup('voice.card.review-voice', 'Review voice'), uiMessageMarkup('voice.card.persona-reviewed', 'Persona reviewed'), uiMessageMarkup('voice.card.voice-reviewed', 'Voice reviewed')],
                ['rejected', uiMessageMarkup('voice.card.reject-persona', 'Reject persona'), uiMessageMarkup('voice.card.reject-voice', 'Reject voice'), uiMessageMarkup('voice.card.persona-rejected', 'Persona rejected'), uiMessageMarkup('voice.card.voice-rejected', 'Voice rejected')],
            ];
            return actions.map(([status, personaLabel, voiceLabel, personaState, voiceState]) =>
                ['persona', 'voice'].map((side, index) => {
                    const pressed = config[`${side}_status`] === status;
                    const label = pressed ? [personaState, voiceState][index] : [personaLabel, voiceLabel][index];
                    return `<button class="btn btn-sm voice-review-button" type="button" data-review-status="${status}" data-review-side="${side}" aria-pressed="${pressed}" onclick="setVoiceApproval(this, '${side}_status', '${status}')">${label}</button>`;
                }).join('')
            ).join('');
        }

        function getVoiceReviewStatusLabel(status) {
            if (status === 'unreviewed') { return t('voice.card.review-unreviewed', 'unreviewed'); }
            if (status === 'unassigned') { return t('voice.card.review-unassigned', 'unassigned'); }
            if (status === 'assigned') { return t('voice.review.assigned', 'assigned'); }
            if (status === 'generated') { return t('voice.review.generated', 'generated'); }
            if (status === 'reviewed') { return t('voice.review.reviewed', 'reviewed'); }
            if (status === 'approved') { return t('voice.review.approved', 'approved'); }
            if (status === 'rejected') { return t('voice.review.rejected', 'rejected'); }
            return t('voice.review.unknown', 'Unknown status');
        }

        function getVoiceReviewText(persona, voice) {
            return t('voice.card.review-line', 'Persona review: {persona} \u00b7 Voice review: {voice}', {
                persona: getVoiceReviewStatusLabel(persona), voice: getVoiceReviewStatusLabel(voice)});
        }

        function getVoiceReviewSupportText(persona, voice) {
            return t('voice.review.saved-values', 'Saved status values: persona={persona}; voice={voice}', {persona, voice});
        }

        function getVoiceLineCountText(count, state) {
            const one = pluralForm(count) === 'one';
            if (state) {
                return {
                    text: one ? t('voice.card.state-lines-one', '{count} line in this state', {count}) : t('voice.card.state-lines', '{count} lines in this state', {count}),
                    title: one ? t('voice.card.state-lines-title-one', '{count} line spoken in this state', {count}) : t('voice.card.state-lines-title', '{count} lines spoken in this state', {count}),
                };
            }
            return {
                text: one ? t('voice.card.lines-one', '{count} line', {count}) : t('voice.card.lines', '{count} lines', {count}),
                title: one ? t('voice.card.lines-title-one', '{count} line in this book', {count}) : t('voice.card.lines-title', '{count} lines in this book', {count}),
            };
        }

        function getVoiceLineCountMarkup(count, state = false) {
            const message = getVoiceLineCountText(count, state);
            return `<span class="badge bg-secondary ms-2 voice-line-count" data-line-count="${count}" data-state-count="${state}" title="${escapeHtml(message.title)}">${escapeHtml(message.text)}</span>`;
        }

        function renderVoiceLocaleChrome() {
            for (const node of document.querySelectorAll('.chunk-status-label')) {
                node.textContent = chunkStatusLabel(node.getAttribute('data-status'));
            }
            for (const node of document.querySelectorAll('.voice-state-needs-generation')) {
                node.textContent = t('voice.card.state-needs-generation', 'State persona needs generation for the current script.');
            }
            for (const node of document.querySelectorAll('.voice-review-actions')) {
                const persona = node.getAttribute('data-persona-status');
                const voice = node.getAttribute('data-voice-status');
                node.setAttribute('aria-label', t('voice.card.approval-group', 'Approval status'));
                node.setAttribute('aria-description', getVoiceReviewText(persona, voice));
                node.title = getVoiceReviewSupportText(persona, voice);
            }
            for (const node of document.querySelectorAll('.voice-line-count')) {
                const message = getVoiceLineCountText(Number(node.getAttribute('data-line-count')), node.getAttribute('data-state-count') === 'true');
                node.textContent = message.text;
                node.title = message.title;
            }
            for (const node of document.querySelectorAll('.voice-seed-proposal')) {
                node.textContent = t('voice.seed.proposal', '{name}: proposed seed {seed}', {name: node.getAttribute('data-name'), seed: node.getAttribute('data-seed')});
            }
        }

        function getVoiceSectionStorageKey(bookId) {
            return 'alex-voice-sections:' + encodeURIComponent(bookId);
        }

        const VOICE_SECTION_LIMITS = {books: 20, sections: 1000};

        function getVoiceSectionId(speaker, version) {
            return JSON.stringify([speaker, version || '', 'persona-review']);
        }

        function ensureVoiceSectionState(bookId) {
            if (!bookId) { return {sections: {}, updatedAt: 0}; }
            if (!window._voiceSectionStates) { window._voiceSectionStates = new Map(); }
            let state = window._voiceSectionStates.get(bookId);
            if (!state) {
                state = {sections: {}, updatedAt: 0};
                try { const stored = JSON.parse(window.localStorage.getItem(getVoiceSectionStorageKey(bookId)));
                    if (stored?.sections && typeof stored.sections === 'object' && !Array.isArray(stored.sections)) {
                        state.sections = Object.fromEntries(Object.entries(stored.sections)
                            .filter(([, open]) => typeof open === 'boolean').slice(-VOICE_SECTION_LIMITS.sections));
                    }
                } catch (error) { console.warn?.('Could not read voice section state.', error); }
            }
            window._voiceSectionStates.delete(bookId);
            window._voiceSectionStates.set(bookId, state);
            while (window._voiceSectionStates.size > VOICE_SECTION_LIMITS.books) {
                window._voiceSectionStates.delete(window._voiceSectionStates.keys().next().value);
            }
            return state;
        }

        function isVoiceSectionOpen(bookId, speaker, version) {
            return window._voiceSectionStates?.get(bookId)?.sections[getVoiceSectionId(speaker, version)] ?? true;
        }

        function saveVoiceSectionStates(bookId, sections) {
            if (!bookId) { return; }
            const state = ensureVoiceSectionState(bookId);
            state.sections = Object.fromEntries(Object.entries(sections)
                .filter(([, open]) => typeof open === 'boolean').slice(-VOICE_SECTION_LIMITS.sections));
            state.updatedAt = Date.now();
            let keys = [];
            let migrated = false;
            try { keys = Array.from({length: window.localStorage.length}, (_, index) => window.localStorage.key(index)); migrated = window.localStorage.getItem('alex-voice-sections-migrated') === 'true';
            } catch (error) { console.warn?.('Could not persist voice section state.', error); return; }
            if (!migrated) {
                for (const key of keys) {
                    if (!key?.startsWith('alex-voice-section-collapsed-')) { continue; }
                    try { window.localStorage.removeItem(key); } catch (error) { console.warn?.('Could not persist voice section state.', error); return; }
                }
                try { window.localStorage.setItem('alex-voice-sections-migrated', 'true'); } catch (error) { console.warn?.('Could not persist voice section state.', error); return; }
            }
            const currentKey = getVoiceSectionStorageKey(bookId);
            const books = [];
            for (const key of keys) {
                if (!key?.startsWith('alex-voice-sections:') || key === currentKey) { continue; }
                let updatedAt = 0;
                try { updatedAt = Number(JSON.parse(window.localStorage.getItem(key))?.updatedAt) || 0; } catch (error) { }
                books.push({key, updatedAt});
            }
            books.sort((left, right) => right.updatedAt - left.updatedAt);
            for (const book of books.slice(VOICE_SECTION_LIMITS.books - 1)) {
                try { window.localStorage.removeItem(book.key); } catch (error) { console.warn?.('Could not persist voice section state.', error); return; }
            }
            try { window.localStorage.setItem(currentKey, JSON.stringify(state)); } catch (error) { console.warn?.('Could not persist voice section state.', error); }
        }

        function pruneVoiceSectionStates(bookId, voices) {
            const live = new Set();
            for (const voice of voices) {
                live.add(getVoiceSectionId(voice.name, voice.version_id));
                for (const state of voice.persona_states || []) { live.add(getVoiceSectionId(voice.name, state.version_id)); }
            }
            const state = ensureVoiceSectionState(bookId);
            saveVoiceSectionStates(bookId, Object.fromEntries(Object.entries(state.sections).filter(([key]) => live.has(key))));
        }

        function saveVoiceSectionState(details) {
            if (!details.isConnected) { return; }
            const card = details.closest('.voice-card');
            details.querySelector('summary').setAttribute('aria-expanded', String(details.open));
            const bookId = card?.dataset.voiceSectionBook;
            if (!bookId) { return; }
            const state = ensureVoiceSectionState(bookId);
            const key = getVoiceSectionId(card.dataset.voice, card.dataset.version);
            if ((state.sections[key] ?? true) === details.open) { return; }
            delete state.sections[key];
            state.sections[key] = details.open;
            saveVoiceSectionStates(bookId, state.sections);
        }

        function setVoiceSectionsOpen(open) {
            for (const details of document.querySelectorAll('#voices-list .voice-card-advanced')) {
                details.open = open;
                saveVoiceSectionState(details);
            }
        }

        function createVoiceCard(voice, index, bookId = window._voiceRosterBookToken || '') {
            const roster = ensureVoiceRosterCache();
            const config = voice.config || {};
            // Saved changes outlive the detected states when the script changes, and
            // this panel is the only place to clear them (#3413).
            const states = voice.traits?.states || [];
            const savedChanges = Array.isArray(config.version_timeline) ? config.version_timeline : [];
            const changeCount = states.length > 1 ? states.length - 1 : savedChanges.length;
            const label = voice.display_name || voice.name;
            const voiceType = config.type || 'custom';
            const reference = getLibraryVoiceReference(config.ref_audio);
            const customVoices = config.voice && !AVAILABLE_VOICES.includes(config.voice)
                ? [config.voice, ...AVAILABLE_VOICES] : AVAILABLE_VOICES;

            const ready = !!config.ready;
            ensureVoiceSectionState(bookId);
            const sectionOpen = isVoiceSectionOpen(bookId, voice.name, voice.version_id);
            return `
                <div class="card voice-card mb-3${ready ? ' border-success' : ''}" data-voice="${escapeHtml(voice.name)}" data-version="${escapeHtml(voice.version_id || '')}" data-voice-section-book="${escapeHtml(bookId)}" data-has-states="${voice.persona_states?.length ? '1' : '0'}" data-ready="${ready ? '1' : '0'}">
                    <div class="card-body">
                        <div class="row">
                            <div class="col-md-3">
                                <h5 class="card-title">${escapeHtml(label)} ${voice.reserved_role === 'system' ? `<span class="badge bg-secondary ms-2" title="${escapeHtml(getFieldHelpText(FIELD_HELP['tp-bracket-roles'], 'tp-bracket-roles'))}">${uiMessageMarkup('voice.card.system-role', 'System voice')}</span>` : ''}${getEffectiveVoiceAlias(config) ? `<span class="badge bg-info ms-2" title="${escapeHtml(t('voice.card.alias-of', 'Alias of {alias}', {alias: getEffectiveVoiceAlias(config)}))}">${escapeHtml(getEffectiveVoiceAlias(config))}</span>` : ''}${(!voice.version_id && window._lineCounts && window._lineCounts[voice.name] != null) ? getVoiceLineCountMarkup(window._lineCounts[voice.name]) : ''}${(voice.version_id && Number.isInteger(voice.state_line_count)) ? getVoiceLineCountMarkup(voice.state_line_count, true) : ''}${getTraitBadgeHtml(voice.traits)}</h5>
                                <div class="form-check form-switch small">
                                    <input class="form-check-input voice-ready" aria-label="${escapeHtml(t('voice.card.ready-aria', 'Ready for audio generation for {name}', {name: label}))}" type="checkbox" id="voice-ready-${index}" ${ready ? 'checked' : ''} onchange="onVoiceReadyChange(this)">
                                    <label class="form-check-label" for="voice-ready-${index}">${uiMessageMarkup('voice.card.ready', 'Ready')}</label>
                                </div>
                                <p class="small voice-next-step">${config.ready ? uiMessageMarkup('voices.essential.ready', 'Ready is explicitly selected. Review persona and voice approvals separately.') : uiMessageMarkup('voices.essential.next', 'Next: pick a voice, listen, then mark Ready.')}</p>
                                <details class="voice-card-advanced workflow-disclosure" ${sectionOpen ? 'open' : ''} ontoggle="saveVoiceSectionState(this)">
                                    <summary data-voice-focus-key="persona-review" aria-expanded="${sectionOpen}">${uiMessageMarkup('voices.card.advanced', 'Persona review, versions, design and aliases')}</summary>
                                <button class="btn btn-sm btn-outline-primary mt-1" type="button" data-stale-allowed aria-label="${escapeHtml(t('voice.card.regenerate-aria', 'Regenerate persona for {name}', {name: label}))}" onclick="regeneratePersona(this)"><i class="fas fa-rotate me-1"></i>${uiMessageMarkup('voice.card.regenerate', 'Regenerate persona')}</button>
                                <button class="btn btn-sm btn-outline-primary mt-1" type="button" aria-label="${escapeHtml(t('voice.card.age-version-aria', 'Generate age version for {name}', {name: label}))}" onclick="generateAgeVersion(this)" ${voice.version_id ? 'hidden' : ''}><i class="fas fa-person-circle-plus me-1"></i>${uiMessageMarkup('voice.card.age-version', 'Generate age version')}</button>
                                <div class="input-group input-group-sm mt-1">
                                    <select class="form-select design-line-select" aria-label="${escapeHtml(t('voice.card.design-line-aria', 'Line to design the voice of {name} from', {name: label}))}" onfocus="loadDesignLines(this)"><option value="" data-i18n="voice.card.design-line-empty" data-i18n-source="Design from one of their lines…">${t('voice.card.design-line-empty', 'Design from one of their lines…')}</option></select>
                                    <input type="number" class="form-control design-count" min="1" max="100" value="1" style="max-width: 4.5rem;" title="${escapeHtml(t('voice.card.design-count-title', 'How many voices to design from the line; each is saved under Saved candidates'))}" aria-label="${escapeHtml(t('voice.card.design-count-aria', 'How many voices to design for {name}', {name: label}))}">
                                    <button class="btn btn-outline-primary" type="button" aria-label="${escapeHtml(t('voice.card.design-aria', 'Design the voice of {name} from the chosen line', {name: label}))}" onclick="designFromChosenLine(this)">${uiMessageMarkup('voice.card.design', 'Design')}</button>
                                </div>
                                ${voice.version_id ? `<button class="btn btn-sm btn-outline-secondary mt-1" type="button" data-stale-allowed aria-label="${escapeHtml(t('voice.card.recover-aria', 'Recover persona for {name}', {name: label}))}" onclick="openStatePersonaRecovery(this)">${uiMessageMarkup('voice.card.recover', 'Recover persona')}</button>` : ''}
                                ${voice.version_id ? `<button class="btn btn-sm btn-outline-danger mt-1" type="button"${config.persona_state ? ' data-stale-allowed' : ''} aria-label="${escapeHtml(t('voice.card.remove-state-aria', 'Remove saved state persona for {name}', {name: label}))}" onclick="removeStatePersona(this)">${uiMessageMarkup('voice.card.remove-state', 'Remove saved state persona')}</button>` : ''}
                                ${voice.version_id && voice.state_stale ? `<div class="small text-muted voice-state-needs-generation">${uiMessageMarkup('voice.card.state-needs-generation', 'State persona needs generation for the current script.')}</div>` : ''}
                                ${config.persona_voice_audit ? `<div class="small text-muted" title="${escapeHtml(config.persona_voice_audit.suggestion_reason || '')}">${uiMessageMarkup('voice.card.audit', 'Persona-to-voice audit: {adapter} · {persona}', {adapter: config.persona_voice_audit.voice_adapter_id || t('voice.card.audit-manual', 'manual'), persona: config.persona_voice_audit.persona_ref || t('voice.card.audit-inline', 'inline persona')})} <button class="btn btn-sm btn-link p-0" type="button" aria-label="${escapeHtml(t('voice.card.audit-edit-aria', 'Edit persona-to-voice audit for {name}', {name: label}))}" onclick="editPersonaVoiceAudit(this)">${uiMessageMarkup('voice.card.audit-edit', 'Edit')}</button></div>` : ''}
                                <div class="voice-review-actions mt-1 mb-2" data-persona-status="${escapeHtml(config.persona_status || 'unreviewed')}" data-voice-status="${escapeHtml(config.voice_status || 'unassigned')}" role="group" aria-label="${escapeHtml(t('voice.card.approval-group', 'Approval status'))}" aria-describedby="voice-approval-help" aria-description="${escapeHtml(getVoiceReviewText(config.persona_status || 'unreviewed', config.voice_status || 'unassigned'))}" title="${escapeHtml(getVoiceReviewSupportText(config.persona_status || 'unreviewed', config.voice_status || 'unassigned'))}">${getVoiceReviewButtonsMarkup(config)}</div>
                                <div class="input-group input-group-sm mt-2" ${voice.version_id ? 'hidden' : ''}>
                                    <select class="form-select voice-version-select" aria-label="${escapeHtml(t('voice.card.version-aria', 'Voice version for {name}', {name: label}))}" onchange="selectVoiceVersion(this)">
                                        <option value="" disabled data-i18n="voice.card.version-empty" data-i18n-source="Choose a saved version">${t('voice.card.version-empty', 'Choose a saved version')}</option>
                                        ${Object.entries(config.versions || {}).map(([id, version]) => `<option value="${escapeHtml(id)}" ${config.active_version === id ? 'selected' : ''}>${escapeHtml(id)}${version.age_group ? ` · ${escapeHtml(version.age_group)}` : ''}</option>`).join('')}
                                    </select>
                                    <button class="btn btn-outline-secondary" type="button" aria-label="${escapeHtml(t('voice.card.add-version-aria', 'Add voice version for {name}', {name: label}))}" onclick="addVoiceVersion(this)">${uiMessageMarkup('voice.card.add-version', 'Version')}</button>
                                </div>
                                <div class="form-text" ${voice.version_id ? 'hidden' : ''}>${uiMessageMarkup('voice.card.version-help', 'Selecting a saved version replaces the current voice settings. Save the current settings as a version first if you want to return to them later.')}</div>
                                ${changeCount ? `<div class="voice-states mt-1"><button class="btn btn-sm btn-outline-primary" type="button" aria-label="${escapeHtml(t('voice.card.voice-changes-aria', 'Load voice changes for {name}', {name: label}))}" onclick="openVoiceStates(this)"><i class="fas fa-user-clock me-1"></i>${escapeHtml(changeCount === 1 ? t('voice.card.voice-changes.one', 'Voice changes ({count} change)', {count: 1}) : t('voice.card.voice-changes.many', 'Voice changes ({count} changes)', {count: changeCount}))}</button><div class="form-text">${uiMessageMarkup('voice.card.voice-changes-help', 'Review which voice is used before and after each change.')}</div><div class="voice-state-rows"></div></div>` : ''}
                                <button class="btn btn-sm btn-outline-secondary mt-1" type="button" aria-label="${escapeHtml(t('voice.card.more-candidates-aria', 'Generate more voice candidates for {name}', {name: label}))}" onclick="suggestMoreVoices(this)"><i class="fas fa-wand-magic-sparkles me-1"></i>${uiMessageMarkup('voice.card.more-candidates', 'Generate more candidates')}</button>
                                <div class="saved-voice-candidates">${getVoiceCandidateMarkup(config.candidates, config.active_candidate)}</div>
                                ${voice.version_id ? `<label class="form-label small mt-1">${uiMessageMarkup('voice.card.state-seed', 'State seed')}<input class="form-control form-control-sm voice-seed" type="number" min="-1" max="4294967295" aria-label="${escapeHtml(t('voice.card.seed-aria', 'Seed for {name}', {name: label}))}" value="${escapeHtml(String(config.seed ?? '-1'))}"></label>` : ''}
                                <div class="form-text small text-muted mt-1">${uiMessageMarkup('voice.card.alias-label', 'Alias of:')}</div>
                                <select class="form-select form-select-sm alias-select mt-1" data-voice-roster="alias" data-roster-book="${escapeHtml(roster.book)}" ${voice.version_id ? 'disabled' : ''} aria-label="${escapeHtml(t('voice.card.alias-target-aria', 'Alias target for {name}', {name: label}))}">
                                    <option value="" data-i18n="voice.card.alias-none" data-i18n-source="-- None --">${t('voice.card.alias-none', '-- None --')}</option>
                                    ${renderInitialAliasOptions(voice)}
                                </select>
                                </details>
                            </div>
                            <div class="col-md-9">
                                <div class="mb-2">
                                    <div class="form-check form-check-inline">
                                        <input class="form-check-input voice-type" type="radio" name="type_${index}" value="custom" id="voice-type-${index}-custom" aria-label="${escapeHtml(t('voice.card.type.custom-aria', 'Custom voice for {name}', {name: label}))}" ${voiceType === 'custom' ? 'checked' : ''} onchange="toggleVoiceType(this)">
                                        <label class="form-check-label" for="voice-type-${index}-custom">${uiMessageMarkup('voice.card.type.custom', 'Custom voice')}</label>
                                    </div>
                                    <div class="form-check form-check-inline">
                                        <input class="form-check-input voice-type" type="radio" name="type_${index}" value="builtin_lora" id="voice-type-${index}-builtin_lora" aria-label="${escapeHtml(t('voice.card.type.builtin-lora-aria', 'Built-in LoRA voice for {name}', {name: label}))}" ${voiceType === 'builtin_lora' ? 'checked' : ''} onchange="toggleVoiceType(this)">
                                        <label class="form-check-label" for="voice-type-${index}-builtin_lora">${uiMessageMarkup('voice.card.type.builtin-lora', 'Built-in LoRA voice')}</label>
                                    </div>
                                    <div class="form-check form-check-inline">
                                        <input class="form-check-input voice-type" type="radio" name="type_${index}" value="clone" id="voice-type-${index}-clone" aria-label="${escapeHtml(t('voice.card.type.clone-aria', 'Clone voice for {name}', {name: label}))}" ${voiceType === 'clone' ? 'checked' : ''} onchange="toggleVoiceType(this)">
                                        <label class="form-check-label" for="voice-type-${index}-clone">${uiMessageMarkup('voice.card.type.clone', 'Clone voice')}</label>
                                    </div>
                                    <div class="form-check form-check-inline">
                                        <input class="form-check-input voice-type" type="radio" name="type_${index}" value="lora" id="voice-type-${index}-lora" aria-label="${escapeHtml(t('voice.card.type.lora-aria', 'LoRA voice for {name}', {name: label}))}" ${voiceType === 'lora' ? 'checked' : ''} onchange="toggleVoiceType(this)">
                                        <label class="form-check-label" for="voice-type-${index}-lora">${uiMessageMarkup('voice.card.type.lora', 'LoRA voice')}</label>
                                    </div>
                                    <div class="form-check form-check-inline">
                                        <input class="form-check-input voice-type" type="radio" name="type_${index}" value="design" id="voice-type-${index}-design" aria-label="${escapeHtml(t('voice.card.type.design-aria', 'Voice Design for {name}', {name: label}))}" ${voiceType === 'design' ? 'checked' : ''} onchange="toggleVoiceType(this)">
                                        <label class="form-check-label" for="voice-type-${index}-design">${uiMessageMarkup('voice.card.type.design', 'Voice Design')}</label>
                                    </div>
                                    <div class="form-check form-check-inline">
                                        <input class="form-check-input voice-type" type="radio" name="type_${index}" value="ensemble" id="voice-type-${index}-ensemble" aria-label="${escapeHtml(t('voice.card.type.ensemble-aria', 'Character ensemble for {name}', {name: label}))}" ${voiceType === 'ensemble' ? 'checked' : ''} onchange="toggleVoiceType(this)">
                                        <label class="form-check-label" for="voice-type-${index}-ensemble">${uiMessageMarkup('voice.card.type.ensemble', 'Character ensemble')}</label>
                                    </div>
                                </div>

                                <!-- Custom Options -->
                                <div class="custom-opts" style="display: ${voiceType === 'custom' ? 'block' : 'none'}">
                                    <div class="row g-2">
                                        <div class="col-md-6">
                                            <select class="form-select voice-select" aria-label="${escapeHtml(t('voice.card.type.custom-aria', 'Custom voice for {name}', {name: label}))}">
                                                ${customVoices.map(v => `<option value="${escapeHtml(v)}" ${config.voice === v ? 'selected' : ''}>${escapeHtml(v)}</option>`).join('')}
                                            </select>
                                        </div>
                                        <div class="col-md-6">
                                            <input type="text" class="form-control character-style" aria-label="${escapeHtml(t('voice.card.custom-style-aria', 'Custom voice style for {name}', {name: label}))}" placeholder="${escapeHtml(t('voice.card.style-placeholder', 'Character style (e.g. refined aristocratic tone, heavy Scottish accent)'))}" value="${escapeHtml(config.character_style || config.default_style || '')}">
                                            ${renderStyleTimeline(voice.name, config)}
                                        </div>
                                    </div>
                                </div>

                                <!-- Built-in LoRA Options -->
                                <div class="builtin-lora-opts" style="display: ${voiceType === 'builtin_lora' ? 'block' : 'none'}">
                                    <div class="row g-2">
                                        <div class="col-md-6">
                                            <select class="form-select builtin-lora-select" aria-label="${escapeHtml(t('voice.card.type.builtin-lora-aria', 'Built-in LoRA voice for {name}', {name: label}))}">
                                                <option value="">${t('voice.card.builtin-empty', '-- Select built-in voice --')}</option>
                                                ${(() => {
                                                    const models = (window._loraModelsCache || []).filter(m => m.builtin);
                                                    const males = models.filter(m => m.gender === 'male');
                                                    const females = models.filter(m => m.gender === 'female');
                                                    const others = models.filter(m => m.gender !== 'male' && m.gender !== 'female');
                                                    const renderOption = m => `<option value="${escapeHtml(m.id)}" ${config.adapter_id === m.id ? 'selected' : ''} ${m.downloaded === false ? 'disabled' : ''}>${m.favorite ? '★ ' : ''}${escapeHtml(m.name)}${m.downloaded === false ? ' ' + escapeHtml(t('voice.card.not-downloaded', '(not downloaded)')) : ''} — ${escapeHtml(m.description || '')}</option>`;
                                                    let html = '';
                                                    if (males.length) {
                                                        html += '<optgroup label="' + escapeHtml(t('voice.card.builtin-male', 'Male')) + '">';
                                                        html += males.map(renderOption).join('');
                                                        html += '</optgroup>';
                                                    }
                                                    if (females.length) {
                                                        html += '<optgroup label="' + escapeHtml(t('voice.card.builtin-female', 'Female')) + '">';
                                                        html += females.map(renderOption).join('');
                                                        html += '</optgroup>';
                                                    }
                                                    if (others.length) {
                                                        html += '<optgroup label="' + escapeHtml(t('voice.card.builtin-other', 'Other')) + '">';
                                                        html += others.map(renderOption).join('');
                                                        html += '</optgroup>';
                                                    }
                                                    return html + getSavedAdapterOption(voiceType === 'builtin_lora' ? config.adapter_id : '', models);
                                                })()}
                                            </select>
                                        </div>
                                        <div class="col-md-6">
                                            <input type="text" class="form-control builtin-lora-style" aria-label="${escapeHtml(t('voice.card.builtin-style-aria', 'Built-in LoRA voice style for {name}', {name: label}))}" placeholder="Character style (e.g. refined aristocratic tone, heavy Scottish accent)" value="${escapeHtml(voiceType === 'builtin_lora' ? (config.character_style || '') : '')}">
                                        </div>
                                    </div>
                                    <small class="text-muted mt-1 d-block">${uiMessageMarkup('voice.card.builtin-download-hint', 'Grayed-out voices need to be downloaded first. Download them from the Training tab.')}</small>
                                </div>

                                <!-- Clone Options -->
                                <div class="clone-opts" style="display: ${voiceType === 'clone' ? 'block' : 'none'}">
                                    ${(typeof getTtsExternalCloneDeliveryMode === 'function' && getTtsExternalCloneDeliveryMode() === 'supported') ? '' : `<div class="form-text clone-delivery-note">${typeof getCloneDeliveryNoteMarkup === 'function' ? getCloneDeliveryNoteMarkup() : uiMessageMarkup('voice.card.clone-delivery-note', 'Clone voices ignore per-line delivery instructions.')}</div>`}
                                    <div class="row g-2 mb-2 align-items-center">
                                        <div class="col">
                                            <select class="form-select designed-voice-select" aria-label="${escapeHtml(t('voice.card.clone-reference-aria', 'Reference voice for {name}', {name: label}))}" onchange="onDesignedVoiceSelect(this)">
                                                <option value="">${t('voice.card.clone-empty', '-- Select voice or enter path manually --')}</option>
                                                ${(window._cloneVoicesCache || []).length ? `<optgroup label="${escapeHtml(t('voice.card.clone-uploaded-group', 'Uploaded Voices'))}">
                                                    ${(window._cloneVoicesCache || []).map(v => `<option value="clone:${escapeHtml(v.id)}" ${reference?.type === 'clone' && reference.id === v.id ? 'selected' : ''}>${escapeHtml(v.name)}</option>`).join('')}
                                                </optgroup>` : ''}
                                                ${(window._designedVoicesCache || []).length ? `<optgroup label="${escapeHtml(t('voice.card.clone-designed-group', 'Designed Voices'))}">
                                                    ${(window._designedVoicesCache || []).map(v => `<option value="design:${escapeHtml(v.id)}" ${reference?.type === 'design' && reference.id === v.id ? 'selected' : ''}>${escapeHtml(v.name)}</option>`).join('')}
                                                </optgroup>` : ''}
                                                <option value="__manual__" ${config.ref_audio && !reference ? 'selected' : ''}>${t('voice.card.clone-manual', 'Custom path...')}</option>
                                            </select>
                                        </div>
                                        <div class="col-auto">
                                            <button class="btn btn-sm btn-outline-primary" aria-label="${escapeHtml(t('voice.card.clone-upload-aria', 'Upload reference audio for {name}', {name: label}))}" onclick="uploadCloneVoice(this)" title="${escapeHtml(t('voice.card.clone-upload-title', 'Upload audio file'))}"><i class="fas fa-upload"></i> ${uiMessageMarkup('voice.card.clone-upload', 'Upload')}</button>
                                            <input type="file" class="clone-voice-file-input" aria-label="${escapeHtml(t('voice.card.clone-upload-aria', 'Upload reference audio for {name}', {name: label}))}" accept=".wav,.mp3,.flac,.ogg" style="display:none" onchange="handleCloneVoiceUpload(this)">
                                        </div>
                                    </div>
                                    <input type="text" class="form-control ref-text mb-2" aria-label="${escapeHtml(t('voice.card.clone-transcript-aria', 'Reference transcript for {name}', {name: label}))}" placeholder="${escapeHtml(t('voice.card.clone-transcript-placeholder', 'Reference Text'))}" value="${escapeHtml(config.ref_text || '')}">
                                    <label class="form-label small d-block w-100">${uiMessageMarkup('voice.card.clone-persona-label', 'Persona description')}<textarea class="form-control persona-description" aria-label="${escapeHtml(t('voice.card.clone-persona-aria', 'Persona description for {name}', {name: label}))}">${escapeHtml(config.description || '')}</textarea></label>
                                    <div class="input-group">
                                        <input type="text" class="form-control ref-audio" aria-label="${escapeHtml(t('voice.card.clone-path-aria', 'Reference audio path for {name}', {name: label}))}" placeholder="${escapeHtml(t('voice.card.clone-path-placeholder', 'Path to audio file'))}" value="${escapeHtml(config.ref_audio || '')}" ${reference ? 'readonly' : ''}>
                                        <button class="btn btn-sm btn-outline-secondary clone-play-btn" data-label="${escapeHtml(label)}" aria-label="${escapeHtml(t('voice.card.clone-play-aria', 'Play reference audio for {name}', {name: label}))}" onclick="playCloneVoice(this)" title="${escapeHtml(t('voice.card.clone-play-title', 'Play or stop reference audio'))}" style="display:${config.ref_audio ? 'inline-block' : 'none'}"><i class="fas fa-play"></i></button>
                                        <button class="btn btn-sm btn-outline-danger clone-delete-btn" aria-label="${escapeHtml(t('voice.card.clone-delete-aria', 'Delete uploaded reference voice for {name}', {name: label}))}" onclick="deleteCloneVoice(this)" title="${escapeHtml(t('voice.card.clone-delete-title', 'Delete uploaded voice'))}" style="display:${reference?.type === 'clone' ? 'inline-block' : 'none'}"><i class="fas fa-trash"></i></button>
                                    </div>
                                </div>

                                <!-- LoRA Options -->
                                <div class="lora-opts" style="display: ${voiceType === 'lora' ? 'block' : 'none'}">
                                    <div class="row g-2">
                                        <div class="col-md-6">
                                            <select class="form-select lora-adapter-select" aria-label="${escapeHtml(t('voice.card.lora-adapter-aria', 'Trained LoRA voice for {name}', {name: label}))}">
                                                <option value="">${t('voice.card.lora-adapter-empty', '-- Select trained adapter --')}</option>
                                                ${getSavedAdapterOption(voiceType === 'lora' ? config.adapter_id : '', window._loraModelsCache || [])}
                                                ${(window._loraModelsCache || []).map(m => `<option value="${escapeHtml(m.id)}" ${config.adapter_id === m.id ? 'selected' : ''}>${m.favorite ? '★ ' : ''}${escapeHtml(m.name)}</option>`).join('')}
                                            </select>
                                        </div>
                                        <div class="col-md-6">
                                            <input type="text" class="form-control lora-character-style" aria-label="${escapeHtml(t('voice.card.lora-style-aria', 'LoRA voice style for {name}', {name: label}))}" placeholder="${escapeHtml(t('voice.card.style-placeholder', 'Character style (e.g. refined aristocratic tone, heavy Scottish accent)'))}" value="${escapeHtml(voiceType === 'lora' ? (config.character_style || '') : '')}">
                                        </div>
                                    </div>
                                </div>

                                <div class="mb-2">
                                    <label class="form-label small" for="voice-presentation-${index}">${uiMessageMarkup('voice.card.presentation-label', 'Voice presentation (optional, user confirmed)')}</label>
                                    <input type="text" class="form-control form-control-sm voice-presentation" id="voice-presentation-${index}" maxlength="500" aria-label="${escapeHtml(t('voice.card.presentation-aria', 'Voice presentation for {name}', {name: label}))}" placeholder="${escapeHtml(t('voice.card.presentation-placeholder', 'e.g. lower, resonant female voice; soft, light male voice'))}" value="${escapeHtml(config.voice_presentation || '')}">
                                    <div class="form-text">${uiMessageMarkup('voice.card.presentation-help', 'Describe how this character should sound, separately from gender or appearance. Used by model-based voice suggestions; saving this hint does not change the assigned voice or rendered audio.')}</div>
                                </div>

                                <!-- Voice Design Options -->
                                <div class="design-opts" style="display: ${voiceType === 'design' ? 'block' : 'none'}">
                                    <input type="text" class="form-control design-description mb-1" aria-label="${escapeHtml(t('voice.card.design-description-aria', 'Base voice description for {name}', {name: label}))}" placeholder="${escapeHtml(t('voice.card.design-description-placeholder', 'Base voice description (e.g. Young strong soldier)'))}" value="${escapeHtml(config.description || '')}">
                                    <span class="text-muted small">${uiMessageMarkup('voice.card.design-instruct-note', 'Per-line instruct is appended to this description as delivery/emotion direction')}</span>
                                    <div class="mt-2">
                                        <button type="button" class="btn btn-sm btn-outline-primary" aria-label="${escapeHtml(t('voice.card.redesign-aria', 'Re-design voice for {name}', {name: label}))}" onclick="openVoiceDesignEditor(this)">
                                            <i class="fas fa-wand-magic-sparkles me-1"></i>${uiMessageMarkup('voice.card.redesign', 'Re-design Voice')}
                                        </button>
                                    </div>
                                </div>

                                <!-- Ensemble Options -->
                                <div class="ensemble-opts" style="display: ${voiceType === 'ensemble' ? 'block' : 'none'}">
                                    <div class="ensemble-members small">${ensembleMembersMarkup(voice.name, config.members)}</div>
                                    <span class="text-muted small">${uiMessageMarkup('voice.card.ensemble-help', 'Each character is voiced with whatever voice it already has, then mixed together. Clips are aligned to the longest, so this sounds like a chorus rather than exact unison.')}</span>
                                </div>
                            </div>
                        </div>
                    </div>
                </div>
            `;
        }

        // Suggest members for a compound name like "Petra and Subaru" or
        // "GOD/BUDDHA/OD LAGNA": keep the parts that are real characters.
        function suggestEnsembleMembers(name) {
            const names = window._voicesNames || [];
            const lower = new Map(names.map(n => [n.toLowerCase(), n]));
            return name.split(/\s+&\s+|\s+and\s+|\/|\s*\+\s*/i)
                .map(part => lower.get(part.trim().toLowerCase()))
                .filter(n => n && n !== name);
        }

        function ensembleMembersMarkup(name, members) {
            const names = (window._voicesNames || []).filter(n => n !== name);
            if (names.length === 0) {
                return `<div class="text-muted">${t('voice.ensemble.none', 'No other characters to combine.')}</div>`;
            }
            // Only prefill when nothing is saved yet — never override a choice.
            const selected = new Set(Array.isArray(members) ? members : suggestEnsembleMembers(name));
            return names.map(n => `
                <div class="form-check form-check-inline">
                    <input class="form-check-input ensemble-member" aria-label="${escapeHtml(t('voice.ensemble.include-aria', 'Include {member} in voices together for {name}', {member: n, name}))}" type="checkbox" value="${escapeHtml(n)}" ${selected.has(n) ? 'checked' : ''} onchange="saveVoicesDebounced()">
                    <label class="form-check-label">${escapeHtml(n)}</label>
                </div>
            `).join('');
        }

        function getSavedAdapterOption(adapterId, models) {
            if (!adapterId || models.some(model => model.id === adapterId)) { return ''; }
            return `<option value="${escapeHtml(adapterId)}" selected>${escapeHtml(t('voice.card.adapter-saved-missing', '{name} (saved, not in the current list)', {name: adapterId}))}</option>`;
        }

        function showVoiceTypeOptions(radio) {
            const card = radio.closest('.card-body');
            card.querySelector('.custom-opts').style.display = radio.value === 'custom' ? 'block' : 'none';
            card.querySelector('.builtin-lora-opts').style.display = radio.value === 'builtin_lora' ? 'block' : 'none';
            card.querySelector('.clone-opts').style.display = radio.value === 'clone' ? 'block' : 'none';
            card.querySelector('.lora-opts').style.display = radio.value === 'lora' ? 'block' : 'none';
            card.querySelector('.design-opts').style.display = radio.value === 'design' ? 'block' : 'none';
            card.querySelector('.ensemble-opts').style.display = radio.value === 'ensemble' ? 'block' : 'none';
            window.applyTtsCapabilityGuidance?.();
        }

        window.toggleVoiceType = (radio) => {
            showVoiceTypeOptions(radio);
            saveVoicesDebounced();
        };

        async function refreshVoiceMetadata() {
            const opts = (arguments[0] && typeof arguments[0] === 'object') ? arguments[0] : {};
            const expectedSelection = opts.expectedSelection || null;
            const expectedIdentityToken = opts.expectedIdentityToken || null;
            const selectionEpoch = window._bookSelectionEpoch;
            // Local context captured BEFORE any fetch (DS3074): unscoped
            // reads bind to this, never to the adopted snapshot itself.
            const capturedSelection = window._selectedUploadIdentity || null;
            const capturedPrevToken = (typeof _voiceSaveSnapshot !== 'undefined' && _voiceSaveSnapshot)
                ? _voiceSaveSnapshot.book_identity_token : null;
            const capturedFilename = currentBookFilename;
            // flushVoiceSaves refuses an ambiguous outcome at the
            // canonical queue seam (DS3014) before any read is sent.
            await flushVoiceSaves();
            const localRevision = voiceSaveQueue.getRevision();
            // CRM1402: bind this read to the snapshot/write provenance
            // captured after the flush and BEFORE the GET. A narrator
            // ACK (or a newer refresh publication) during the GET
            // replaces the global snapshot; the held response must
            // then be rejected BEFORE it can overwrite that newer
            // global. Existing snapshot/queue provenance only — no
            // new counter or controller.
            const snapshotAtReadStart = (typeof _voiceSaveSnapshot !== 'undefined' && _voiceSaveSnapshot)
                ? _voiceSaveSnapshot : null;
            const revisionAtReadStart = snapshotAtReadStart?.revision;
            const bookTokenAtReadStart = snapshotAtReadStart?.book_token;
            const rosterFilename = currentBookFilename;
            // Read deadline (DS3024): a hung snapshot GET must not leave
            // callers such as the single-voice preview busy forever. Reuses
            // the shared API._withDeadline seam; no extra controllers.
            const snapshot = await API.get('/api/voice_config/snapshot',
                {timeoutMs: 60000, timeoutMessage: t('safety.voice.snapshot_timeout', 'The voice snapshot timed out. Your voice edits are retained; try again.')});
            // CRM1401 shared local rule (ONE branch for every binding,
            // BEFORE both the generic queue guard and any server token
            // comparison): provable local epoch/filename/selection
            // supersession — including a real A->B switch, which changes
            // filename AND epoch — is classified marked-obsolete, never
            // as a visible queue/server error.
            if (window._bookSelectionEpoch !== selectionEpoch
                    || rosterFilename !== currentBookFilename
                    || (expectedSelection && window._selectedUploadIdentity !== expectedSelection)
                    || (expectedSelection && window._existingUploadSelectionPending)) {
                throw obsoleteVoiceLoadError(t('safety.voice.book_changed_refresh', 'Active book changed while refreshing voices; existing edits were preserved. Load the book again from Scripts or re-upload its source to recover.'));
            }
            // Genuine queue errors stay visible when the local context
            // is stable (filename is owned by the local rule above).
            if (voiceSaveQueue.isDirty() || localRevision !== voiceSaveQueue.getRevision()) {
                throw new Error(t('safety.voice.edits_changed_refresh', 'Voice edits changed while refreshing. Your edits are still pending; try again.'));
            }
            // CRM1402 stale-read check: a newer ACK/refresh intervened
            // during the GET (global snapshot object or its revision /
            // book-token primitives moved since the read started).
            // Reject before any global replacement below.
            if (_voiceSaveSnapshot !== snapshotAtReadStart
                    || _voiceSaveSnapshot?.revision !== revisionAtReadStart
                    || _voiceSaveSnapshot?.book_token !== bookTokenAtReadStart) {
                throw obsoleteVoiceLoadError(t('safety.voice.save_superseded', 'A newer voice save superseded this refresh; existing edits were preserved.'));
            }
            if (expectedSelection && snapshot.book_identity_token !== expectedSelection.token) {
                // Server identity mismatch (another tab switched the
                // server book; local context unchanged): visible, never
                // silenced as obsolete.
                throw new Error(t('safety.voice.book_changed_refresh', 'Active book changed while refreshing voices; existing edits were preserved. Load the book again from Scripts or re-upload its source to recover.'));
            }
            if (expectedIdentityToken && snapshot.book_identity_token !== expectedIdentityToken) {
                throw new Error(t('safety.voice.book_changed_refresh', 'Active book changed while refreshing voices; existing edits were preserved. Load the book again from Scripts or re-upload its source to recover.'));
            }
            // Unscoped binding (DS3074): with no explicit expected
            // identity, the snapshot must match the authoritative local
            // context captured before the fetch — the local selection
            // token when this tab selected a book, otherwise the
            // previously published snapshot token. Another tab's book
            // switch changes neither, so its snapshot is refused here
            // instead of silently replacing this tab's globals/cards.
            // First load (no local context) accepts, as before.
            if (!expectedSelection && !expectedIdentityToken) {
                if (capturedSelection && capturedSelection.filename === capturedFilename) {
                    if (snapshot.book_identity_token !== capturedSelection.token) {
                        throw new Error(t('safety.voice.book_changed_refresh', 'Active book changed while refreshing voices; existing edits were preserved. Load the book again from Scripts or re-upload its source to recover.'));
                    }
                } else if (capturedPrevToken) {
                    if (snapshot.book_identity_token !== capturedPrevToken) {
                        throw new Error(t('safety.voice.book_changed_refresh', 'Active book changed while refreshing voices; existing edits were preserved. Load the book again from Scripts or re-upload its source to recover.'));
                    }
                }
            }
            if (!Array.isArray(snapshot.voices) || !/^[0-9a-f]{64}$/.test(snapshot.revision) || !/^[0-9a-f]{64}$/.test(snapshot.book_token)) {
                throw new Error(t('safety.voice.invalid_snapshot', 'Invalid voice snapshot; your voice settings were not replaced.'));
            }
            // Owner fencing (CR2005/2007): a stale refresh must never
            // publish metadata after a newer loadVoices request or a
            // same-name generation switch. Local book/epoch supersession
            // is already classified by the shared local rule above.
            if (opts.ownerGeneration !== undefined && loadVoices.generation !== opts.ownerGeneration) {
                throw obsoleteVoiceLoadError(t('safety.voice.load_superseded', 'A newer voice load superseded this refresh; existing edits were preserved.'));
            }
            _voiceSaveSnapshot = snapshot;
            if (snapshotAtReadStart && snapshot.revision !== revisionAtReadStart) {
                window.refreshEditorForVoiceChange?.();
            }
            const voices = snapshot.voices;
            // Cache simple names for alias dropdowns
            window._voicesNames = voices.map(v => v.name);
            window._voiceRosterBookToken = snapshot.book_token;
            window._voiceRosterFilename = rosterFilename;
            ensureVoiceRosterCache();
            window._voicesByName = Object.fromEntries(voices.map(v => [v.name, v]));
            renderVoiceDrafts();
            if (typeof refreshSingleVoiceSpeakers === 'function') { refreshSingleVoiceSpeakers(); }
            // Carry the exact snapshot with the returned rows: the
            // loader must never re-sample the mutable global after an
            // await to label these rows. Non-enumerable, so iteration,
            // JSON and every other caller are unaffected. The snapshot
            // primitives are copied NOW (synchronously with the rows)
            // so a later in-place writer cannot relabel them.
            Object.defineProperty(voices, 'snapshot', {value: snapshot, enumerable: false, configurable: true, writable: true});
            Object.defineProperty(voices, 'snapshotRevision', {value: snapshot.revision, enumerable: false, configurable: true, writable: true});
            Object.defineProperty(voices, 'snapshotBookToken', {value: snapshot.book_token, enumerable: false, configurable: true, writable: true});
            return voices;
        }

        // Explicit local-obsolete classification: ONLY errors produced
        // by provable local ownership/epoch supersession carry this
        // marker. A server book-identity mismatch (another tab
        // switched the server book while this tab's context is
        // unchanged) must stay visible and is never marked.
        function obsoleteVoiceLoadError(message) {
            const error = new Error(message);
            error.voiceLoadObsolete = true;
            return error;
        }

        let _voiceResourcesRefreshedAt = -Infinity;
        let _voiceCardsRevision = null;
        let _voiceCardsBookToken = null;
        let _voiceSeedRepairBannerRevision = null;
        let _voiceSeedRepairBannerBookToken = null;

        let _voiceSeedRepairPending = false;

        function getVoiceSeedRepairMarkup(snapshot) {
            const changes = snapshot?.seed_changes || [];
            if (!changes.length) { return ''; }
            const rows = changes.map(change => `<li class="voice-seed-proposal" data-name="${escapeHtml(change.name)}" data-seed="${escapeHtml(change.seed)}">${uiMessageMarkup('voice.seed.proposal', '{name}: proposed seed {seed}', {name: change.name, seed: change.seed})}</li>`).join('');
            return `<div class="alert alert-warning" data-voice-seed-repair="1"><strong>${t('safety.voice.seed_title', '{count} unseeded voice settings', {count: changes.length})}</strong>
                <ul>${rows}</ul><p>${t('safety.voice.seed_body', 'An original-file backup will be saved. Existing rendered audio is kept. Regenerated audio may sound different. Individual and fast-batch rendering use saved character seeds; a nonnegative batch seed overrides them.')}</p>
                <button type="button" class="btn btn-sm btn-outline-warning" onclick="applyStableVoiceSeeds()" ${_voiceSeedRepairPending ? 'disabled' : ''}>${uiMessageMarkup('voice.seed_apply', 'Apply stable seeds to unseeded entries only')}</button></div>`;
        }

        function renderVoiceSeedRepairBanner(snapshot) {
            const container = document.getElementById('voices-list');
            if (!container || typeof container.querySelector !== 'function') { return false; }
            const existing = container.querySelector('[data-voice-seed-repair="1"]');
            const markup = getVoiceSeedRepairMarkup(snapshot);
            if (existing) {
                if (markup) {
                    existing.outerHTML = markup;
                } else {
                    existing.remove();
                }
            } else if (markup && typeof container.insertAdjacentHTML === 'function') {
                container.insertAdjacentHTML('beforeend', markup);
            } else if (markup) {
                return false;
            }
            return true;
        }

        function syncVoiceSaveSeedRepair(prevRevision, bookToken, result) {
            const hasSeedChanges = Array.isArray(result.seed_changes);
            _voiceSaveSnapshot = {
                ..._voiceSaveSnapshot,
                revision: result.revision,
                ...(hasSeedChanges ? { seed_changes: result.seed_changes } : {}),
            };
            if (_voiceCardsBookToken === bookToken
                    && (_voiceCardsRevision === prevRevision
                        || (_voiceSeedRepairBannerBookToken === bookToken && _voiceSeedRepairBannerRevision === prevRevision))
                    && (hasSeedChanges || result.revision === prevRevision)) {
                const bannerUpdated = !hasSeedChanges || renderVoiceSeedRepairBanner(_voiceSaveSnapshot);
                if (bannerUpdated) {
                    _voiceSeedRepairBannerRevision = result.revision;
                    _voiceSeedRepairBannerBookToken = bookToken;
                }
            }
        }

        window.applyStableVoiceSeeds = async function applyStableVoiceSeeds() {
            if (_voiceSeedRepairPending) { return; }
            _voiceSeedRepairPending = true;
            try {
                const shownSeedChanges = JSON.stringify(_voiceSaveSnapshot?.seed_changes || []);
                await flushVoiceSaves();
                if (window._narratorStrategySave) { await window._narratorStrategySave; }
                const snapshot = _voiceSaveSnapshot;
                const changes = snapshot.seed_changes || [];
                if (!changes.length) { return; }
                const displayedSeedRevision = (_voiceSeedRepairBannerBookToken === snapshot.book_token
                        && _voiceSeedRepairBannerRevision)
                    ? _voiceSeedRepairBannerRevision : _voiceCardsRevision;
                if (voiceSaveQueue.isDirty() || snapshot.revision !== displayedSeedRevision
                        || snapshot.book_token !== _voiceCardsBookToken
                        || JSON.stringify(changes) !== shownSeedChanges) {
                    throw new Error(t('safety.voice.seed_changed', 'Voice settings changed; reload voices to review the new seed suggestions.'));
                }
                const result = await API.post('/api/voice_config/seed_unseeded', {
                    revision: snapshot.revision, book_token: snapshot.book_token,
                });
                // The seed write committed: a later refresh failure must
                // report saved-but-unrefreshed, not a failed repair.
                let refreshed = true;
                try { await loadVoices(false); }
                catch (refreshError) {
                    refreshed = false;
                    if (isLocalVoiceLoadObsolete(refreshError)) {
                        // Known-committed caller: keep the saved context
                        // the generic neutral warning would drop, without
                        // claiming a failed mutation or retrying the POST.
                        showToast(t('safety.voice.seed_refresh_superseded', 'Stable seeds saved, but the Voices display refresh was superseded by a newer local change. Reload Voices to see them before applying again.'), 'warning', 10000);
                    } else {
                        showActionError(t('voice.seed_refresh_failed', 'Stable seeds saved, but Voices could not be refreshed'), refreshError, t('safety.voice.seed_recovery', 'The seeds were saved. Reload Voices to see them before applying again.'));
                    }
                }
                if (refreshed) { showToast(t('voice.seed_applied', 'Applied {count} stable seeds.{backup} Existing audio was kept.', {count: result.changes.length, backup: result.backup ? ' ' + t('voice.seed_backup', 'Backup: {path}', {path: result.backup}) : ''}), 'success', 8000); }
            } catch (e) {
                showActionError(t('voice.seed_failed', 'Stable seed repair failed'), e, t('safety.voice.seed_failed_recovery', 'Reload Voices and review the current seed suggestions before applying again; the book or voice settings may have changed.'));
            } finally {
                _voiceSeedRepairPending = false;
                if (_voiceSaveSnapshot && _voiceSaveSnapshot.book_token === _voiceCardsBookToken) {
                    const container = document.getElementById('voices-list');
                    if (container && typeof container.querySelector === 'function'
                            && container.querySelector('[data-voice-seed-repair="1"]')) {
                        renderVoiceSeedRepairBanner(_voiceSaveSnapshot);
                    }
                }
            }
        };

        function getVoicePanelSnapshot(container, bookToken) {
            const panels = [...(container.querySelectorAll?.('.voice-card') || [])].map(card => {
                const panel = card.querySelector('.voice-state-rows');
                if (!panel || !panel.innerHTML.trim()
                    || (typeof pendingVoiceStateLoads !== 'undefined' && pendingVoiceStateLoads.has(panel))
                    || (typeof pendingVoiceStateSaves !== 'undefined'
                        && pendingVoiceStateSaves.has(`${currentBookFilename}\0${card.dataset.voice}`))) { return null; }
                return {speaker: card.dataset.voice, panel};
            }).filter(Boolean);
            return {bookToken, panels};
        }

        function restoreVoicePanels(container, snapshot, bookToken) {
            if (snapshot.bookToken !== bookToken) { return; }
            for (const {speaker, panel} of snapshot.panels) {
                const card = [...(container.querySelectorAll?.('.voice-card') || [])]
                    .find(row => row.dataset.voice === speaker);
                const replacement = card?.querySelector('.voice-state-rows');
                if (replacement) { replacement.replaceWith(panel); }
            }
        }

        function getVoiceListFocusSnapshot(container, bookToken) {
            const control = document.activeElement;
            if (!control || !container.contains(control)) { return null; }
            const card = control.closest('.voice-card');
            if (!card) { return null; }
            return {control, bookToken, speaker: card.dataset.voice, version: card.dataset.version || '', tag: control.tagName,
                key: control.getAttribute('data-voice-focus-key'), label: control.getAttribute('aria-label'),
                action: control.getAttribute('onclick') || control.getAttribute('onchange'),
                selectionStart: control.selectionStart, selectionEnd: control.selectionEnd,
                selectionDirection: control.selectionDirection};
        }

        function restoreVoiceListFocus(container, snapshot, bookToken) {
            if (!snapshot || snapshot.bookToken !== bookToken
                || (document.activeElement !== document.body && document.activeElement !== snapshot.control)) { return; }
            const card = Array.from(container.querySelectorAll('.voice-card')).find(row => row.dataset.voice === snapshot.speaker && (row.dataset.version || '') === (snapshot.version || ''));
            if (!card) { return; }
            const controls = Array.from(card.querySelectorAll('button,input,select,textarea,summary'));
            const control = controls.includes(snapshot.control) ? snapshot.control : controls.find(field => field.tagName === snapshot.tag
                && (snapshot.key ? field.getAttribute('data-voice-focus-key') === snapshot.key
                    : snapshot.label ? field.getAttribute('aria-label') === snapshot.label
                        : snapshot.action && (field.getAttribute('onclick') || field.getAttribute('onchange')) === snapshot.action));
            const target = control && !control.disabled && control.getClientRects().length ? control : card.querySelector('h5');
            if (!target || !target.getClientRects().length) { return; }
            if (target !== control) { target.tabIndex = -1; }
            target.focus({preventScroll: true});
            if (target === control && typeof snapshot.selectionStart === 'number' && target.setSelectionRange) {
                target.setSelectionRange(snapshot.selectionStart, snapshot.selectionEnd, snapshot.selectionDirection);
            }
        }

        async function loadVoices(refreshResources = true, options = null) {
            // Release a retained stale-card fence (DS3075) only after a
            // successful CURRENT canonical reload/rerender in this load.
            // Nested so sliced test harnesses carry it with loadVoices.
            // The owning apply marked it stale; a book switch already
            // cleared the flag via resetSingleVoiceBook, and a newer apply
            // owns a different object, so only the exact stale owner whose
            // generation is still current is released here.
            function releaseStaleSingleVoiceFenceLocal() {
                const owner = window._singleVoiceApplying;
                if (!owner || !owner.stale) { return; }
                if (typeof _singleVoiceGeneration !== 'undefined'
                        && owner.generation !== _singleVoiceGeneration) { return; }
                window._singleVoiceApplying = false;
                owner.controls.forEach(({control, wasDisabled}) => { control.disabled = wasDisabled; });
            }
            const opts = (options && typeof options === 'object') ? options : {};
            const expectedSelection = opts.expectedSelection || null;
            const expectedIdentityToken = opts.expectedIdentityToken || (expectedSelection ? expectedSelection.token : null);
            const selectionEpoch = window._bookSelectionEpoch;
            const rosterFilename = currentBookFilename;
            const identityKey = expectedSelection ? `sel:${expectedSelection.token}`
                : (expectedIdentityToken ? `id:${expectedIdentityToken}`
                // Legacy unscoped callers bind to the CURRENT book context
                // (filename+epoch+selection), never a wildcard: a pending
                // load for book A must not be reused or rendered for B.
                // A restored tab with NO local selection object still
                // binds to its already-known logical identity: the
                // previous snapshot fallback token (DS3045 restored-book
                // case), never a wildcard another load could self-adopt.
                // A selected object is authoritative even when its token
                // is null/unavailable: the older snapshot must never
                // override it (same conditional authority as
                // singleVoiceCaptureIdentity).
                : `ctx:${rosterFilename}:${selectionEpoch}:${
                    window._selectedUploadIdentity
                        ? (window._selectedUploadIdentity.token || '')
                        : ((typeof _voiceSaveSnapshot !== 'undefined' && _voiceSaveSnapshot)
                            ? _voiceSaveSnapshot.book_identity_token : '')}`);
            // Single provenance rule for "a confirmed write made the
            // pending load obsolete" (11015/11019): dirty queue, queue
            // revision moved since the pending load started, or its own
            // snapshot is no longer the global snapshot. Both pending
            // adoption sites below use this one predicate.
            function isPendingWriteStale() {
                return voiceSaveQueue.isDirty()
                    || (loadVoices.pendingQueueRevision !== undefined
                        && voiceSaveQueue.getRevision() !== loadVoices.pendingQueueRevision)
                    || (loadVoices.pendingOwnRevision !== undefined
                        && (_voiceSaveSnapshot?.revision !== loadVoices.pendingOwnRevision
                            || _voiceSaveSnapshot?.book_token !== loadVoices.pendingOwnBookToken));
            }
            if (!refreshResources && loadVoices.pending) {
                // Never adopt a pending request that a confirmed write
                // has already made obsolete (11015/11019 freshness):
                // compare captured primitive write/snapshot provenance
                // (existing queue + snapshot fields only — never a
                // mutable old snapshot reference). A stale pending
                // settles through the waiter/fresh-load logic below;
                // the fresh read then fetches the saved rows instead
                // of rejecting with the pre-write promise.
                const pendingWriteStale = isPendingWriteStale();
                if (loadVoices.pendingIdentity === identityKey && !!loadVoices.pendingSkipDefault === !!opts.skipDefaultSave && !pendingWriteStale) { return loadVoices.pending; }
                // Never reuse another identity's pending render: wait for it
                // to settle, then fall through to a fresh load for this identity.
                // Capture the generation/context BEFORE waiting: if a newer
                // forced request claims ownership (or the book/epoch changes)
                // during the wait, this waiter is obsolete and must abort
                // WITHOUT incrementing generation or publishing anything —
                // otherwise a stale waiter resuming after its await would
                // supersede the truly newer load.
                const generationAtWait = loadVoices.generation || 0;
                // Supersession is publication, not a bare counter bump
                // (DS3082): a newer load that fails renders nothing, so
                // waiting for it and then claiming a fresh load is the
                // correct recovery. A newer load for the same logical
                // book coalesces (DS3045); a live newer load for another
                // book still supersedes this waiter.
                const publishedAtWait = loadVoices.publishedGeneration || 0;
                const waitedPending = loadVoices.pending;
                try { await waitedPending; } catch (e) { /* fall through to fresh load */ }
                if (rosterFilename !== currentBookFilename || selectionEpoch !== window._bookSelectionEpoch
                        || (expectedSelection && window._selectedUploadIdentity !== expectedSelection)) {
                    throw obsoleteVoiceLoadError('Active book changed while loading voices; voice edits were preserved.');
                }
                // Compatible coalescing (DS3045): a newer load for the
                // SAME logical book satisfies this waiter — reuse its
                // pending promise or its published result instead of a
                // false supersede. Sameness is the identity key, or the
                // same book-identity token carried in either key form
                // (sel:<token> vs ctx:...:<token>).
                const waiterToken = expectedIdentityToken || expectedSelection?.token || null;
                const sameLogicalBook = key => key === identityKey
                    || (!!waiterToken && String(key || '').split(':').pop() === waiterToken);
                // Reuse cannot span a newer write (published snapshot no
                // longer the current global snapshot) or an incompatible
                // skipDefaultSave policy (read-only guide vs ordinary).
                const publishedStillCurrent = loadVoices.publishedSnapshot === _voiceSaveSnapshot
                    && !voiceSaveQueue.isDirty();
                const publishedPolicyMatches = !!loadVoices.publishedSkipDefault === !!opts.skipDefaultSave;
                // The secondary pending return must apply the SAME
                // write-provenance check as the early return above: a
                // pending load started before a confirmed write (its
                // captured queue revision no longer current, its own
                // snapshot no longer the global, or edits are dirty)
                // must never be adopted as this waiter's result.
                const pendingNow = loadVoices.pending;
                const pendingNowStale = pendingNow ? isPendingWriteStale() : false;
                if (pendingNow && sameLogicalBook(loadVoices.pendingIdentity)
                        && !!loadVoices.pendingSkipDefault === !!opts.skipDefaultSave && !pendingNowStale) { return pendingNow; }
                if ((loadVoices.publishedGeneration || 0) > publishedAtWait) {
                    if (sameLogicalBook(loadVoices.publishedIdentity) && publishedStillCurrent && publishedPolicyMatches) { return loadVoices.publishedResult; }
                    if (sameLogicalBook(loadVoices.publishedIdentity)) {
                        // Same book but a newer write/policy intervened:
                        // fall through to a fresh load for this identity
                        // instead of reusing the stale publication.
                    } else {
                        throw obsoleteVoiceLoadError('A newer voice load superseded this request; existing edits were preserved.');
                    }
                }
                if ((loadVoices.generation || 0) !== generationAtWait
                        && loadVoices.pending && loadVoices.pending !== waitedPending
                        && !(pendingNowStale && loadVoices.pending
                            && sameLogicalBook(loadVoices.pendingIdentity))) {
                    // A live newer load for another logical book owns
                    // the UI: this waiter is obsolete. A newer load
                    // that settled FAILED (nothing pending, nothing
                    // published) falls through to a fresh load (DS3082).
                    throw obsoleteVoiceLoadError('A newer voice load superseded this request; existing edits were preserved.');
                }
            }
            // Request ownership: a forced/newer load increments the
            // generation and fences every older load's side effects
            // (snapshot, resource caches, cards), even if the older load's
            // network responses arrive last.
            const generation = (loadVoices.generation || 0) + 1;
            loadVoices.generation = generation;
            const isOwner = () => generation === loadVoices.generation
                && rosterFilename === currentBookFilename
                && selectionEpoch === window._bookSelectionEpoch
                && (!expectedSelection || window._selectedUploadIdentity === expectedSelection);
            const loading = (async () => {
                await flushVoiceSaves();
                const reuseResources = !refreshResources && performance.now() - _voiceResourcesRefreshedAt < 10000;
                let resourcesComplete = true;
                const refreshedResources = [];
                const failedResources = [];
                if (!reuseResources) { _voiceResourcesRefreshedAt = -Infinity; }
                // Start snapshot + resources together, but capture THIS
                // load's own snapshot the moment the refresh resolves —
                // never re-read the mutable global after the resource
                // awaits to label rows (DSF11019: an ACK can install a
                // newer snapshot while resources are held, and old rows
                // must never be stamped with the new revision).
                const refreshPromise = refreshVoiceMetadata({expectedSelection, expectedIdentityToken: expectedIdentityToken || undefined, ownerGeneration: generation});
                const stagedResources = [];
                const resources = reuseResources ? [] : [
                    ['_designedVoicesCache', '/api/voice_design/list', 'designed-voices'],
                    ['_cloneVoicesCache', '/api/clone_voices/list', 'clone-voices'],
                    ['_loraModelsCache', '/api/lora/models', 'lora-models'],
                ].map(async ([key, path, label]) => {
                    try {
                        const list = await API.get(path);
                        if (!Array.isArray(list)) { throw new Error('Voice resource list is malformed'); }
                        stagedResources.push([key, list, path]);
                    }
                    catch (e) { resourcesComplete = false; failedResources.push(path); console.debug(`${label} cache refresh failed`, e); }
                });
                const resourcesPromise = Promise.all([
                    ...resources,
                    ...(reuseResources ? [] : [loadCastLibrary().catch(e => { resourcesComplete = false; failedResources.push('/api/voice_library'); console.debug('cast library refresh failed', e); })]),
                ]);
                const voices = await refreshPromise;
                // Immutable provenance from the refresh result itself
                // (attached synchronously inside refresh), never the
                // mutable global sampled in this later continuation. A
                // result without its own binding fails closed: no render,
                // no stamping — never guess the current global.
                const ownSnapshot = voices.snapshot;
                const ownRevision = voices.snapshotRevision;
                const ownBookToken = voices.snapshotBookToken;
                if (!ownSnapshot || typeof ownRevision !== 'string' || typeof ownBookToken !== 'string') {
                    throw obsoleteVoiceLoadError('A newer voice load superseded this request; existing edits were preserved.');
                }
                // Record THIS load's captured provenance for the
                // early-coalescing staleness comparison (only while
                // this load still owns the pending slot).
                if (loadVoices.generation === generation) {
                    loadVoices.pendingOwnRevision = ownRevision;
                    loadVoices.pendingOwnBookToken = ownBookToken;
                }
                const ownByName = Object.fromEntries(voices.map(v => [v.name, v]));
                await resourcesPromise;
                // A newer write/refresh intervened while resources were
                // held: these rows belong to ownSnapshot, not to the
                // current global. Abort without rendering or stamping —
                // never render old rows under a new revision (that old
                // DOM would revert the confirmed save on the next
                // ordinary collector save).
                if (_voiceSaveSnapshot !== ownSnapshot
                        || _voiceSaveSnapshot.revision !== ownRevision
                        || _voiceSaveSnapshot.book_token !== ownBookToken) {
                    throw obsoleteVoiceLoadError('A newer voice load superseded this request; existing edits were preserved.');
                }
                if (!isOwner()) {
                    throw obsoleteVoiceLoadError('Active book changed while loading voices; voice edits were preserved.');
                }
                stagedResources.forEach(([key, list, path]) => {
                    window[key] = list;
                    refreshedResources.push(path);
                });
                if (expectedSelection && (window._selectedUploadIdentity !== expectedSelection
                        || window._bookSelectionEpoch !== selectionEpoch)) {
                    throw obsoleteVoiceLoadError('Active book changed while loading voices; voice edits were preserved.');
                }
                if (expectedSelection && _voiceSaveSnapshot.book_identity_token !== expectedSelection.token) {
                    throw new Error('Active book changed while loading voices; voice edits were preserved.');
                }
                if (expectedIdentityToken && (window._bookSelectionEpoch !== selectionEpoch
                        || rosterFilename !== currentBookFilename)) {
                    throw obsoleteVoiceLoadError('Active book changed while loading voices; voice edits were preserved.');
                }
                if (expectedIdentityToken && _voiceSaveSnapshot.book_identity_token !== expectedIdentityToken) {
                    throw new Error('Active book changed while loading voices; voice edits were preserved.');
                }
                if (!isOwner()) {
                    throw obsoleteVoiceLoadError('Active book changed while loading voices; voice edits were preserved.');
                }
                if (!reuseResources) {
                    _voiceResourcesRefreshedAt = resourcesComplete ? performance.now() : -Infinity;
                }
                if (reuseResources && _voiceCardsRevision === ownRevision
                        && _voiceCardsBookToken === ownBookToken) {
                    loadVoices.publishedGeneration = generation;
                    loadVoices.publishedIdentity = identityKey;
                    loadVoices.publishedSnapshot = ownSnapshot;
                    loadVoices.publishedSkipDefault = !!opts.skipDefaultSave;
                    loadVoices.publishedResult = {refreshedResources, failedResources};
                    releaseStaleSingleVoiceFenceLocal();
                    return loadVoices.publishedResult;
                }
                refreshVoicesScope();
                const narrator = ownByName.NARRATOR || ownByName.Narrator
                    || voices.find(v => (v.name || '').trim().toLowerCase() === 'narrator');
                const narratorSelect = document.getElementById('narrator-strategy');
                if (narratorSelect && narrator?.config?.narrator_strategy) {
                    narratorSelect.value = narrator.config.narrator_strategy;
                }
                updateNarratorPreviewFields();
                const container = document.getElementById('voices-list');
                for (const details of container.querySelectorAll?.('.voice-card-advanced') || []) {
                    saveVoiceSectionState(details);
                }
                pruneVoiceSectionStates(ownBookToken, voices);
                const focus = getVoiceListFocusSnapshot(container, _voiceCardsBookToken);
                const panels = getVoicePanelSnapshot(container, _voiceCardsBookToken);
                if (voices.length === 0) {
                    container.innerHTML = `<div class="alert alert-info">${escapeHtml(t('voice.list.empty', 'No voices found. Generate a script first.'))}</div>`;
                    _voiceCardsRevision = ownRevision;
                    _voiceCardsBookToken = ownBookToken;
                    loadVoices.publishedGeneration = generation;
                    loadVoices.publishedIdentity = identityKey;
                    loadVoices.publishedSnapshot = ownSnapshot;
                    loadVoices.publishedSkipDefault = !!opts.skipDefaultSave;
                    loadVoices.publishedResult = {refreshedResources, failedResources};
                    releaseStaleSingleVoiceFenceLocal();
                    return loadVoices.publishedResult;
                }
                container.innerHTML = getStateVoiceCardsMarkup(voices, ownBookToken) + getVoiceSeedRepairMarkup(ownSnapshot);
                window.stopOrphanedVoicePreview?.();
                window.applyTtsCapabilityGuidance?.();
                _voiceCardsRevision = ownRevision;
                _voiceCardsBookToken = ownBookToken;
                _voiceSeedRepairBannerRevision = null;
                _voiceSeedRepairBannerBookToken = null;
                if (typeof renderPersonaRecoveryTargets === 'function') { renderPersonaRecoveryTargets(); }
                renderReadyCount();
                onToggleHideReady();

                // If any voice has no saved config, save defaults immediately.
                // Read-only navigations (task guides) pass skipDefaultSave
                // so opening Voices never implicitly publishes defaults for
                // unconfigured speakers; ordinary navigation is unchanged.
                if (!opts.skipDefaultSave && !_voiceRecoveryDrafts.some(record => record.book_token === ownBookToken) && voices.some(v => !v.config || Object.keys(v.config).length === 0)) {
                    saveVoicesDebounced();
                }

                // Restore any pending voice suggestions onto the freshly rendered cards
                if (window._voiceSuggestions && Object.keys(window._voiceSuggestions).length) {
                    renderVoiceSuggestions();
                }
                restoreVoicePanels(container, panels, _voiceCardsBookToken);
                restoreVoiceListFocus(container, focus, _voiceCardsBookToken);
                loadVoices.publishedGeneration = generation;
                loadVoices.publishedIdentity = identityKey;
                loadVoices.publishedSnapshot = ownSnapshot;
                loadVoices.publishedSkipDefault = !!opts.skipDefaultSave;
                loadVoices.publishedResult = {refreshedResources, failedResources};
                releaseStaleSingleVoiceFenceLocal();
                return loadVoices.publishedResult;
            })();
            loadVoices.pending = loading;
            loadVoices.pendingIdentity = identityKey;
            loadVoices.pendingSkipDefault = !!opts.skipDefaultSave;
            loadVoices.pendingQueueRevision = voiceSaveQueue.getRevision();
            // CRM1402 pending freshness (#11015): bind the EXISTING
            // pending provenance fields to the known snapshot's
            // revision/book-token at pending-load creation, BEFORE
            // metadata resolves. A narrator ACK during the GET moves
            // the global revision without bumping the queue revision
            // and before pendingOwnRevision could be set from the
            // response, so an undefined binding would let an early
            // same-key reuse adopt a provably obsolete pending. The
            // own-response binding below replaces these once this
            // load's metadata actually resolves.
            loadVoices.pendingOwnRevision = _voiceSaveSnapshot?.revision;
            loadVoices.pendingOwnBookToken = _voiceSaveSnapshot?.book_token;
            try { return await loading; }
            finally { if (loadVoices.pending === loading) { loadVoices.pending = null; loadVoices.pendingIdentity = null; } }
        }

        window.selectVoiceVersion = async function selectVoiceVersion(select) {
            const versionId = select.value;
            if (!versionId) { return; }
            const speaker = select.closest('.voice-card')?.dataset.voice;
            try {
                await API.post(`/api/voices/${encodeURIComponent(speaker)}/versions/${encodeURIComponent(versionId)}/select`,
                    _voiceCardsBookToken ? {book_token: _voiceCardsBookToken} : {});
                await loadVoices();
                showToast(t('voice.version.selected', 'Selected {version} for {speaker}.', {version: versionId, speaker}), 'success');
            } catch (e) { showActionError(t('voice.version.select-failed', 'Version selection failed'), e, t('voice.version.select-failed-recovery', 'Reload Voices to check the active saved version before selecting again.')); }
        };

        window.addVoiceVersion = async function addVoiceVersion(button) {
            if (button.disabled) { return; }
            const card = button.closest('.voice-card');
            const speaker = card?.dataset.voice;
            const book = currentBookFilename;
            button.disabled = true;
            try {
                const values = await showPresetEditor({title: t('voice.version.add-title', 'Add voice version for {speaker}', {speaker}), nameLabel: t('voice.version.id-label', 'Version ID'),
                    descriptionLabel: t('voice.version.age-label', 'Age group'), description: 'adult', descriptionPlaceholder: '', actionLabel: t('voice.version.add-action', 'Add version'),
                    helperText: t('voice.version.add-help', 'Use a version ID such as teen or elderly. The new version starts from this character’s current voice settings. Leave Age group empty to use adult.')});
                if (!values) { return; }
                if (book !== currentBookFilename || card?.isConnected === false) {
                    showToast(t('safety.voice.version_book_changed', 'The book changed. Review it before adding a voice version.'), 'warning'); return;
                }
                await flushVoiceSaves();
                if (book !== currentBookFilename || card?.isConnected === false) {
                    showToast(t('safety.voice.version_book_changed', 'The book changed. Review it before adding a voice version.'), 'warning'); return;
                }
                await API.post(`/api/voices/${encodeURIComponent(speaker)}/versions`, {
                    version_id: values.name, age_group: values.description || 'adult'
                });
                showToast(t('voice.version.saved', 'Version saved for {speaker}.', {speaker}), 'success');
                if (book === currentBookFilename) { await loadVoices(); }
            } catch (e) { showActionError(t('voice.version.save-failed', 'Version save failed'), e, t('voice.version.save-failed-recovery', 'Reload Voices to check whether the version was saved before adding it again.')); }
            finally { button.disabled = false; }
        };

        window.saveNarratorStrategy = async function saveNarratorStrategy(strategy) {
            updateNarratorPreviewFields();
            const book = currentBookFilename;
            const token = _voiceSaveSnapshot?.book_token;
            const request = {};
            window._narratorStrategyRequest = request;
            const isCurrentBook = () => book === currentBookFilename && token === _voiceSaveSnapshot?.book_token;
            const isLatest = () => isCurrentBook() && window._narratorStrategyRequest === request;
            const previous = window._narratorStrategySave || Promise.resolve();
            const saving = (async () => {
                await previous.catch(() => {});
                if (!isCurrentBook()) { return; }
                await flushVoiceSaves();
                if (!isCurrentBook()) { return; }
                if (!token) { throw new Error('Reload Voices before saving the narrator strategy.'); }
                const result = await API.post('/api/narrator/strategy', {strategy, book_token: token});
                if (!isCurrentBook()) { return; }
                // A 2xx ACK without the canonical revision shape is an
                // UNCONFIRMED outcome, never a validated success: report
                // it honestly (the write may have committed), invent no
                // revision, and leave snapshot metadata/server state and
                // retained drafts unmodified by the bad ACK.
                if (typeof result?.revision !== 'string' || !/^[0-9a-f]{64}$/.test(result.revision)) {
                    throw new Error('Narrator strategy save could not be confirmed: the server response did not include a valid revision. It may have been saved. Reload Voices to check the saved narrator strategy before changing it again.');
                }
                // Immutable snapshot replacement (the canonical
                // queue ACK does the same): mutating the object in
                // place would make returned rows' snapshot binding
                // point at this NEW revision, defeating the
                // loader's stale-row detection.
                const prevRevision = _voiceSaveSnapshot.revision;
                syncVoiceSaveSeedRepair(prevRevision, token, result);
                window.refreshEditorForVoiceChange?.();
                if (isLatest()) { showToast(t('voice.narrator.saved', 'Narrator strategy saved.'), 'success'); }
            })();
            window._narratorStrategySave = saving;
            try { await saving; }
            catch (e) {
                if (isLatest()) { showActionError(t('voice.narrator.failed', 'Narrator strategy failed'), e, t('voice.narrator.failed-recovery', 'Reload Voices to check the saved narrator strategy before changing it again.')); }
            } finally {
                if (window._narratorStrategySave === saving) { window._narratorStrategySave = null; }
            }
        };

        window.updateNarratorPreviewFields = function updateNarratorPreviewFields() {
            const strategy = document.getElementById('narrator-strategy')?.value || 'global';
            const focusGroup = document.getElementById('narrator-focus-group');
            const versionGroup = document.getElementById('narrator-version-group');
            const focus = document.getElementById('narrator-focus');
            const version = document.getElementById('narrator-version');
            const needsFocus = strategy.includes('character') || strategy === 'focus';
            const needsVersion = strategy === 'chapter';
            if (focusGroup) { focusGroup.style.display = needsFocus ? '' : 'none'; }
            if (versionGroup) { versionGroup.style.display = needsVersion ? '' : 'none'; }
            if (focus) {
                const selected = focus.value;
                const names = (window._voicesNames || []).filter(name => name !== 'NARRATOR' && name !== 'Narrator');
                focus.innerHTML = `<option value="">${escapeHtml(t('voice.narrator.no-focus-override', 'No focus override'))}</option>` +
                    names.map(name => `<option value="${escapeHtml(name)}">${escapeHtml(name)}</option>`).join('');
                focus.value = names.includes(selected) ? selected : '';
            }
            if (version) {
                const selected = version.value;
                const narrator = window._voicesByName?.NARRATOR || window._voicesByName?.Narrator;
                const versions = Object.keys(narrator?.config?.versions || {}).sort();
                version.innerHTML = `<option value="">${escapeHtml(t('voice.narrator.default-narrator', 'Default narrator'))}</option>` +
                    versions.map(id => `<option value="${escapeHtml(id)}">${escapeHtml(id)}</option>`).join('');
                version.value = versions.includes(selected) ? selected : '';
            }
        };

        window.previewNarratorSelection = async function previewNarratorSelection() {
            const strategy = document.getElementById('narrator-strategy')?.value || 'global';
            updateNarratorPreviewFields();
            const focus = document.getElementById('narrator-focus')?.value || null;
            const version = document.getElementById('narrator-version')?.value || null;
            const status = document.getElementById('narrator-preview-status');
            const book = currentBookFilename;
            const request = {};
            window._narratorPreviewRequest = request;
            const isCurrent = () => window._narratorPreviewRequest === request && book === currentBookFilename
                && strategy === (document.getElementById('narrator-strategy')?.value || 'global')
                && focus === (document.getElementById('narrator-focus')?.value || null)
                && version === (document.getElementById('narrator-version')?.value || null);
            try {
                const result = await API.post('/api/narrator/preview', {
                    strategy, focus_speaker: focus || null, narrator_version: version || null,
                });
                if (!isCurrent()) { return; }
                const selected = result.selected || {};
                status.textContent = t('voice.narrator.preview-selected', 'Selected {voice}.', {voice: selected.adapter_id || selected.voice || selected.type || 'default'});
            } catch (e) {
                if (isCurrent()) { showActionError(t('voice.narrator.preview-failed', 'Narrator preview failed'), e, t('voice.narrator.preview-failed-recovery', 'Check the narrator strategy, selected speaker and saved version, then preview again.')); }
            }
        };

        window.setVoiceApproval = async function setVoiceApproval(button, field, status) {
            if (button.disabled) { return; }
            const card = button.closest('.voice-card');
            const speaker = card?.dataset.voice;
            if (!speaker) { return; }
            const nextStatus = getVoiceCardMetadata(card)[field] === status ? 'unreviewed' : status;
            button.disabled = true;
            try {
                await postVoiceTarget(button, `/api/voices/${encodeURIComponent(speaker)}/approval`, {[field]: nextStatus});
                await loadVoices();
                showToast(t('voice.review.saved', 'Review status saved for {speaker}.', {speaker}), 'success');
            } catch (e) { showActionError(t('voice.review.save-error', 'Approval update failed'), e, t('voice.review.save-recovery', 'Reload Voices to check the current approval before trying again. Your voice assignments remain available.')); }
            finally { button.disabled = false; }
        };

        window.editPersonaVoiceAudit = async function editPersonaVoiceAudit(button) {
            if (button.disabled) { return; }
            const card = button.closest('.voice-card');
            const speaker = card?.dataset.voice;
            if (!speaker) { return; }
            const book = currentBookFilename;
            const current = getVoiceCardMetadata(card).persona_voice_audit || {};
            button.disabled = true;
            try {
                const values = await showPresetEditor({title: t('voice.audit.edit-title', 'Edit voice audit for {speaker}', {speaker}),
                    nameLabel: t('voice.audit.reason-label', 'Suggestion reason (optional)'), name: current.suggestion_reason || '', allowEmptyName: true,
                    descriptionLabel: t('voice.audit.adapter-label', 'Voice adapter ID (optional)'), description: current.voice_adapter_id || '',
                    descriptionPlaceholder: '', actionLabel: t('voice.audit.save-action', 'Save audit'),
                    helperText: t('voice.audit.help', 'Correct the assignment notes. Empty fields leave existing saved values unchanged.')});
                if (!values) { return; }
                if (book !== currentBookFilename || card?.isConnected === false || card?.dataset.voice !== speaker) {
                    showToast(t('voice.audit.changed', 'The book or voice changed. Review it before saving the audit.'), 'warning'); return;
                }
                await postVoiceTarget(button, `/api/voices/${encodeURIComponent(speaker)}/persona-voice-audit`, {
                    persona_ref: current.persona_ref || null,
                    persona_description: current.persona_description || null,
                    voice_adapter_id: values.description,
                    suggestion_reason: values.name,
                });
                if (book === currentBookFilename) { await loadVoices(); }
                showToast(t('voice.audit.updated', 'Persona-to-voice audit updated for {speaker}.', {speaker}), 'success');
            } catch (e) { showActionError(t('voice.audit.failed', 'Audit update failed'), e, t('voice.audit.failed-recovery', 'Reload Voices and check the current persona-to-voice audit before saving it again.')); }
            finally { button.disabled = false; }
        };

        window.removeStatePersona = async function removeStatePersona(button) {
            const card = button.closest('.voice-card');
            const speaker = card?.dataset.voice, version = card?.dataset.version;
            if (!version) { return; }
            const token = _voiceCardsBookToken;
            try {
                if (!await showConfirm('Remove this saved state persona? Its audio files, base voice and other states are kept. Applied versions must be removed from the timeline first.',
                    {title: 'Remove state persona?', actionLabel: 'Remove state', danger: true})) { return; }
                await ensureStateCardCurrent(card, token);
                await API.del(`/api/voices/${encodeURIComponent(speaker)}/versions/${encodeURIComponent(version)}?book_token=${encodeURIComponent(token)}`);
                await loadVoices();
                showToast(t('voice.state.removed', 'Saved state persona removed. Its audio files were kept.'), 'success');
            } catch (e) { showActionError(t('voice.state.remove-failed', 'State removal failed'), e, t('voice.state.remove-failed-recovery', 'Reload Voices and review its applied timeline before trying again.')); }
        };

        window.regeneratePersona = async function regeneratePersona(button) {
            const card = button.closest('.voice-card');
            const speaker = card?.dataset.voice;
            const version = card?.dataset.version || null;
            const token = version ? _voiceCardsBookToken : null;
            try {
                if (version) { await flushVoiceSaves(); }
                if (!(await confirmIfRemote(t('core.remote.task.persona-regeneration', 'this persona regeneration'), true))) { return; }
                if (version) { await ensureStateCardCurrent(card, token); }
                const payload = {speaker, advanced: false, context_lines: getPersonaContextLines()};
                if (version) { Object.assign(payload, {advanced: true, state_version: version, book_token: token}); }
                await API.post('/api/generate_personas', payload);
                pollPersonaStatus();
                showToast(t('voice.persona.regeneration-started', 'Persona regeneration started for {speaker}.', {speaker}), 'success');
            } catch (e) { showActionError(t('voice.persona.regeneration-failed', 'Persona regeneration failed'), e, t('voice.persona.regeneration-failed-recovery', 'Check the persona task status before regenerating again. For an LLM refusal, use Setup → Test Connection.')); }
        };

        // Voice Design from a chosen line (#1232): the card lists the character's
        // own lines, in the Setup length range first, loaded when first opened.
        window.loadDesignLines = async function loadDesignLines(select) {
            if (select.dataset.loaded === '1' || select.dataset.loading === '1') { return; }
            const card = select.closest('.voice-card');
            const speaker = card?.dataset.voice;
            if (!speaker) { return; }
            const version = card.dataset.version || '';
            const query = version ? `?${new URLSearchParams({version_id: version, book_token: _voiceCardsBookToken || ''})}` : '';
            select.dataset.loading = '1';
            try {
                const result = await API.get(`/api/voices/${encodeURIComponent(speaker)}/design_lines${query}`);
                const options = (result.lines || []).map(line => {
                    const option = document.createElement('option');
                    const text = String(line.text || '');
                    option.value = text;
                    option.title = text;
                    option.textContent = t('voice.design.line-option', '[{chars} ch{range}] {text}', {chars: line.chars, range: line.in_range ? '' : t('voice.design.line-option-outside', ', outside range'), text: text.length > 90 ? text.slice(0, 90) + '…' : text});
                    return option;
                });
                select.replaceChildren(select.options[0], ...options);
                select.dataset.loaded = '1';
            } catch (e) {
                showActionError(t('voice.design.load-lines-failed', "Could not load the character's lines"), e, t('voice.design.load-lines-recovery', 'Reload Voices and open the list again.'));
            } finally {
                delete select.dataset.loading;
            }
        };

        // How many voices one Design click makes (#1313): a whole number inside the
        // input's own min..max, else 1. The server enforces the same bound.
        function getDesignCount(input) {
            const value = Number(input?.value);
            const max = Number(input?.max) || 1;
            if (!Number.isInteger(value) || value < 1) { return 1; }
            return Math.min(value, max);
        }

        window.designFromChosenLine = async function designFromChosenLine(button) {
            const card = button.closest('.voice-card');
            const speaker = card?.dataset.voice;
            const refText = card?.querySelector('.design-line-select')?.value || '';
            if (!speaker || !refText) {
                showToast(t('voice.design.choose-line-first', "Choose one of the character's lines first."), 'warning');
                return;
            }
            const version = card.dataset.version || null;
            const token = version ? _voiceCardsBookToken : null;
            try {
                await flushVoiceSaves();
                if (version) { await ensureStateCardCurrent(card, token); }
                const count = getDesignCount(card.querySelector('.design-count'));
                const payload = {speaker, advanced: false, ref_text: refText, design_count: count};
                if (version) { Object.assign(payload, {state_version: version, book_token: token}); }
                await API.post('/api/generate_personas', payload);
                pollPersonaStatus();
                const what = count > 1
                    ? t('voice.design.what-voices', '{count} voices for {speaker}', {count, speaker})
                    : t('voice.design.what-voice', "{speaker}'s voice", {speaker});
                showToast(t('voice.design.designing', 'Designing {what} from the chosen line. Each new voice and the current one stay under Saved candidates.', {what}), 'success');
            } catch (e) { showActionError(t('voice.design.failed', 'Voice design failed'), e, t('voice.design.failed-recovery', 'Check the persona task status before designing again. A character needs a persona first.')); }
        };

        window.generateAgeVersion = async function generateAgeVersion(button, presetAge) {
            if (button.disabled) { return; }
            const card = button.closest('.voice-card');
            const speaker = card?.dataset.voice;
            if (!speaker) { return; }
            const book = currentBookFilename;
            const isCurrent = () => book === currentBookFilename && card?.isConnected !== false && card?.dataset.voice === speaker;
            button.disabled = true;
            try {
                const values = await showPresetEditor({title: t('voice.age.edit-title', 'Generate age version for {speaker}', {speaker}), nameLabel: t('voice.age.profile-label', 'Age profile'),
                    name: presetAge || '', includeDescription: false, actionLabel: t('voice.card.age-version', 'Generate age version'),
                    helperText: t('voice.age.help', 'Use infant, toddler, young_child, child, teen, young_adult, adult, middle_aged or elderly.')});
                if (!values) { return; }
                if (!isCurrent()) {
                    showToast(t('safety.voice.age_book_changed', 'The book or voice changed. Review it before generating an age version.'), 'warning'); return;
                }
                if (!(await confirmIfRemote(t('core.remote.task.age-version-generation', 'this age-version generation'), true))) { return; }
                if (!isCurrent()) {
                    showToast(t('safety.voice.age_book_changed', 'The book or voice changed. Review it before generating an age version.'), 'warning'); return;
                }
                await API.post('/api/generate_personas', {
                    speaker, age_group: values.name, advanced: false,
                    context_lines: getPersonaContextLines(),
                });
                pollPersonaStatus();
                showToast(t('voice.age.generating', 'Generating {age} version for {speaker}.', {age: values.name, speaker}), 'success');
            } catch (e) { showActionError(t('voice.age.failed', 'Age version generation failed'), e, t('voice.age.failed-recovery', 'Check the persona task status and saved age versions before generating again. Use an age profile listed in the dialog.')); }
            finally { button.disabled = false; }
        };

        window.selectVoiceCandidate = async function selectVoiceCandidate(button, candidateId) {
            const speaker = button.closest('.voice-card')?.dataset.voice;
            try {
                await postVoiceTarget(button, `/api/voices/${encodeURIComponent(speaker)}/candidates/${encodeURIComponent(candidateId)}/select`, {});
                await loadVoices();
                showToast(t('voice.suggestion.selected', 'Selected {candidate} for {speaker}.', {candidate: candidateId, speaker}), 'success');
            } catch (e) { showActionError(t('voice.suggestion.select_failed', 'Candidate selection failed'), e, t('safety.voice.candidate_select_recovery', 'Reload Voices to check the selected candidate before selecting again.')); }
        };

        async function applyConfirmedVoiceRemoval(button, message, remove) {
            if (button?.disabled) { return; }
            const book = currentBookFilename;
            const wasDisabled = button?.disabled;
            if (button) { button.disabled = true; }
            try {
                if (!await showConfirm(message, {title: t('voice.remove.title', 'Remove voice setting?'), actionLabel: t('voice.remove.action', 'Remove'), danger: true})) { return; }
                if (book !== currentBookFilename) {
                    showToast(t('safety.voice.book_changed_remove', 'The book changed. Review the current voice before removing anything.'), 'warning');
                    return;
                }
                await remove();
            } finally {
                if (button) { button.disabled = wasDisabled; }
            }
        }

        window.deleteVoiceCandidate = async function deleteVoiceCandidate(button, candidateId) {
            const speaker = button.closest('.voice-card')?.dataset.voice;
            if (!speaker) { return; }
            try {
                await applyConfirmedVoiceRemoval(button, formatUiSafetyText('safety.voice.delete_candidate', 'Delete saved candidate {candidate} for {speaker}? This cannot be undone.', {candidate: '"' + candidateId + '"', speaker}), async () => {
                    await deleteVoiceTarget(button, `/api/voices/${encodeURIComponent(speaker)}/candidates/${encodeURIComponent(candidateId)}`);
                    await loadVoices();
                    showToast(t('voice.candidate.removed', 'Removed candidate {candidate}.', {candidate: candidateId}), 'success');
                });
            } catch (e) { showActionError(t('voice.candidate.remove_failed', 'Candidate removal failed'), e, t('safety.voice.candidate_remove_recovery', 'Refresh the saved candidate pool to check whether removal completed before deleting again.')); }
        };

        window.favoriteVoiceCandidate = async function favoriteVoiceCandidate(button, candidateId, favorite) {
            const speaker = button.closest('.voice-card')?.dataset.voice;
            try {
                await postVoiceTarget(button, `/api/voices/${encodeURIComponent(speaker)}/candidates/${encodeURIComponent(candidateId)}/favorite`, {favorite});
                await loadVoices();
            } catch (e) { showActionError(t('voice.candidate.favorite_failed', 'Candidate favorite update failed'), e, t('safety.voice.candidate_favorite_recovery', 'Refresh the saved candidate pool to check its favorite status before changing it again.')); }
        };

        // --- Auto-suggest best LoRA voice per character ---
        window._voiceSuggestions = {};

        function getLoraModelsById() {
            const models = new Map();
            for (const model of window._loraModelsCache || []) {
                if (!models.has(model.id)) { models.set(model.id, model); }
            }
            return models;
        }

        // One suggestion -> saved candidate conversion for base and state cards
        // (#1040 review C40): an unknown adapter path stays null, never guessed.
        // Trained catalog rows carry no path field (#3678), so a known trained
        // LoRA entry resolves to lora_models/<id> while unknown adapters stay null.
        function getSuggestionCandidateConfig(suggestion, adapterId, rank, modelsById = getLoraModelsById()) {
            const entry = modelsById.get(adapterId);
            const model = entry || {};
            const type = model.builtin ? 'builtin_lora' : (suggestion.type || 'lora');
            return {
                type,
                adapter_id: adapterId,
                adapter_path: model.path || model.adapter_path || (entry && !model.builtin && type === 'lora' && adapterId ? `lora_models/${adapterId}` : null),
                description: model.description || '',
                age_group: model.age_group || suggestion.voice_age_group || 'unknown',
                gender: model.gender || suggestion.voice_gender || 'unknown',
                rank: rank + 1,
                source: 'auto_suggest',
            };
        }

        async function suggestVoices(characterNames = null, initiatingButton = null) {
            if (!claimTaskStart('voices', initiatingButton)) { return; }
            const status = document.getElementById('suggest-status');
            const book = currentBookFilename;
            const cast = window._selectedCast || null;
            const generation = window._voiceSuggestionGeneration || 0;
            const context = {isCurrent: () => book === currentBookFilename
                && cast === (window._selectedCast || null)
                && generation === (window._voiceSuggestionGeneration || 0)};
            try {
                if (!(await confirmIfRemote(t('core.remote.task.voice-suggestion', 'this voice suggestion'), true))) { return; }
                if (!context.isCurrent()) { return; }
                const onlyUnset = characterNames ? false : voicesScopeIsNew();
                if (!characterNames && !onlyUnset && !(await keepCurrentVoicesIfAsked())) { return; }
                if (!context.isCurrent()) { return; }
                status.innerHTML = '<i class="fas fa-spinner fa-spin me-1"></i>' + escapeHtml(t('voice.suggest.analyzing', 'Analyzing characters and matching voices...'));
                // Make sure lora caches are fresh so we can resolve suggested adapters in the dropdowns
                const catalogStatus = document.getElementById('suggest-catalog-status');
                try {
                    const models = await API.get('/api/lora/models');
                    if (!Array.isArray(models)) { throw new Error(t('voice.suggest.invalid_catalog', 'Invalid voice catalog response')); }
                    window._loraModelsCache = models;
                    catalogStatus.textContent = '';
                } catch (e) {
                    catalogStatus.textContent = t('safety.voice.catalog_refresh_failed', 'The downloaded voice list could not be refreshed. Suggestions may have incomplete voice type and download details. Check the app connection and run Suggest LoRA Voices again.');
                    console.debug('lora-models cache refresh failed', e);
                }
                if (!context.isCurrent()) { return; }
                const res = await API.post('/api/suggest_voices', {
                    only_unset: onlyUnset,
                    cast,
                    characters: characterNames,
                });
                if (!context.isCurrent()) { return; }
                window._voiceSuggestionContext = context;
                window._voiceSuggestions = res.suggestions || {};
                const n = Object.keys(window._voiceSuggestions).length;
                // Preserve the full ranked pool produced by auto-suggest so users
                // can compare alternatives later without a second suggestion UI.
                const modelsById = getLoraModelsById();
                const candidates = [];
                for (const [name, suggestion] of Object.entries(window._voiceSuggestions)) {
                    const ranked = suggestion.ranked_adapter_ids || [suggestion.adapter_id];
                    ranked.filter(Boolean).forEach((adapterId, rank) => {
                        candidates.push({ name, suggestion, adapterId, rank });
                    });
                }
                let nextCandidate = 0;
                const failedCandidateSaves = [];
                const saveCandidates = async () => {
                    while (context.isCurrent() && nextCandidate < candidates.length) {
                        const { name, suggestion, adapterId, rank } = candidates[nextCandidate++];
                        try {
                            await API.post(`/api/voices/${encodeURIComponent(name)}/candidates`, {
                                candidate_id: adapterId,
                                config: getSuggestionCandidateConfig(suggestion, adapterId, rank, modelsById),
                            });
                        } catch (e) {
                            failedCandidateSaves.push({ name, adapterId });
                            console.debug(`candidate save failed for ${name}/${adapterId}`, e);
                        }
                    }
                };
                await Promise.all(Array.from({ length: Math.min(4, candidates.length) }, saveCandidates));
                if (!context.isCurrent()) { return; }
                // Read the final pool after all writes; update only candidate UI
                // so edits made while suggestions ran remain in the existing cards.
                await refreshVoiceMetadata();
                if (!context.isCurrent()) { return; }
                document.querySelectorAll('.voice-card').forEach(card => {
                    const list = card.querySelector('.saved-voice-candidates');
                    if (list) {
                        const metadata = getVoiceCardMetadata(card);
                        list.innerHTML = getVoiceCandidateMarkup(metadata.candidates, metadata.active_candidate);
                    }
                });
                if (n === 0) {
                    status.textContent = res.message || t('voice.suggest.none', 'No suggestions available.');
                    document.getElementById('btn-apply-all-suggestions').style.display = 'none';
                    document.getElementById('btn-clear-suggestions').style.display = 'none';
                } else {
                    const methodLabel = res.method === 'llm' ? t('voice.suggest.method.llm', 'LLM') : res.method === 'mixed' ? t('voice.suggest.method.mixed', 'LLM + heuristic') : t('voice.suggest.method.heuristic', 'heuristic');
                    status.innerHTML = `<i class="fas fa-check text-success me-1"></i>${escapeHtml(n === 1 ? t('voice.suggest.done.one', 'Suggested {count} voice ({method}). Review and apply below.', {count: n, method: methodLabel}) : t('voice.suggest.done.many', 'Suggested {count} voices ({method}). Review and apply below.', {count: n, method: methodLabel}))}`;
                    document.getElementById('btn-apply-all-suggestions').style.display = 'inline-block';
                    document.getElementById('btn-clear-suggestions').style.display = 'inline-block';
                }
                if (res.llm_warning) {
                    status.innerHTML += `<div class="text-warning small mt-1"><i class="fas fa-exclamation-triangle me-1"></i>${escapeHtml(res.llm_warning)}</div>`;
                }
                if (failedCandidateSaves.length) {
                    const message = failedCandidateSaves.length === 1 ? t('safety.voice.candidates_unsaved.one', '{count} candidate could not be saved. Check the saved pool before applying a voice.', {count: failedCandidateSaves.length}) : t('safety.voice.candidates_unsaved.many', '{count} candidates could not be saved. Check the saved pool before applying a voice.', {count: failedCandidateSaves.length});
                    status.innerHTML += `<div class="text-warning small mt-1">${escapeHtml(message)}</div>`;
                    showToast(message, 'warning');
                }
                renderVoiceSuggestions();
            } catch (e) {
                if (!context.isCurrent()) { return; }
                status.innerHTML = `<i class="fas fa-times text-danger me-1"></i>${escapeHtml(getActionErrorMessage(t('safety.voice.suggest_failed', 'Voice suggestions failed'), e, t('safety.voice.suggest_recovery', 'Use Setup → Test Connection and check the selected model. Review the saved candidate pool before requesting more suggestions.')))}`;
            } finally {
                releaseTaskStart('voices');
            }
        }

        window.suggestMoreVoices = async function suggestMoreVoices(button) {
            const speaker = button.closest('.voice-card')?.dataset.voice;
            const card = button.closest('.voice-card');
            if (!card?.dataset.version) { await suggestVoices(speaker ? [speaker] : null, button); return; }
            if (button.disabled) { return; }
            if (!claimTaskStart('voices', button)) { return; }
            button.disabled = true;
            const token = _voiceCardsBookToken;
            try {
                await flushVoiceSaves();
                if (!(await confirmIfRemote(t('core.remote.task.state-voice-suggestions', 'these state voice suggestions'), true))) { return; }
                await ensureStateCardCurrent(card, token);
                const result = await API.post('/api/suggest_voices', {characters: [speaker],
                    state_version: card.dataset.version, book_token: token});
                await ensureStateCardCurrent(card, token);
                const suggestion = result.suggestions?.[speaker];
                const ranked = (suggestion?.ranked_adapter_ids || [suggestion?.adapter_id]).filter(Boolean);
                if (!ranked.length) {
                    showToast(result.message || t('voice.suggest.none_state', 'No state voice candidates found.'), 'warning');
                    return;
                }
                const modelsById = getLoraModelsById();
                for (const [rank, adapterId] of ranked.entries()) {
                    const config = {...getSuggestionCandidateConfig(suggestion, adapterId, rank, modelsById),
                        character_style: suggestion.character_style || ''};
                    await API.post(`/api/voices/${encodeURIComponent(speaker)}/candidates`,
                        {candidate_id: adapterId, config, version_id: card.dataset.version, book_token: token});
                }
                await loadVoices(false);
                showToast(t('voice.suggest.state_saved', 'State voice candidates saved. Review and select one on that state card.'), 'success');
            } catch (error) { showActionError(t('safety.voice.state_suggest_failed', 'State voice suggestions failed'), error, t('safety.voice.state_suggest_recovery', 'Reload Voices and check this state’s candidate pool.')); }
            finally { button.disabled = false; releaseTaskStart('voices'); }
        };

        function renderVoiceSuggestions() {
            const container = document.getElementById('voices-list');
            const focusSnapshot = getVoiceListFocusSnapshot(container, currentBookFilename);
            document.querySelectorAll('.voice-card').forEach(card => {
                if (card.dataset.version) { return; }
                const name = card.dataset.voice;
                const body = card.querySelector('.card-body');
                let banner = card.querySelector('.voice-suggestion');
                const sugg = window._voiceSuggestions[name];
                if (!sugg) {
                    if (banner) { banner.remove(); }
                    return;
                }
                if (!banner) {
                    banner = document.createElement('div');
                    banner.className = 'voice-suggestion alert alert-success d-flex align-items-center justify-content-between py-2 px-3 mt-2 mb-0';
                    body.appendChild(banner);
                }
                const typeLabel = sugg.type === 'builtin_lora' ? t('voice.suggest.type.builtin', 'Built-in') : t('voice.suggest.type.lora', 'LoRA');
                const reuseText = sugg.reused
                    ? (sugg.reuse_count_before === 1 ? t('voice.suggest.reused.one', 'Reused by {count} existing cast character', {count: sugg.reuse_count_before}) : t('voice.suggest.reused.many', 'Reused by {count} existing cast characters', {count: sugg.reuse_count_before}))
                    : t('voice.suggest.unused', 'Unused in this series cast');
                const traitText = `${(sugg.character_gender || 'unknown').replace('_', ' ')} · ${(sugg.character_age_group || 'unknown').replace('_', ' ')} → ${(sugg.voice_gender || 'unknown').replace('_', ' ')} · ${(sugg.voice_age_group || 'unknown').replace('_', ' ')}`;
                const traitWarning = sugg.gender_fallback
                    ? t('safety.voice.gender_fallback', 'No downloaded voice matched the known gender; fallback used.')
                    : (sugg.existing_trait_mismatch ? t('safety.voice.trait_mismatch', 'Existing recurring voice retained despite a trait mismatch.') : '');
                banner.innerHTML = `
                    <div class="me-2 small">
                        <i class="fas fa-wand-magic-sparkles me-1"></i>
                        <span class="badge ${sugg.priority === 'major' ? 'bg-primary' : 'bg-secondary'} me-1">${escapeHtml((sugg.priority || 'minor').toUpperCase())}</span>
                        <strong>${escapeHtml(t('voice.suggest.lines', '{count} lines · Suggested {type} voice:', {count: sugg.line_count || 0, type: typeLabel}))}</strong> ${escapeHtml(sugg.adapter_name)}
                        <span class="d-block"><strong>${escapeHtml(t('voice.suggest.style', 'Style:'))}</strong> ${escapeHtml(sugg.character_style || '')}</span>
                        <span class="d-block"><strong>${escapeHtml(t('voice.suggest.trait_match', 'Trait match:'))}</strong> ${escapeHtml(traitText)} <span class="text-muted">${escapeHtml(t('voice.suggest.confidence', '(gender {gender}, age {age})', {gender: sugg.gender_confidence || 'unknown', age: sugg.age_confidence || 'unknown'}))}</span></span>
                        ${sugg.trait_evidence ? `<span class="text-muted d-block">${escapeHtml(sugg.trait_evidence)}</span>` : ''}
                        ${traitWarning ? `<span class="text-warning d-block">${escapeHtml(traitWarning)}</span>` : ''}
                        <span class="d-block ${sugg.reused ? 'text-warning' : 'text-success'}">${escapeHtml(joinUiSentences([reuseText, sugg.forced_reuse ? t('voice.suggest.exhausted', '(candidate pool exhausted)') : '']))}</span>
                        ${sugg.reason ? `<span class="text-muted d-block">${escapeHtml(sugg.reason)}</span>` : ''}
                    </div>
                    <button class="btn btn-sm btn-success flex-shrink-0" data-voice="${escapeHtml(name)}" onclick="applyVoiceSuggestion(this.dataset.voice)"><i class="fas fa-check me-1"></i>${escapeHtml(t('voice.suggest.apply', 'Apply'))}</button>
                `;
            });
            Array.from(new Set(Array.from(container.querySelectorAll('.voice-card'))
                .map(card => card.closest?.('.voice-character-group') || card)))
                .sort((a, b) => (window._voiceSuggestions[b.dataset.voice]?.line_count || window._lineCounts[b.dataset.voice] || 0)
                               - (window._voiceSuggestions[a.dataset.voice]?.line_count || window._lineCounts[a.dataset.voice] || 0))
                .forEach(card => container.appendChild(card));
            restoreVoiceListFocus(container, focusSnapshot, currentBookFilename);
        }

        function applySuggestionToCard(name, sugg = window._voiceSuggestions[name]) {
            if (!sugg) { return false; }
            const card = document.querySelector(`.voice-card[data-voice="${CSS.escape(name)}"]`);
            if (!card) { return false; }
            const body = card.querySelector('.card-body');

            // Select the correct voice type radio and reveal its options
            const radio = body.querySelector(`.voice-type[value="${sugg.type}"]`);
            if (radio) {
                radio.checked = true;
                showVoiceTypeOptions(radio);
            }

            // Set the suggested adapter in the matching dropdown
            const selectClass = sugg.type === 'builtin_lora' ? '.builtin-lora-select' : '.lora-adapter-select';
            const select = body.querySelector(selectClass);
            if (select) {
                select.value = sugg.adapter_id;
                // If the option isn't present (cache mismatch), add it so the value sticks
                if (select.value !== sugg.adapter_id) {
                    const opt = new Option(sugg.adapter_name, sugg.adapter_id, true, true);
                    select.add(opt);
                    select.value = sugg.adapter_id;
                }
            }

            const styleInput = body.querySelector(sugg.type === 'builtin_lora'
                ? '.builtin-lora-style' : '.lora-character-style');
            if (styleInput) { styleInput.value = sugg.character_style || ''; }

            // Remove the banner and clear from pending suggestions
            const banner = card.querySelector('.voice-suggestion');
            if (banner) { banner.remove(); }
            delete window._voiceSuggestions[name];
            updateSuggestionToolbar();
            return true;
        }

        function getSuggestionApplySnapshot(name, suggestion) {
            const card = document.querySelector(`.voice-card[data-voice="${CSS.escape(name)}"]`);
            const getForm = () => card ? JSON.stringify(Array.from(card.querySelectorAll('input, select, textarea'),
                field => [field.value, field.checked])) : null;
            const form = getForm();
            const book = currentBookFilename;
            const cast = window._selectedCast || null;
            const original = suggestion;
            const submitted = JSON.parse(JSON.stringify(suggestion));
            return {submitted, reconcile: () => {
                if (book !== currentBookFilename || cast !== (window._selectedCast || null)
                    || document.querySelector(`.voice-card[data-voice="${CSS.escape(name)}"]`) !== card) { return; }
                const pending = window._voiceSuggestions[name];
                if (getForm() !== form || (pending && (pending !== original || JSON.stringify(pending) !== JSON.stringify(submitted)))) {
                    showToast(t('safety.voice.suggestion_reconcile', 'Earlier voice suggestion applied on the server. Your newer edits and suggestions are kept; review before saving.'), 'warning');
                    return;
                }
                applySuggestionToCard(name, submitted);
            }};
        }

        // An alias, voice timeline or narrator strategy would keep another voice
        // in effect (#1800, #2015): the server refuses with the overrides; ask,
        // then retry clearing them.
        // -> the response, or null when the user keeps the overrides.
        async function postVoiceSuggestionApply(url, body) {
            try {
                return await API.post(url, body);
            } catch (e) {
                if (e.status !== 409 || !e.detail || e.detail.code !== 'voice_overrides') { throw e; }
                const found = (e.detail.overrides || []).flatMap(o => {
                    const parts = [];
                    if (o.alias_of) { parts.push(t('voice.suggest.override_alias', '{character} speaks as {alias} (alias)', {character: o.character, alias: o.alias_of})); }
                    if (o.version_timeline) { parts.push(t('voice.suggest.override_timeline', '{character} follows a voice timeline', {character: o.character})); }
                    if (o.narrator_strategy) { parts.push(t('voice.suggest.override_narrator', "{character} narrates with the '{strategy}' narrator strategy", {character: o.character, strategy: o.narrator_strategy})); }
                    return parts;
                });
                const ok = await showConfirm(formatUiSafetyText('safety.voice.clear_overrides', '{overrides}. Clear these so the suggested voice is used? Saved voice versions are kept.', {overrides: found.join('; ')}),
                    {title: t('voice.clear_overrides.title', 'Clear voice overrides?'), actionLabel: t('voice.clear_overrides.action', 'Clear and apply')});
                if (!ok) { return null; }
                return await API.post(url, {...body, clear_overrides: true});
            }
        }

        async function applyVoiceSuggestion(name) {
            if (window._voiceSuggestionContext && !window._voiceSuggestionContext.isCurrent()) {
                showToast(t('safety.voice.suggestion_stale', 'The cast or book changed. Request current voice suggestions before applying.'), 'warning');
                return;
            }
            const sugg = window._voiceSuggestions[name];
            if (!sugg) { return; }
            const snapshot = getSuggestionApplySnapshot(name, sugg);
            try {
                const result = await postVoiceSuggestionApply('/api/suggest_voices/apply', {
                    character: name, cast: window._selectedCast || null, suggestion: snapshot.submitted,
                });
                if (!result) { return; }
                snapshot.reconcile();
                await loadCastLibrary();
                await loadVoices();
            } catch (e) {
                showActionError(t('safety.voice.apply_failed', 'Failed to apply suggestion'), e, t('safety.voice.apply_failed_recovery', 'Check the current character voice and cast library before applying the suggestion again.'));
            }
        }

        async function applyAllVoiceSuggestions() {
            if (window._voiceSuggestionContext && !window._voiceSuggestionContext.isCurrent()) {
                showToast(t('safety.voice.suggestion_stale', 'The cast or book changed. Request current voice suggestions before applying.'), 'warning');
                return;
            }
            const snapshots = Object.fromEntries(Object.entries(window._voiceSuggestions)
                .map(([name, suggestion]) => [name, getSuggestionApplySnapshot(name, suggestion)]));
            const pending = Object.fromEntries(Object.entries(snapshots).map(([name, snapshot]) => [name, snapshot.submitted]));
            if (!Object.keys(pending).length) { return; }
            try {
                const result = await postVoiceSuggestionApply('/api/suggest_voices/apply_bulk', {
                    cast: window._selectedCast || null, suggestions: pending,
                });
                if (!result) { return; }
                (result.warnings || []).forEach(warning => showToast(warning, 'warning', 10000));
                Object.entries(snapshots).forEach(([name, snapshot]) => {
                    if (!result.applied || result.applied.includes(name)) { snapshot.reconcile(); }
                });
                await loadCastLibrary();
                await loadVoices();
            } catch (e) {
                showActionError(t('safety.voice.apply_all_failed', 'Failed to apply suggestions'), e, t('safety.voice.apply_all_failed_recovery', 'Check the current character voices and cast library before applying the suggestions again.'));
            }
        }

        function clearVoiceSuggestions() {
            window._voiceSuggestionGeneration = (window._voiceSuggestionGeneration || 0) + 1;
            window._voiceSuggestionContext = null;
            window._voiceSuggestions = {};
            document.querySelectorAll('.voice-suggestion').forEach(b => b.remove());
            updateSuggestionToolbar();
            document.getElementById('suggest-status').textContent = '';
        }

        function updateSuggestionToolbar() {
            const remaining = Object.keys(window._voiceSuggestions).length;
            const show = remaining > 0 ? 'inline-block' : 'none';
            document.getElementById('btn-apply-all-suggestions').style.display = show;
            document.getElementById('btn-clear-suggestions').style.display = show;
            if (remaining === 0) {
                document.getElementById('suggest-status').innerHTML = '<i class="fas fa-check text-success me-1"></i>' + escapeHtml(t('voice.suggest.all_applied', 'All suggestions applied.'));
            }
        }

        // --- Series Cast: reuse character voices across books ---
        window._voiceLibrary = { casts: [], shared: [], current_characters: [] };
        window._lineCounts = {};
        window._selectedCast = window._selectedCast || '';
        let castBulkScripts = [];   // saved-script list for the "apply to multiple books" picker

        function setCastStatus(html, isError) {
            const el = document.getElementById('cast-status');
            if (el) { el.innerHTML = isError ? `<i class="fas fa-times text-danger me-1"></i>${html}` : html; }
        }

        async function loadCastLibrary() {
            const request = (window._castLibraryRequest || 0) + 1;
            window._castLibraryRequest = request;
            const book = currentBookFilename;
            const epoch = window._bookSelectionEpoch;
            const isCurrent = () => request === window._castLibraryRequest && book === currentBookFilename && epoch === window._bookSelectionEpoch;
            let lib;
            try { lib = await API.get('/api/voice_library'); }
            catch (error) { if (!isCurrent()) { return; } throw error; }
            if (!isCurrent()) { return; }
            window._voiceLibrary = lib;
            window._lineCounts = {};
            (lib.current_characters || []).forEach(c => { window._lineCounts[c.name] = c.line_count; });

            // Populate the cast selector, preserving the current selection if still valid
            const sel = document.getElementById('cast-select');
            const castNames = (lib.casts || []).map(c => c.name);
            if (!castNames.includes(window._selectedCast)) {
                const nextCast = castNames[0] || '';
                if (nextCast !== window._selectedCast) { clearVoiceSuggestions(); }
                window._selectedCast = nextCast;
            }
            sel.innerHTML = castNames.length
                ? castNames.map(n => `<option value="${escapeHtml(n)}" ${n === window._selectedCast ? 'selected' : ''}>${escapeHtml(n)}</option>`).join('')
                : `<option value="" data-i18n="voice.cast.none-option" data-i18n-source="(no casts yet)">${escapeHtml(t('voice.cast.none-option', '(no casts yet)'))}</option>`;

            const hasCast = !!window._selectedCast;
            document.getElementById('btn-cast-save').disabled = !hasCast;
            document.getElementById('btn-cast-apply').disabled = !hasCast;
            document.getElementById('btn-cast-apply-bulk').disabled = !hasCast;
            document.getElementById('btn-cast-delete').disabled = !hasCast;
            renderCastMembers();
        }

        function getSelectedCastObj() {
            return (window._voiceLibrary.casts || []).find(c => c.name === window._selectedCast) || null;
        }

        function onCastChange() {
            window._castApplyContext = null;
            window._selectedCast = document.getElementById('cast-select').value;
            clearVoiceSuggestions();
            renderCastMembers();
        }

        function renderCastMembers() {
            const panel = document.getElementById('cast-panel');
            const cast = getSelectedCastObj();
            const shared = window._voiceLibrary.shared || [];
            if (!window._selectedCast) {
                panel.innerHTML = '<div class="alert alert-light border small mb-0">' + uiMessageMarkup('voice.cast.empty', 'No casts yet. Click New to create one for this series, then save your configured character voices to it.') + '</div>';
                return;
            }
            const memberRow = (m, castName) => `
                <li class="list-group-item d-flex justify-content-between align-items-center py-1 px-2">
                    <span class="small">${escapeHtml(m.name)}${m.generic && m.book_id ? ` — ${escapeHtml(m.book_id)}` : ''}
                        <span class="text-muted">(${escapeHtml(m.type || 'custom')}${m.line_count ? ', ' + escapeHtml(t('voice.cast.lines', '{count} lines', {count: m.line_count})) : ''})</span>
                        ${m.character_style ? `<span class="d-block text-muted">${escapeHtml(m.character_style)}</span>` : ''}
                        ${_castKnownAsLine(m)}</span>
                    <button class="btn btn-sm btn-link text-danger p-0" title="${escapeHtml(t('voice.cast.remove-title', 'Remove from library'))}" data-cast="${escapeHtml(castName)}" data-key="${escapeHtml(m.key)}" onclick="deleteCastMember(this.dataset.cast, this.dataset.key, this)"><i class="fas fa-times"></i></button>
                </li>`;
            const members = (cast && cast.members) || [];
            const usageRows = Object.entries((cast && cast.adapter_usage) || {}).sort((a, b) => b[1].character_count - a[1].character_count);
            panel.innerHTML = `
                <div class="row g-3">
                    <div class="col-md-6">
                        <div class="small fw-bold mb-1">${escapeHtml(t('voice.cast.members', 'Cast members'))} <span class="text-muted">(${members.length})</span></div>
                        <ul class="list-group list-group-flush border rounded">${members.length ? members.map(m => memberRow(m, window._selectedCast)).join('') : '<li class="list-group-item small text-muted py-2 px-2">' + escapeHtml(t('voice.cast.members-none', 'None yet — use "Save to cast".')) + '</li>'}</ul>
                    </div>
                    <div class="col-md-6">
                        <div class="small fw-bold mb-1">${escapeHtml(t('voice.cast.shared', 'Shared across series'))} <span class="text-muted">(${shared.length})</span></div>
                        <ul class="list-group list-group-flush border rounded">${shared.length ? shared.map(m => memberRow(m, '__shared__')).join('') : '<li class="list-group-item small text-muted py-2 px-2">' + escapeHtml(t('voice.cast.shared-none', 'None yet — the narrator lands here automatically.')) + '</li>'}</ul>
                    </div>
                </div>`;
            if (usageRows.length) {
                panel.innerHTML += `<div class="small fw-bold mt-2">${escapeHtml(t('voice.cast.lora-reuse', 'LoRA reuse in this series'))}</div>
                    <ul class="list-group list-group-flush border rounded">${usageRows.map(([id, u]) =>
                        `<li class="list-group-item py-1 px-2 small"><strong>${escapeHtml(id)}</strong> — ${escapeHtml(u.character_count === 1 ? t('voice.cast.reuse.one', '{count} character, {lines} lines', {count: u.character_count, lines: u.total_lines}) : t('voice.cast.reuse.many', '{count} characters, {lines} lines', {count: u.character_count, lines: u.total_lines}))}<br><span class="text-muted">${escapeHtml((u.characters || []).join(', '))}</span></li>`
                    ).join('')}</ul>`;
            }
        }

        async function createCast() {
            const selected = window._selectedCast;
            const book = currentBookFilename;
            const values = await showPresetEditor({title: t('voice.cast.create.title', 'Create cast'), nameLabel: t('voice.cast.create.name', 'Cast name'), includeDescription: false,
                actionLabel: t('voice.cast.create.action', 'Create cast'), helperText: t('voice.cast.create.helper', 'Name this cast, for example with the series title.')});
            if (!values) { return; }
            if (selected !== window._selectedCast || book !== currentBookFilename) {
                setCastStatus(escapeHtml(t('safety.voice.cast_changed_create', 'The book or selected cast changed. Review it before creating a cast.')), true); return;
            }
            const name = values.name;
            try {
                await API.post('/api/voice_library/casts', { name });
                if (selected !== window._selectedCast || book !== currentBookFilename) {
                    showToast(t('voice.cast.created-later', 'Cast "{name}" was created. Your later selection was kept. Refresh the cast library to see it.', {name}), 'success'); return;
                }
                window._selectedCast = name;
                await loadCastLibrary();
                setCastStatus(`<i class="fas fa-check text-success me-1"></i>${escapeHtml(t('voice.cast.created', 'Created cast "{name}"', {name}))}`);
            } catch (e) { setCastStatus(escapeHtml(getActionErrorMessage(t('voice.cast.create_failed', 'Cast creation failed'), e, t('safety.voice.cast_create_recovery', 'Refresh the cast library and check whether the named cast was created before creating it again.'))), true); }
        }

        async function deleteCast() {
            const cast = window._selectedCast;
            if (!cast) { return; }
            const button = document.getElementById('btn-cast-delete');
            try {
                await applyConfirmedVoiceRemoval(button, formatUiSafetyText('safety.voice.cast_delete', 'Delete cast "{cast}"? Cast-only members will be removed; shared characters will be kept.', {cast}), async () => {
                    if (window._selectedCast !== cast) {
                        setCastStatus(escapeHtml(t('safety.voice.cast_changed_delete', 'The selected cast changed. Review it before deleting.')), true);
                        return;
                    }
                    await API.del(`/api/voice_library/casts/${encodeURIComponent(cast)}`);
                    if (window._selectedCast === cast) { window._selectedCast = ''; }
                    await loadCastLibrary();
                    setCastStatus('<i class="fas fa-check text-success me-1"></i>' + escapeHtml(t('voice.cast.deleted', 'Cast deleted')));
                });
            } catch (e) { setCastStatus(escapeHtml(getActionErrorMessage(t('voice.cast.delete_failed', 'Cast deletion failed'), e, t('safety.voice.cast_delete_recovery', 'Refresh the cast library and check whether the cast was deleted before deleting again.'))), true); }
        }

        async function deleteCastMember(cast, key, button = null) {
            try {
                await applyConfirmedVoiceRemoval(button, formatUiSafetyText('safety.voice.cast_member_remove', 'Remove "{member}" from cast "{cast}"?', {member: key, cast}), async () => {
                    await API.del(`/api/voice_library/casts/${encodeURIComponent(cast)}/members/${encodeURIComponent(key)}`);
                    await loadCastLibrary();
                });
            } catch (e) { setCastStatus(escapeHtml(getActionErrorMessage(t('voice.cast.member_remove_failed', 'Cast member removal failed'), e, t('safety.voice.cast_member_recovery', 'Refresh the selected cast and check whether the member was removed before trying again.'))), true); }
        }

        // Save current-book characters into the selected cast
        function openCastSave() {
            if (!window._selectedCast) { return; }
            const panel = document.getElementById('cast-panel');
            const chars = window._voiceLibrary.current_characters || [];
            if (!chars.length) {
                panel.innerHTML = '<div class="alert alert-warning small mb-0">' + escapeHtml(t('voice.cast.no-characters', 'No characters in the current book. Generate a script first.')) + '</div>';
                return;
            }
            const defaultThreshold = 25;
            const row = c => {
                const isNarrator = c.name.trim().toLowerCase() === 'narrator';
                const checked = isNarrator || c.line_count >= defaultThreshold ? 'checked' : '';
                const scopeCell = isNarrator
                    ? `<select class="form-select form-select-sm cast-save-scope" aria-label="${escapeHtml(t('voice.cast.narrator-scope-aria', 'Narrator scope for {name}', {name: c.name}))}" data-name="${escapeHtml(c.name)}" style="width:auto;">
                           <option value="shared" selected>${escapeHtml(t('voice.cast.scope.shared', 'shared (whole series)'))}</option>
                           <option value="cast">${escapeHtml(t('voice.cast.scope.cast', 'this cast only (different narrator)'))}</option>
                       </select>`
                    : '';
                return `<tr>
                    <td><input type="checkbox" class="cast-save-check" aria-label="${escapeHtml(t('voice.cast.save-aria', 'Save voice for {name} to cast', {name: c.name}))}" data-name="${escapeHtml(c.name)}" ${checked}></td>
                    <td class="small">${escapeHtml(c.name)}</td>
                    <td class="small text-muted">${c.line_count}</td>
                    <td>${scopeCell}</td>
                </tr>`;
            };
            panel.innerHTML = `
                <div class="border rounded p-2">
                    <div class="d-flex align-items-center gap-2 mb-2 flex-wrap">
                        <span class="small fw-bold">${escapeHtml(t('voice.cast.save-heading', 'Save to "{cast}"', {cast: window._selectedCast}))}</span>
                        <span class="small text-muted">${escapeHtml(t('voice.cast.preselect', 'Pre-select characters with ≥'))}</span>
                        <input type="number" id="cast-save-threshold" aria-label="${escapeHtml(t('voice.cast.threshold-aria', 'Minimum lines for pre-selecting cast voices'))}" class="form-control form-control-sm" style="width:70px;" value="${defaultThreshold}" min="0" onchange="reapplyCastSaveThreshold()">
                        <span class="small text-muted">${escapeHtml(t('voice.cast.lines-label', 'lines'))}</span>
                    </div>
                    <div class="alert alert-light border py-1 px-2 small mb-2"><i class="fas fa-info-circle me-1"></i>${escapeHtml(t('voice.cast.save-note', "Only characters you've already configured will be saved. The narrator is stored as a shared voice for the whole series."))}</div>
                    <div class="table-responsive" style="max-height:260px;overflow-y:auto;">
                        <table class="table table-sm table-hover mb-0">
                            <thead class="table-light"><tr><th style="width:30px;"></th><th>${escapeHtml(t('voice.cast.col-character', 'Character'))}</th><th>${escapeHtml(t('voice.cast.col-lines', 'Lines'))}</th><th>${escapeHtml(t('voice.cast.col-scope', 'Narrator scope'))}</th></tr></thead>
                            <tbody>${chars.map(row).join('')}</tbody>
                        </table>
                    </div>
                    <div class="d-flex gap-2 mt-2">
                        <button class="btn btn-sm btn-success" onclick="submitCastSave()"><i class="fas fa-floppy-disk me-1"></i>${escapeHtml(t('voice.cast.save-selected', 'Save selected'))}</button>
                        <button class="btn btn-sm btn-outline-secondary" onclick="renderCastMembers()">${escapeHtml(t('voice.cast.cancel', 'Cancel'))}</button>
                    </div>
                </div>`;
        }

        function reapplyCastSaveThreshold() {
            const t = parseInt(document.getElementById('cast-save-threshold').value, 10) || 0;
            document.querySelectorAll('.cast-save-check').forEach(cb => {
                const name = cb.dataset.name;
                const isNarrator = name.trim().toLowerCase() === 'narrator';
                const count = window._lineCounts[name] || 0;
                cb.checked = isNarrator || count >= t;
            });
        }

        async function submitCastSave() {
            const checks = Array.from(document.querySelectorAll('.cast-save-check:checked'));
            const characters = checks.map(cb => cb.dataset.name);
            if (!characters.length) { setCastStatus(escapeHtml(t('voice.cast.select-one', 'Select at least one character.')), true); return; }
            // Narrators marked "this cast only" are saved as a series-specific (different) narrator
            const cast_specific = Array.from(document.querySelectorAll('.cast-save-scope'))
                .filter(s => s.value === 'cast' && characters.includes(s.dataset.name))
                .map(s => s.dataset.name);
            try {
                const res = await API.post('/api/voice_library/save', { cast: window._selectedCast, characters, cast_specific });
                await loadCastLibrary();
                const nc = res.saved.cast.length, ns = res.saved.shared.length;
                const skipped = characters.length - nc - ns;
                let msg = t('voice.cast.saved', 'Saved {count} to cast', {count: nc});
                if (ns) { msg += ns === 1 ? t('voice.cast.saved-shared.one', ', {count} shared', {count: ns}) : t('voice.cast.saved-shared.many', ', {count} shared', {count: ns}); }
                if (skipped > 0) { msg = joinUiSentences([msg, t('voice.cast.saved-skipped', '({count} skipped — not configured)', {count: skipped})]); }
                setCastStatus(`<i class="fas fa-check text-success me-1"></i>${msg}`);
            } catch (e) { setCastStatus(escapeHtml(getActionErrorMessage(t('voice.cast.save_failed', 'Saving voices to the cast failed'), e, t('safety.voice.cast_save_recovery', 'Refresh the cast library and check the saved voices before saving them again.'))), true); }
        }

        // Build the candidate-member pool for the current cast (shared + cast-specific)
        function _getCastMatchPool() {
            const cast = getSelectedCastObj();
            return [...(window._voiceLibrary.shared || []).map(m => ({ ...m, source: 'shared' })),
                    ...((cast && cast.members) || []).map(m => ({ ...m, source: 'cast' }))];
        }

        // Render the <tr> rows for a cast-match proposals table (shared by the
        // single-book and bulk apply flows).
        // Labels a member has answered to in other books, besides its own name.
        function _castKnownAsLine(m) {
            const others = (m.known_as || []).filter(label => label.toLowerCase() !== (m.name || '').toLowerCase());
            if (!others.length) { return ''; }
            return `<span class="d-block text-muted fst-italic">${escapeHtml(t('voice.cast.known-as', 'known as {names}', {names: others.join(', ')}))}</span>`;
        }

        function _castMatchBadge(m) {
            if (!m) { return '<span class="badge bg-light text-muted border">' + escapeHtml(t('voice.cast.no-match', 'no match')) + '</span>'; }
            const why = m.via === 'known_as' ? ` title="${escapeHtml(t('voice.cast.match-known_as-title', 'Matched a label this member was known as in another book'))}"`
                : (m.via === 'alias' ? ` title="${escapeHtml(t('voice.cast.match-alias-title', 'Matched through the character alias registry'))}"` : '');
            const viaText = m.via === 'known_as' ? ' ' + t('voice.cast.match-known-as', 'known as') : (m.via === 'alias' ? ' ' + t('voice.cast.match-alias', 'alias') : '');
            if (m.exact) { return `<span class="badge bg-success"${why}>${escapeHtml(t('voice.cast.match-exact', 'exact{variant}', {variant: viaText}))}</span>`; }
            return `<span class="badge bg-warning text-dark" title="${escapeHtml(t('voice.cast.match-fuzzy-title', 'Fuzzy match — please confirm'))}">${escapeHtml(t('voice.cast.match-fuzzy', '~{score}{variant}', {score: m.score, variant: viaText}))}</span>`;
        }

        function _renderCastMatchRows(proposals, pool) {
            const optionsFor = (selKey) => '<option value="">' + escapeHtml(t('voice.cast.skip', '— skip —')) + '</option>' + pool.map(m =>
                `<option value="${escapeHtml(m.key)}" ${m.key === selKey ? 'selected' : ''}>${escapeHtml(m.name)} (${m.source})</option>`).join('');
            return proposals.map(p => {
                const m = p.match;
                const fuzzy = m && !m.exact;
                const badge = _castMatchBadge(m);
                return `<tr class="${fuzzy ? 'table-warning' : ''}">
                    <td><input type="checkbox" class="cast-apply-check" aria-label="${escapeHtml(t('voice.cast.apply-aria', 'Apply cast voice to {character}', {character: p.character}))}" data-char="${escapeHtml(p.character)}" ${m ? 'checked' : ''}></td>
                    <td class="small">${escapeHtml(p.character)} <span class="text-muted">(${p.line_count})</span></td>
                    <td>${badge}</td>
                    <td><select class="form-select form-select-sm cast-apply-target" aria-label="${escapeHtml(t('voice.cast.target-aria', 'Cast voice for {character}', {character: p.character}))}" data-char="${escapeHtml(p.character)}">${optionsFor(m ? m.key : '')}</select></td>
                </tr>`;
            }).join('');
        }

        // Apply a cast to the current book (fuzzy match + confirm)
        async function openCastApply() {
            if (!window._selectedCast) { return; }
            const context = {cast: window._selectedCast, book: currentBookFilename,
                bookToken: _voiceSaveSnapshot?.book_token};
            window._castApplyContext = context;
            const panel = document.getElementById('cast-panel');
            panel.innerHTML = '<div class="small text-muted"><i class="fas fa-spinner fa-spin me-1"></i>' + escapeHtml(t('voice.cast.matching', 'Matching characters...')) + '</div>';
            let res;
            try {
                res = await API.post('/api/voice_library/match', { name: context.cast });
            } catch (e) { if (!isCastApplyContextCurrent(context)) { return; } setCastStatus(escapeHtml(getActionErrorMessage(t('voice.cast.match_failed', 'Matching cast voices failed'), e, t('safety.voice.cast_match_recovery', 'Check the selected cast and current book, then reopen Apply cast.'))), true); renderCastMembers(); return; }

            if (!isCastApplyContextCurrent(context)) { return; }
            context.matchBookToken = res.book_token;
            const pool = _getCastMatchPool();
            const anyMatch = res.proposals.some(p => p.match);
            const rows = _renderCastMatchRows(res.proposals, pool);

            panel.innerHTML = `
                <div class="border rounded p-2">
                    <div class="small fw-bold mb-1">${escapeHtml(t('voice.cast.apply-heading', 'Apply "{cast}" to this book', {cast: context.cast}))}</div>
                    <div class="alert alert-light border py-1 px-2 small mb-2"><i class="fas fa-info-circle me-1"></i>${escapeHtml(t('safety.voice.cast_apply_note', 'Review matches before applying.'))} <span class="badge bg-warning text-dark">~score</span> ${escapeHtml(t('safety.voice.cast_apply_note2', "rows are fuzzy guesses — confirm or change the target. Applying replaces those characters' voices. Their saved candidates are kept, and the voice each one has now joins them, unless it is a preset without a persona or any typed text."))}</div>
                    ${anyMatch ? '' : '<div class="alert alert-warning small py-1 px-2">' + escapeHtml(t('voice.cast.no-matches', 'No matches found for this cast.')) + '</div>'}
                    <div class="table-responsive" style="max-height:300px;overflow-y:auto;">
                        <table class="table table-sm table-hover mb-0">
                            <thead class="table-light"><tr><th style="width:30px;"></th><th>${escapeHtml(t('voice.cast.col-character-lines', 'Character (lines)'))}</th><th>${escapeHtml(t('voice.cast.col-match', 'Match'))}</th><th>${escapeHtml(t('voice.cast.col-use', 'Use voice'))}</th></tr></thead>
                            <tbody>${rows}</tbody>
                        </table>
                    </div>
                    <div class="d-flex gap-2 mt-2">
                        <button class="btn btn-sm btn-success" onclick="submitCastApply()"><i class="fas fa-check me-1"></i>${escapeHtml(t('voice.cast.apply-selected', 'Apply selected'))}</button>
                        <button class="btn btn-sm btn-outline-secondary" onclick="renderCastMembers()">${escapeHtml(t('voice.cast.cancel', 'Cancel'))}</button>
                    </div>
                </div>`;
        }

        function isCastApplyContextCurrent(context) {
            return !!context && window._castApplyContext === context
                && context.cast === window._selectedCast && context.book === currentBookFilename
                && context.bookToken === _voiceSaveSnapshot?.book_token;
        }

        // Shared by submitCastApply/submitCastApplyBulk - both build a
        // mapping from the same checked-rows/target-select DOM shape, then
        // diverge only in which endpoint they POST to.
        function _collectCastApplyMapping() {
            const mapping = {};
            document.querySelectorAll('.cast-apply-check:checked').forEach(cb => {
                const char = cb.dataset.char;
                const sel = document.querySelector(`.cast-apply-target[data-char="${CSS.escape(char)}"]`);
                if (sel && sel.value) { mapping[char] = sel.value; }
            });
            return mapping;
        }

        function getCastApplyWarningsHtml(warnings) {
            return (warnings || []).map(warning =>
                `<div class="alert alert-warning py-1 px-2 small mt-1 mb-0">${escapeHtml(warning)}</div>`).join('');
        }

        async function submitCastApply() {
            const context = window._castApplyContext;
            if (!isCastApplyContextCurrent(context)) {
                setCastStatus(escapeHtml(t('safety.voice.cast_changed_apply', 'The cast or book changed. Reopen Apply cast before submitting these matches.')), true);
                return;
            }
            const mapping = _collectCastApplyMapping();
            if (!Object.keys(mapping).length) { setCastStatus(escapeHtml(t('voice.cast.nothing-selected', 'Nothing selected to apply.')), true); return; }
            try {
                const res = await API.post('/api/voice_library/apply', { cast: context.cast, mapping, book_token: context.matchBookToken });
                if (!isCastApplyContextCurrent(context)) { return; }
                setCastStatus(`<i class="fas fa-check text-success me-1"></i>${escapeHtml(res.count === 1 ? t('voice.cast.applied.one', 'Applied {count} voice', {count: res.count}) : t('voice.cast.applied.many', 'Applied {count} voices', {count: res.count}))}${getCastApplyWarningsHtml(res.warnings)}`);
                await loadVoices();  // re-render cards with the applied configs
            } catch (e) { if (!isCastApplyContextCurrent(context)) { return; } setCastStatus(escapeHtml(getActionErrorMessage(t('voice.cast.apply_failed', 'Applying cast voices failed'), e, t('safety.voice.cast_apply_recovery', 'Reload Voices and review the current book assignments before applying again.'))), !isLocalVoiceLoadObsolete(e)); }
        }

        // --- Apply a cast to multiple saved books at once ---

        // Toggle events can combine close and reopen into a later task.
        const castBulkDisclosure = document.getElementById('series-cast-card');
        const castBulkObserver = new MutationObserver(dismissClosedCastBulkWork);
        castBulkObserver.observe(castBulkDisclosure, {attributeFilter: ['open'], attributeOldValue: true});

        function dismissClosedCastBulkWork(records = castBulkObserver.takeRecords()) {
            // Each record gives the state before the change. The next record
            // (or the disclosure itself) tells us whether the attribute disappeared.
            const closed = records.some((record, index) => {
                const next = records[index + 1];
                return record.oldValue !== null && (next ? next.oldValue === null : !castBulkDisclosure.open);
            });
            if (!closed) { return; }
            const submit = document.getElementById('btn-cast-apply-bulk-submit');
            if ((!submit || submit.disabled) && document.getElementById('cast-panel')?.querySelector('[data-cast-bulk-match]')) {
                renderCastMembers();
            }
        }

        // Render a saved-scripts checkbox picker into #cast-panel
        async function openCastApplyBulk() {
            if (!window._selectedCast) { return; }
            window._castApplyContext = null;
            const panel = document.getElementById('cast-panel');
            panel.innerHTML = `
                <div class="border rounded p-2">
                    <div class="small fw-bold mb-2">${escapeHtml(t('voice.cast.bulk-heading', 'Apply "{cast}" to multiple books', {cast: window._selectedCast}))}</div>
                    <div class="d-flex align-items-center gap-2 mb-2 flex-wrap">
                        <button class="btn btn-sm btn-outline-secondary" type="button" onclick="castBulkSelectAll(true)">${escapeHtml(t('voice.cast.select-all', 'Select all'))}</button>
                        <button class="btn btn-sm btn-outline-secondary" type="button" onclick="castBulkSelectAll(false)">${escapeHtml(t('voice.cast.clear', 'Clear'))}</button>
                        <button class="btn btn-sm btn-outline-primary" type="button" onclick="loadCastBulkScripts()"><i class="fas fa-sync me-1"></i>${escapeHtml(t('voice.cast.refresh', 'Refresh'))}</button>
                        <div class="btn-group btn-group-sm" role="group" aria-label="${escapeHtml(t('voice.cast.sort-aria', 'Sort scripts'))}">
                            <button class="btn btn-outline-secondary" type="button" onclick="castBulkSort('az')" title="${escapeHtml(t('voice.cast.sort-az-title', 'Sort by name A→Z'))}">${escapeHtml(t('voice.cast.sort-az', 'A→Z'))}</button>
                            <button class="btn btn-outline-secondary" type="button" onclick="castBulkSort('za')" title="${escapeHtml(t('voice.cast.sort-za-title', 'Sort by name Z→A'))}">${escapeHtml(t('voice.cast.sort-za', 'Z→A'))}</button>
                            <button class="btn btn-outline-secondary" type="button" onclick="castBulkSort('num-asc')" title="${escapeHtml(t('voice.cast.sort-num-asc-title', 'Sort by volume number 1→10'))}">${escapeHtml(t('voice.cast.sort-num-asc', '1→10'))}</button>
                            <button class="btn btn-outline-secondary" type="button" onclick="castBulkSort('num-desc')" title="${escapeHtml(t('voice.cast.sort-num-desc-title', 'Sort by volume number 10→1'))}">${escapeHtml(t('voice.cast.sort-num-desc', '10→1'))}</button>
                        </div>
                        <button class="btn btn-sm btn-outline-secondary" type="button" onclick="castBulkSort('reverse')" title="${escapeHtml(t('voice.cast.reverse-title', 'Reverse current order'))}"><i class="fas fa-exchange-alt me-1"></i>${escapeHtml(t('voice.cast.reverse', 'Reverse'))}</button>
                    </div>
                    <div id="cast-bulk-list" class="border rounded p-2 mb-2" style="max-height:220px;overflow-y:auto;">
                        <span class="text-muted small">${escapeHtml(t('voice.cast.loading', 'Loading…'))}</span>
                    </div>
                    <div class="d-flex gap-2 mt-2">
                        <button class="btn btn-sm btn-success" onclick="openCastApplyBulkMatch()"><i class="fas fa-arrow-right me-1"></i>${escapeHtml(t('voice.cast.continue', 'Continue'))}</button>
                        <button class="btn btn-sm btn-outline-secondary" onclick="renderCastMembers()">${escapeHtml(t('voice.cast.cancel', 'Cancel'))}</button>
                    </div>
                </div>`;
            await loadCastBulkScripts();
        }

        async function loadCastBulkScripts() {
            await _loadScriptList('cast-bulk-list', (scripts) => {
                castBulkScripts = scripts;
                renderCastBulkList();
            });
        }

        function renderCastBulkList() {
            _renderScriptCheckboxList(castBulkScripts, {
                containerId: 'cast-bulk-list',
                checkClass: 'cast-bulk-check',
                idPrefix: 'cb-check-',
            });
        }

        window.castBulkSort = (mode) => {
            _sortScriptList(castBulkScripts, mode);
            renderCastBulkList();
        };

        window.castBulkSelectAll = (on) => _selectAllCheckboxes('cast-bulk-check', on);

        // Fuzzy-match the union of characters across the selected books, then
        // render the same review table as openCastApply but for all of them at once.
        async function openCastApplyBulkMatch() {
            const cast = window._selectedCast;
            if (!cast) { return; }
            const script_names = Array.from(document.querySelectorAll('.cast-bulk-check:checked')).map(cb => cb.dataset.name);
            if (!script_names.length) { setCastStatus(escapeHtml(t('voice.cast.select-book', 'Select at least one book.')), true); return; }
            // A previous close must be handled before this match takes the panel.
            dismissClosedCastBulkWork();
            const panel = document.getElementById('cast-panel');
            const request = (window._castBulkMatchRequest || 0) + 1;
            window._castBulkMatchRequest = request;
            const checkCurrentReview = () => {
                // A reply can resume before the observer callback.
                dismissClosedCastBulkWork();
                return request === window._castBulkMatchRequest && cast === window._selectedCast
                    && document.getElementById('series-cast-card')?.open && panel === document.getElementById('cast-panel')
                    && !!panel.querySelector('[data-cast-bulk-match]');
            };
            panel.innerHTML = '<div data-cast-bulk-match class="small text-muted"><i class="fas fa-spinner fa-spin me-1"></i>' + escapeHtml(t('voice.cast.matching', 'Matching characters...')) + '</div>';
            let res;
            try {
                res = await API.post('/api/voice_library/match_bulk', { name: cast, script_names });
            } catch (e) {
                if (!checkCurrentReview()) { return; }
                setCastStatus(escapeHtml(getActionErrorMessage(t('voice.cast.bulk_match_failed', 'Matching cast voices to saved books failed'), e, t('safety.voice.cast_bulk_match_recovery', 'Check the selected cast and saved books, then reopen the matching step.'))), true);
                renderCastMembers();
                return;
            }

            if (!checkCurrentReview()) { return; }
            const pool = _getCastMatchPool();
            const anyMatch = res.proposals.some(p => p.match);
            const rows = _renderCastMatchRows(res.proposals, pool);

            panel.innerHTML = `
                <div data-cast-bulk-match class="border rounded p-2">
                    <div class="small fw-bold mb-1">${escapeHtml(res.book_count === 1 ? t('voice.cast.bulk-match-heading.one', 'Apply "{cast}" to {count} selected book', {cast, count: res.book_count}) : t('voice.cast.bulk-match-heading.many', 'Apply "{cast}" to {count} selected books', {cast, count: res.book_count}))}</div>
                    <div class="alert alert-light border py-1 px-2 small mb-2"><i class="fas fa-info-circle me-1"></i>${escapeHtml(t('safety.voice.cast_bulk_note', 'Review matches before applying.'))} <span class="badge bg-warning text-dark">~score</span> ${escapeHtml(t('safety.voice.cast_bulk_note2', "rows are fuzzy guesses — confirm or change the target. Each book only receives entries for characters that appear in it. Applying replaces those characters' voices in that book's saved config. Their saved candidates are kept, and the voice each one has now joins them, unless it is a preset without a persona or any typed text."))}</div>
                    ${anyMatch ? '' : '<div class="alert alert-warning small py-1 px-2">' + escapeHtml(t('voice.cast.no-matches', 'No matches found for this cast.')) + '</div>'}
                    <div class="table-responsive" style="max-height:300px;overflow-y:auto;">
                        <table class="table table-sm table-hover mb-0">
                            <thead class="table-light"><tr><th style="width:30px;"></th><th>${escapeHtml(t('voice.cast.col-character-total', 'Character (total lines)'))}</th><th>${escapeHtml(t('voice.cast.col-match', 'Match'))}</th><th>${escapeHtml(t('voice.cast.col-use', 'Use voice'))}</th></tr></thead>
                            <tbody>${rows}</tbody>
                        </table>
                    </div>
                    <div class="d-flex gap-2 mt-2">
                        <button class="btn btn-sm btn-success" id="btn-cast-apply-bulk-submit"><i class="fas fa-check me-1"></i>${escapeHtml(t('voice.cast.apply-selected', 'Apply selected'))}</button>
                        <button class="btn btn-sm btn-outline-secondary" onclick="renderCastMembers()">${escapeHtml(t('voice.cast.cancel', 'Cancel'))}</button>
                    </div>
                </div>`;
            document.getElementById('btn-cast-apply-bulk-submit').onclick = () => submitCastApplyBulk(script_names, cast, checkCurrentReview);
        }

        let castApplyBulkPending = false;
        async function submitCastApplyBulk(script_names, cast, checkCurrentReview) {
            if (castApplyBulkPending || !checkCurrentReview()) { return; }
            const mapping = _collectCastApplyMapping();
            if (!Object.keys(mapping).length) { setCastStatus(escapeHtml(t('voice.cast.nothing-selected', 'Nothing selected to apply.')), true); return; }
            const panel = document.getElementById('cast-panel');
            const button = document.getElementById('btn-cast-apply-bulk-submit');
            const wasDisabled = button?.disabled;
            castApplyBulkPending = true;
            if (button) { button.disabled = true; }
            try {
                const res = await API.post('/api/voice_library/apply_bulk', { cast, mapping, script_names: [...script_names] });
                if (!checkCurrentReview()) { return; }
                const successful = res.results.filter(row => !row.error);
                const failed = res.results.length - successful.length;
                const failedText = failed ? t('voice.cast.bulk-summary-failed', '; {count} failed', {count: failed}) : '';
                const summary = successful.length
                    ? (successful.length === 1 ? t('voice.cast.bulk-summary-applied.one', 'Applied to {count} book{failed}', {count: successful.length, failed: failedText}) : t('voice.cast.bulk-summary-applied.many', 'Applied to {count} books{failed}', {count: successful.length, failed: failedText}))
                    : t('voice.cast.bulk-summary-none', 'No books updated{failed}', {failed: failedText});
                const total = successful.reduce((sum, r) => sum + r.count, 0);
                const rows = res.results.map(r => `
                    <li class="list-group-item d-flex justify-content-between align-items-center py-1 px-2 small">
                        <div>${escapeHtml(r.name)}${getCastApplyWarningsHtml(r.warnings)}</div>
                        <span class="${r.error ? 'text-danger' : 'text-muted'}">${r.error ? escapeHtml(r.message_key
                            ? describeApiError({message: r.error, messageKey: r.message_key, messageValues: r.message_values})
                            : r.error) : escapeHtml(t('voice.cast.bulk-row-applied', '{count} applied', {count: r.count}))}</span>
                    </li>`).join('');
                panel.innerHTML = `
                    <div class="border rounded p-2">
                        <div class="small fw-bold mb-1">${escapeHtml(t('voice.cast.bulk-result-heading', '{summary} — cast "{cast}"', {summary, cast}))}</div>
                        <div class="alert alert-light border py-1 px-2 small mb-2"><i class="fas fa-info-circle me-1"></i>${escapeHtml(total === 1 ? t('voice.cast.bulk-total.one', '{count} voice applied in total, across the selected saved books. Your currently loaded book\'s voice settings and audio are unchanged. To use a saved book\'s updated voices, load it from Saved Scripts; loading replaces the current script and chunks.', {count: total}) : t('voice.cast.bulk-total.many', '{count} voices applied in total, across the selected saved books. Your currently loaded book\'s voice settings and audio are unchanged. To use a saved book\'s updated voices, load it from Saved Scripts; loading replaces the current script and chunks.', {count: total}))}</div>
                        <ul class="list-group list-group-flush border rounded mb-2">${rows || '<li class="list-group-item small text-muted py-2 px-2">' + escapeHtml(t('voice.cast.bulk-no-books', 'No books updated.')) + '</li>'}</ul>
                        <button class="btn btn-sm btn-outline-secondary" onclick="renderCastMembers()">${escapeHtml(t('voice.cast.done', 'Done'))}</button>
                    </div>`;
                setCastStatus(`${failed || !successful.length ? '' : '<i class="fas fa-check text-success me-1"></i>'}${escapeHtml(summary)}`,
                    failed > 0 || successful.length === 0);
            } catch (e) {
                if (!checkCurrentReview()) { return; }
                setCastStatus(escapeHtml(getActionErrorMessage(t('voice.cast.bulk_failed', 'Applying cast to saved books failed'), e, t('safety.voice.cast_bulk_recovery', 'Review the selected saved books and their voice assignments before applying again; some books may already have been updated.'))), true);
            } finally {
                castApplyBulkPending = false;
                if (button) { button.disabled = wasDisabled; }
            }
        }

        // Identity anchors that take over from a line onward (#603): shown under
        // the character's style, added from the Editor ("Voice changes here").
        function renderStyleTimeline(name, config) {
            const timeline = config?.style_timeline;
            const points = Array.isArray(timeline) ? timeline.filter(p => p && typeof p === 'object') : [];
            if (!points.length) { return ''; }
            return `<div class="small text-muted mt-1">${escapeHtml(t('voice.cast.style-changes', 'Changes:'))}` + points.map(point => {
                const storedIndex = getStyleTimelineActionIndex(point.from_index === undefined ? '0' : point.from_index);
                const displayIndex = getStyleTimelineActionIndex(point.display_index ?? storedIndex);
                const style = point.character_style ?? '';
                const label = displayIndex === null ? style : t('voice.cast.style-from', 'from line {line}: {style}',
                    {line: String(BigInt(displayIndex) + 1n), style});
                const remove = storedIndex === null ? '' : ` <a href="#" data-delete-key="${escapeHtml(point.delete_key || '')}" title="${escapeHtml(t('voice.cast.style-remove-title', 'Remove'))}" onclick="removeStylePoint(${getInlineStringArgument(name)}, ${getInlineStringArgument(storedIndex)}, this, ${point.from_uid ? getInlineStringArgument(point.from_uid) : 'null'}, ${getInlineStringArgument(displayIndex ?? storedIndex)}); return false;">&times;</a>`;
                return ` <span class="badge bg-light text-dark border">${escapeHtml(label)}${remove}</span>`;
            }).join('') + `</div>`;
        }

        function getStyleTimelineActionIndex(value) {
            if (typeof value === 'number' && !Number.isSafeInteger(value)) { return null; }
            if ((typeof value !== 'string' && typeof value !== 'number') || !/^[0-9]+$/.test(String(value))) { return null; }
            const decimal = String(value).replace(/^0+(?=\d)/, '');
            const limit = String(Number.MAX_SAFE_INTEGER);
            return decimal.length < limit.length || (decimal.length === limit.length && decimal <= limit) ? decimal : null;
        }

        async function removeStylePoint(name, fromIndex, button = null, fromUid = null, displayIndex = null) {
            const index = getStyleTimelineActionIndex(fromIndex);
            if (index === null) { return; }
            const position = getStyleTimelineActionIndex(displayIndex) ?? index;
            try {
                await applyConfirmedVoiceRemoval(button, formatUiSafetyText('safety.voice.style_remove', 'Remove the voice-style change for {name} from line {line}? Existing rendered audio is not changed.', {name, line: String(BigInt(position) + 1n)}), async () => {
                    const query = new URLSearchParams();
                    if (_voiceCardsBookToken) { query.set('book_token', _voiceCardsBookToken); }
                    if (fromUid) { query.set('from_uid', fromUid); }
                    else { query.set('legacy_only', 'true'); }
                    if (button?.dataset?.deleteKey) { query.set('delete_key', button.dataset.deleteKey); }
                    await API.del(`/api/voices/${encodeURIComponent(name)}/style_timeline/${index}?${query}`);
                    await loadVoices();
                });
            } catch (e) {
                showActionError(t('voice.cast.style_remove_failed', 'Could not remove'), e, t('safety.voice.style_remove_recovery', 'Reload Voices to check whether the voice-style change was removed before trying again.'));
            }
        }

        // Voices tab: a character whose settled age/gender changes (#653) gets
        // one voice per state. Library voices nobody uses come first, then
        // ones other characters use, then generating an age version. Nothing
        // changes audio until Apply.
        function getVoiceStateDefault(state, applied, index) {
            const point = getAppliedVoiceStatePoint(state.from_index, applied);
            if (point) { return point.version_id ? `version:${point.version_id}` : 'main'; }
            const sources = state.sources || {};
            if (state.state_version && (sources.versions || []).some(version => version.version_id === state.state_version)) {
                return `version:${state.state_version}`;
            }
            if (index === 0) { return 'main'; }
            if ((sources.versions || []).length) { return `version:${sources.versions[0].version_id}`; }
            if ((sources.library_unused || []).length) { return `library:${sources.library_unused[0].adapter_id}`; }
            if ((sources.library_used || []).length) { return `library:${sources.library_used[0].adapter_id}`; }
            return 'main';
        }

        function renderVoiceStateRows(data, speaker = t('voice.states.this-character', 'this character')) {
            const states = (data && data.states) || [];
            const clear = `<button class="btn btn-sm btn-outline-secondary" type="button" aria-label="${escapeHtml(t('voice.states.clear-aria', 'Clear voice changes for {speaker}', {speaker}))}" onclick="clearVoiceStates(this)">${t('voice.states.clear', 'Clear')}</button>`;
            if (!states.length) {
                return `<div class="small text-muted">${t('voice.states.none', 'No detected change in age or gender for this character.')}</div>${data?.applied?.length ? `<div class="mt-1">${clear}</div>` : ''}`;
            }
            const option = (value, label, selected) => `<option value="${escapeHtml(value)}" ${value === selected ? 'selected' : ''}>${escapeHtml(label)}</option>`;
            const rows = states.map((state, index) => {
                const sources = state.sources || {};
                const selected = getVoiceStateDefault(state, data.applied, index);
                const mapped = Number.isSafeInteger(state.from_index) && state.from_index >= 0;
                const where = mapped ? t('voice.states.from-line', 'from line {line}', {line: state.from_index + 1})
                    : t('voice.states.line-not-found', 'line not found in the Editor yet');
                const library = (c, usedBy) => option(`library:${c.adapter_id}`, usedBy === null
                    ? t('voice.states.library-option-unused', '{name} · {gender} · {age} · unused', {name: c.name, gender: c.gender, age: c.age_group})
                    : t('voice.states.library-option-used', '{name} · {gender} · {age} · used by {books}', {name: c.name, gender: c.gender, age: c.age_group, books: usedBy.join(', ')}), selected);
                const options = [option('main', t('voice.states.main', 'Main voice'), selected),
                    ...(sources.versions || []).map(v => option(`version:${v.version_id}`, t('voice.states.option-version', 'Version: {version}', {version: v.version_id}), selected)),
                    // the applied version, even when it no longer ranks as a match
                    ...(selected.startsWith('version:') && !(sources.versions || []).some(v => `version:${v.version_id}` === selected)
                        ? [option(selected, t('voice.states.option-version', 'Version: {version}', {version: selected.slice(8)}), selected)] : []),
                    ...(sources.library_unused || []).map(c => library(c, null)),
                    ...(sources.library_used || []).map(c => library(c, c.used_by || []))]
                    .join('');
                const generate = sources.offer_generate
                    ? `<button class="btn btn-sm btn-link p-0" type="button" data-age="${escapeHtml(state.age_group)}" onclick="generateAgeVersion(this, this.dataset.age)">${escapeHtml(t('voice.states.generate-age', 'Generate {age} version', {age: state.age_group.replace(/_/g, ' ')}))}</button>` : '';
                return `<div class="voice-state-row small mt-1" data-from-index="${mapped ? state.from_index : ''}" data-uid="${escapeHtml(state.uid || '')}" data-age="${escapeHtml(state.age_group)}">`
                    + `<div>${escapeHtml(state.gender)} · ${escapeHtml(state.age_group.replace(/_/g, ' '))}${state.chapter ? `, ${escapeHtml(state.chapter)}` : ''} <span class="text-muted">(${escapeHtml(where)})</span></div>`
                    + (state.possible_gender_reveal ? `<div class="alert alert-warning py-1 px-2 mb-1" role="note">${t('voice.states.identity-reveal', 'Possible identity reveal: the text may have misidentified this character earlier. Review their actual voice; a gender label change alone does not require a different voice.')}</div>` : '')
                    + `<select class="form-select form-select-sm voice-state-source" onchange="this.dataset.changed = 'true'" aria-label="${escapeHtml(t('voice.states.voice-aria', 'Voice for {speaker}, {gender}, {age}, {where}', {speaker, gender: state.gender, age: state.age_group.replace(/_/g, ' '), where}))}"${mapped ? '' : ' disabled'}>${options}</select>${generate}</div>`;
            }).join('');
            const revealHelp = `<div class="small mt-2">${t('voice.states.reveal-help', 'Narrative age and gender labels are evidence, not instructions to change the voice. For one consistent voice, set the character’s base voice and choose Main voice for every segment.')} <button class="btn btn-sm btn-outline-secondary" type="button" aria-label="${escapeHtml(t('voice.states.choose-main-aria', 'Choose Main voice throughout for {speaker}', {speaker}))}" onclick="chooseMainVoiceStates(this)">${t('voice.states.choose-main', 'Choose Main voice throughout')}</button> ${t('voice.states.review-then-apply', 'Review, then Apply.')}</div>`;
            return rows + revealHelp + `<div class="mt-1"><button class="btn btn-sm btn-primary" type="button" aria-label="${escapeHtml(t('voice.states.apply-aria', 'Apply voice changes for {speaker}', {speaker}))}" onclick="applyVoiceStates(this)">${t('voice.states.apply', 'Apply')}</button> ${clear}</div>`;
        }

        function chooseMainVoiceStates(button) {
            const card = button.closest('.voice-card');
            if (!card || button.disabled) { return; }
            card.querySelectorAll('.voice-state-source').forEach(select => {
                if (!select.disabled) {
                    select.value = 'main';
                    select.dataset.changed = 'true';
                }
            });
        }

        const pendingVoiceStateLoads = new WeakMap();
        function getVoiceStateEditorSnapshot(target) {
            return JSON.stringify({html: target.innerHTML,
                choices: [...(target.querySelectorAll?.('.voice-state-source') || [])].map(select => select.value)});
        }

        async function openVoiceStates(button) {
            const card = button.closest('.voice-card');
            const speaker = card?.dataset.voice;
            const target = card?.querySelector('.voice-state-rows');
            if (!speaker || !target || pendingVoiceStateLoads.has(target)) { return; }
            const book = currentBookFilename;
            if (pendingVoiceStateSaves.has(`${book}\0${speaker}`)) {
                showToast(t('voice.states.save-pending', 'Wait for these voice changes to finish saving before refreshing the panel.'), 'warning');
                return;
            }
            const wasDisabled = button.disabled;
            const empty = !target.innerHTML.trim();
            const canReplaceError = empty || target.innerHTML.includes('data-voice-states-error="1"');
            pendingVoiceStateLoads.set(target, true);
            button.disabled = true;
            button.setAttribute('aria-busy', 'true');
            if (empty) { target.innerHTML = `<div class="small text-muted" role="status">${t('voice.states.loading', 'Loading voice changes…')}</div>`; }
            const snapshot = getVoiceStateEditorSnapshot(target);
            const isCurrent = () => book === currentBookFilename && card.isConnected !== false && target.isConnected !== false;
            try {
                const data = await API.get(`/api/voices/${encodeURIComponent(speaker)}/state_timeline`);
                if (!isCurrent()) { return; }
                if (getVoiceStateEditorSnapshot(target) !== snapshot) {
                    showToast(t('voice.states.edited-while-loading', 'Voice changes were edited while loading. Your current choices were kept; reopen the panel when ready to refresh.'), 'warning');
                    return;
                }
                window._voiceStateSuggestions = window._voiceStateSuggestions || {};
                window._voiceStateSuggestions[speaker] = data;
                target.innerHTML = renderVoiceStateRows(data, speaker);
            } catch (e) {
                console.debug('Could not load voice changes:', e);
                if (!isCurrent()) { return; }
                const isDamaged = e?.messageKey === 'error.voice.timeline_malformed'
                    || e?.messageKey === 'error.voice.timeline_invalid_voice_data';
                const canClear = isDamaged && e?.data?.can_clear === true
                    && typeof e?.data?.timeline_revision === 'string' && e.data.timeline_revision.length > 0;
                let message;
                if (canClear) {
                    window._voiceStateSuggestions = window._voiceStateSuggestions || {};
                    window._voiceStateSuggestions[speaker] = {
                        timeline_revision: e.data.timeline_revision,
                        damaged: true,
                    };
                    message = t('voice.states.load-damaged-clearable', 'Saved voice changes for {speaker} are damaged. Clear them to reset voice changes (a backup copy is saved first), or restore voice_config.json.', {speaker});
                } else if (isDamaged) {
                    message = t('voice.states.load-damaged', 'Saved voice changes could not be read because voice_config.json is damaged. Restore voice_config.json from a backup, then retry.');
                } else if (typeof e?.status === 'number') {
                    const described = (typeof e.messageKey === 'string' && e.messageKey && typeof describeApiError === 'function')
                        ? describeApiError(e) : '';
                    message = described || t('voice.states.load-refused', 'Voice changes could not be loaded (server error {status}). Reload Voices and retry.', {status: e.status});
                } else {
                    message = t('voice.states.load-failed', 'Voice changes could not be loaded. Check that Alexandria is running, then retry.');
                }
                if (canReplaceError && getVoiceStateEditorSnapshot(target) === snapshot) {
                    const clearBtn = canClear
                        ? ` <button type="button" class="btn btn-sm btn-outline-danger" aria-label="${escapeHtml(t('voice.states.clear-aria', 'Clear voice changes for {speaker}', {speaker}))}" onclick="clearVoiceStates(this)">${t('voice.states.clear', 'Clear')}</button>`
                        : '';
                    target.innerHTML = `<div class="small text-warning" role="status" data-voice-states-error="1">${escapeHtml(message)}${clearBtn} <button type="button" class="btn btn-sm btn-outline-secondary" onclick="openVoiceStates(this)">${t('voice.states.retry', 'Retry voice changes')}</button></div>`;
                }
                showToast(message, 'warning');
            } finally {
                pendingVoiceStateLoads.delete(target);
                button.disabled = wasDisabled;
                button.removeAttribute('aria-busy');
            }
        }

        const pendingVoiceStateSaves = new Set();
        async function applyVoiceStateSave(button, speaker, label, save, confirmation = null) {
            const card = button.closest('.voice-card');
            const book = currentBookFilename;
            const bookToken = _voiceSaveSnapshot?.book_token;
            const key = `${book}\0${speaker}`;
            if (pendingVoiceStateSaves.has(key) || button.disabled) { return; }
            pendingVoiceStateSaves.add(key);
            const controls = [...(card.querySelectorAll?.('.voice-state-rows button, .voice-state-source') || []), button]
                .filter((field, index, all) => all.indexOf(field) === index)
                .map(field => ({field, disabled: field.disabled}));
            const original = button.innerHTML;
            controls.forEach(({field}) => { field.disabled = true; });
            button.textContent = label;
            button.setAttribute?.('aria-busy', 'true');
            const isCurrent = () => currentBookFilename === book && bookToken === _voiceSaveSnapshot?.book_token && card.isConnected !== false;
            try {
                if (!bookToken) { throw new Error(t('voice.states.reload-first', 'Reload Voices before saving changes for this book.')); }
                if (confirmation && !await showConfirm(confirmation, {title: t('safety.voice.clear_states.title', 'Replace voice changes?'), actionLabel: t('safety.voice.clear_states.action', 'Clear voice changes'), danger: true})) { return; }
                if (!isCurrent()) { showToast(t('safety.voice.clear_states.book_changed', 'The book changed. Review the current voice changes before saving.'), 'warning'); return; }
                await flushVoiceSaves();
                if (!isCurrent()) { throw new Error(t('safety.voice.clear_states.book_changed_saving', 'The book changed while saving the main voice; review voice changes again.')); }
                await save(isCurrent, bookToken);
            } finally {
                pendingVoiceStateSaves.delete(key);
                controls.forEach(({field, disabled}) => { field.disabled = disabled; });
                button.innerHTML = original;
                button.removeAttribute?.('aria-busy');
            }
        }

        function getAppliedVoiceStatePoint(index, applied) {
            for (let i = (applied?.length || 0) - 1; i >= 0; i--) {
                const point = applied[i];
                if (point && (point.display_index ?? point.from_index) === index) { return point; }
            }
        }

        function getPreviousVoiceStateVersion(points, before) {
            let position = -1;
            let version = null;
            for (const point of points) {
                const index = point?.display_index ?? point?.from_index;
                if (Number.isSafeInteger(index) && index < before && index >= position) {
                    position = index;
                    version = point.version_id ?? null;
                }
            }
            return version;
        }

        async function applyVoiceStates(button) {
            const card = button.closest('.voice-card');
            const speaker = card?.dataset.voice;
            const data = (window._voiceStateSuggestions || {})[speaker];
            if (!speaker || !data) { return; }
            const candidates = new Map();
            for (const state of data.states || []) {
                for (const c of [...(state.sources?.library_unused || []), ...(state.sources?.library_used || [])]) {
                    candidates.set(c.adapter_id, JSON.parse(JSON.stringify(c)));
                }
            }
            const rows = [...card.querySelectorAll('.voice-state-row')].map(row => {
                const select = row.querySelector('.voice-state-source');
                return {fromIndex: row.dataset.fromIndex, uid: row.dataset.uid || undefined, age: row.dataset.age,
                    value: select?.value || 'main', changed: select?.dataset?.changed === 'true'};
            });
            const added = [], skipped = [];
            const applied = data.applied || [];
            const removed = new Set();
            const mappedRows = rows.filter(row => row.fromIndex !== '');
            const allMain = mappedRows.every(row => row.value === 'main') && mappedRows.some(row => row.changed);
            const replay = (data.applied === null || applied.length) && mappedRows.every(row => {
                const active = getPreviousVoiceStateVersion(applied, Number(row.fromIndex) + 1);
                return !row.changed && row.value === (active ? `version:${active}` : 'main');
            });
            const versions = JSON.parse(JSON.stringify(window._voicesByName?.[speaker]?.config?.versions || {}));
            try {
                await applyVoiceStateSave(button, speaker, t('voice.states.applying', 'Applying…'), async (isCurrent, bookToken) => {
                for (const [position, row] of (replay ? [] : rows).entries()) {
                    if (!isCurrent()) { throw new Error(t('safety.voice.clear_states.book_changed_remaining', 'The book changed; remaining voice changes were not saved.')); }
                    const value = row.value;
                    if (row.fromIndex === '') {
                        // No safe Editor boundary for this state: skip it and say so,
                        // instead of refusing every other state (#1040 review C11).
                        if (value !== 'main') { skipped.push(row.age.replaceAll('_', ' ')); }
                        continue;
                    }
                    const fromIndex = Number(row.fromIndex);
                    let versionId;
                    if (value === 'main') {
                        versionId = null;
                    } else if (value.startsWith('version:')) {
                        versionId = value.slice(8);
                    } else if (value.startsWith('library:')) {
                        const chosen = candidates.get(value.slice(8));
                        if (!chosen) { continue; }
                        versionId = Object.keys(versions).find(id => versions[id]?.age_group === row.age
                            && Object.keys(chosen.config).every(key => versions[id][key] === chosen.config[key]));
                        if (!versionId) {
                            const base = `${row.age}-${chosen.adapter_id}`.slice(0, 80);
                            versionId = base;
                            let suffix = 1;
                            while (Object.prototype.hasOwnProperty.call(versions, versionId)) {
                                const tail = `-${suffix++}`;
                                versionId = base.slice(0, 80 - tail.length) + tail;
                            }
                            await API.post(`/api/voices/${encodeURIComponent(speaker)}/versions`, {
                                version_id: versionId, age_group: row.age, config: chosen.config, book_token: bookToken});
                            versions[versionId] = {...chosen.config, age_group: row.age};
                        }
                    } else {
                        continue;
                    }
                    const next = rows[position + 1];
                    const end = allMain || !next ? data.chunk_count ?? Infinity
                        : next.fromIndex === '' ? fromIndex + 1 : Number(next.fromIndex);
                    const boundary = getAppliedVoiceStatePoint(fromIndex, applied);
                    const keepBoundary = boundary && (boundary.version_id ?? null) === versionId;
                    for (const point of applied) {
                        const index = point?.display_index ?? point?.from_index;
                        if (Number.isSafeInteger(index) && index < end
                                && (index > fromIndex || (index === fromIndex && !keepBoundary))) {
                            removed.add(point);
                        }
                    }
                    if (!keepBoundary && getPreviousVoiceStateVersion(
                            applied.filter(point => !removed.has(point)).concat(added), fromIndex) !== versionId) {
                        added.push({from_index: fromIndex, from_uid: row.uid, version_id: versionId});
                    }
                }
                const points = replay ? data.applied : applied.filter(point => !removed.has(point)).concat(added);
                const changed = removed.size > 0 || added.length > 0;
                if (!isCurrent()) { throw new Error(t('safety.voice.clear_states.book_changed_timeline', 'The book changed; the voice timeline was not saved.')); }
                await API.post(`/api/voices/${encodeURIComponent(speaker)}/version_timeline`, {
                    points, book_token: bookToken,
                    ...(changed ? {expected_chunks_revision: data.chunks_revision} : {}),
                    expected_timeline_revision: data.timeline_revision
                });
                if (!isCurrent()) { return; }
                await loadVoices();
                showToast(t('voice.states.saved', 'Voice changes saved for {speaker}. Affected lines are pending; use Render Pending in the Editor to regenerate them.', {speaker}), 'success');
                if (skipped.length) {
                    showToast(formatUiSafetyText('safety.voice.states_not_applied', 'Not applied (no safe Editor boundary): {ages}. Rebuild chunks, then apply again.', {ages: skipped.join(', ')}), 'warning');
                }
                });
            } catch (e) { showActionError(t('voice.states.apply-failed', 'Could not apply voice changes'), e, t('voice.states.apply-recovery', 'Review the current book and saved voice changes before applying again; some version writes may have completed.')); }
        }

        async function clearVoiceStates(button) {
            const speaker = button.closest('.voice-card')?.dataset.voice;
            if (!speaker) { return; }
            const stateInfo = window._voiceStateSuggestions?.[speaker];
            const revision = stateInfo?.timeline_revision;
            const confirmText = stateInfo?.damaged === true
                ? formatUiSafetyText('safety.voice.clear_states_damaged', 'Clear all saved voice changes for {speaker}? All lines of {speaker}, and of characters that use this voice, will become pending and need regeneration; a backup of voice_config.json will be saved first, and previous audio files remain on disk.', {speaker})
                : formatUiSafetyText('safety.voice.clear_states', 'Clear all saved voice changes for {speaker}? Affected lines will become pending and need regeneration; previous audio files remain on disk.', {speaker});
            try {
                await applyVoiceStateSave(button, speaker, t('voice.states.clearing', 'Clearing…'), async (isCurrent, bookToken) => {
                    if (!revision) { throw new Error(t('voice.states.reload-first', 'Reload Voices before saving changes for this book.')); }
                    const query = new URLSearchParams({book_token: bookToken, expected_timeline_revision: revision});
                    const result = await API.del(`/api/voices/${encodeURIComponent(speaker)}/version_timeline?${query}`);
                    if (!isCurrent()) { return; }
                    await loadVoices();
                    const message = result?.backup
                        ? t('voice.states.cleared-backup', '{speaker} uses the main voice throughout. A backup of the previous voice_config.json was saved as {backup}. Affected lines are pending; use Render Pending in the Editor.', {speaker, backup: result.backup})
                        : t('voice.states.cleared', '{speaker} uses the main voice throughout. Affected lines are pending; use Render Pending in the Editor.', {speaker});
                    showToast(message, 'success');
                }, confirmText);
            } catch (e) { showActionError(t('voice.states.clear-failed', 'Could not clear voice changes'), e, t('voice.states.clear-recovery', 'Reload Voices to check whether the saved changes were cleared before trying again.')); }
        }

        // Editor: from this line on, this character sounds different (an aged
        // character, a time skip). The anchor is prefixed to every later line's
        // instruct on the CustomVoice path; measured to hold pitch to 2.5 st
        // over a run where per-line instructs alone wander 3.5.
        async function voiceChangesHere(chunkId) {
            const row = document.querySelector(`#chunks-table-body tr[data-id="${chunkId}"]`);
            const getSpeaker = () => row ? (row.querySelector('.chunk-speaker')?.value || row.querySelector('select')?.value || '') : '';
            const speaker = getSpeaker();
            const uid = row?.dataset?.uid;
            const bookToken = row?.dataset?.bookToken;
            if (!speaker) { showToast(t('voice.change.pick-speaker', "Pick the line's speaker first."), 'warning'); return; }
            const book = currentBookFilename;
            const current = (window._voicesByName && window._voicesByName[speaker])?.config || {};
            try {
                const values = await showPresetEditor({title: t('voice.change.edit-title', 'Voice change from line {line} for {speaker}', {line: chunkId + 1, speaker}),
                    nameLabel: t('voice.change.style-label', 'Character style'), name: current.character_style || current.default_style || '',
                    allowEmptyName: true, includeDescription: false, actionLabel: t('voice.change.save-action', 'Save change point'),
                    helperText: t('voice.change.help', 'Describe how the character sounds from this line on. Leave empty to remove this change point. Regenerate later lines to hear the change.')});
                if (!values) { return; }
                if (book !== currentBookFilename || row?.isConnected === false || getSpeaker() !== speaker
                    || row?.dataset?.uid !== uid || row?.dataset?.bookToken !== bookToken) {
                    showToast(t('voice.change.changed', 'The book or line speaker changed. Review it before saving the change point.'), 'warning'); return;
                }
                await API.post(`/api/voices/${encodeURIComponent(speaker)}/style_timeline`, {
                    from_index: chunkId, from_uid: uid, expected_book_token: bookToken, character_style: values.name
                });
                if (book === currentBookFilename) { await loadVoices(); }
                showToast(values.name
                    ? t('voice.change.saved', '{speaker} changes from line {line}. Regenerate the later lines to hear it.', {speaker, line: chunkId + 1})
                    : t('voice.change.removed', 'Change point at line {line} removed.', {line: chunkId + 1}), 'success', 8000);
            } catch (e) {
                showActionError(t('voice.change.save-failed', 'Could not save the change'), e, t('voice.change.save-failed-recovery', 'Review the current book, line speaker and saved change point before saving again.'));
            }
        }

        function collectVoiceConfig() {
            const cards = document.querySelectorAll('.voice-card');
            // Null-prototype maps: a script-supplied speaker named
            // "__proto__" (or constructor/toString/...) must become an OWN
            // serialized entry, not invoke the Object.prototype __proto__
            // setter and silently drop the assignment.
            const config = Object.create(null);
            const skippedDamaged = new Set();
            const editedCards = new Set();
            const modelsById = getLoraModelsById();

            cards.forEach(card => {
                const name = getVoiceCardKey(card);
                const metadata = getVoiceCardMetadata(card);
                const alias = card.querySelector('.alias-select') ? card.querySelector('.alias-select').value : '';
                const type = card.querySelector('.voice-type:checked').value;

                if (type === 'ensemble') {
                    config[name] = {
                        type: 'ensemble',
                        members: Array.from(card.querySelectorAll('.ensemble-member:checked')).map(cb => cb.value),
                        seed: "-1"
                    };
                } else if (type === 'custom') {
                    config[name] = {
                        type: 'custom',
                        voice: card.querySelector('.voice-select').value,
                        character_style: card.querySelector('.character-style').value,
                        seed: "-1"
                    };
                } else if (type === 'clone') {
                    config[name] = {
                        type: 'clone',
                        ref_text: card.querySelector('.ref-text').value,
                        ref_audio: card.querySelector('.ref-audio').value,
                        character_style: metadata.type === 'clone' ? (metadata.character_style || '') : '',
                        default_style: metadata.type === 'clone' ? (metadata.default_style || '') : '',
                        description: getVoiceCardDescription(card),
                        seed: "-1"
                    };
                } else if (type === 'builtin_lora') {
                    const adapterId = card.querySelector('.builtin-lora-select').value;
                    const adapterEntry = modelsById.get(adapterId);
                    // Preserve the stored path for the SAME asset when
                    // the catalog is unavailable/missing the entry
                    // (DS3002): an empty path would make the speaker
                    // unrenderable after any autosave. A real adapter
                    // replacement never inherits the old path.
                    const storedPath = (metadata.type === 'builtin_lora'
                        && (metadata.adapter_id || '') === adapterId
                        && typeof metadata.adapter_path === 'string') ? metadata.adapter_path : '';
                    config[name] = {
                        type: 'builtin_lora',
                        adapter_id: adapterId,
                        adapter_path: adapterEntry?.adapter_path || adapterEntry?.path || storedPath,
                        character_style: card.querySelector('.builtin-lora-style').value,
                        seed: "-1"
                    };
                } else if (type === 'lora') {
                    const adapterId = card.querySelector('.lora-adapter-select').value;
                    const adapterEntry = modelsById.get(adapterId);
                    const storedPath = (metadata.type === 'lora'
                        && (metadata.adapter_id || '') === adapterId
                        && typeof metadata.adapter_path === 'string') ? metadata.adapter_path : '';
                    config[name] = {
                        type: 'lora',
                        adapter_id: adapterId,
                        adapter_path: adapterEntry?.adapter_path || adapterEntry?.path || storedPath || (adapterId ? `lora_models/${adapterId}` : ''),
                        character_style: card.querySelector('.lora-character-style').value,
                        seed: "-1"
                    };
                } else if (type === 'design') {
                    config[name] = {
                        type: 'design',
                        description: card.querySelector('.design-description').value,
                        seed: "-1"
                    };
                }
                const presentation = card.querySelector('.voice-presentation');
                if (presentation) { config[name].voice_presentation = presentation.value.trim(); }
                // Explicitly clear aliases; omitted fields retain their saved values.
                config[name].alias_of = alias || null;
                const readyBox = card.querySelector('.voice-ready');
                if (readyBox) {
                    config[name].ready = !!readyBox.checked;
                }
                const preserved = { ...metadata };
                // Form fields describe the selected voice type; retain all
                // other server metadata without copying inactive voice inputs.
                // The narrator strategy is owned by its dedicated
                // endpoint (saveNarratorStrategy -> /api/narrator/strategy):
                // ordinary card saves must OMIT it so the guarded save's
                // exclude-unset merge preserves the server-acknowledged
                // value. Preserving it from _voicesByName here would
                // re-send the pre-ACK value (including drafts captured
                // while the strategy POST was in flight) and silently
                // revert the acknowledged strategy.
                for (const key of [...getVoiceFormKeys('design'), 'alias_of', 'ready', 'narrator_strategy']) {
                    delete preserved[key];
                }
                config[name] = { ...preserved, ...config[name], seed: String(card.querySelector('.voice-seed')?.value ?? metadata.seed ?? config[name].seed).trim() || "-1" };
                // Adapter pin seam (DS3047): on an apparent type/id
                // change, OMIT the pin entirely so the guarded save's
                // canonical omitted-pin helper (manifest-resolved
                // identity) decides preserve-vs-clear. Sending an
                // explicit null here would bypass that decision and
                // unpin a renamed same-asset adapter. The preserved
                // metadata P must not be sent on a true replacement
                // either, hence the delete (not a null assignment).
                // Same type+id keeps the preserved pin byte-identically.
                { const oldType = metadata.type || 'custom';
                  const newType = config[name].type || '';
                  const isLoRA = t => t === 'lora' || t === 'builtin_lora';
                  if ((isLoRA(oldType) || isLoRA(newType)) && (oldType !== newType || (metadata.adapter_id || '') !== (config[name].adapter_id || ''))) {
                      delete config[name].adapter_generation_sha256;
                  } }
                // A voice that nobody edited stays as it is saved. The page writes some values in another
                // form (seed 7 as "7", no style as ""), and that alone would reset the finished audio
                // (#3674). After an edit the page's values count until the next redraw, because an edit
                // that was saved and then undone has to be saved again.
                // The server refuses every save of a character with damaged saved data, so there
                // an undone edit was never saved.
                const refused = isVoiceSaveRefused(window._voicesByName?.[card.dataset.voice]?.config);
                const voiceUnedited = (refused || !card.dataset.voiceEdited) && isSavedVoiceShown(metadata, config[name]);
                if (voiceUnedited) {
                    for (const key of getVoiceFormKeys(type)) {
                        delete config[name][key];
                        // A save replaces a whole state version, so that one carries its saved values.
                        if (card.dataset.version) { config[name][key] = metadata[key]; }
                    }
                } else {
                    card.dataset.voiceEdited = '1';
                }
                const detailsUnedited = (refused || !card.dataset.detailsEdited)
                    && isCardNonVoiceUnchanged(card, metadata, alias, presentation, readyBox);
                if (!detailsUnedited) { card.dataset.detailsEdited = '1'; }
                const cardUnedited = voiceUnedited && detailsUnedited;
                if (!cardUnedited) { editedCards.add(name); }
                if (cardUnedited) {
                    if (!Object.prototype.hasOwnProperty.call(metadata, 'voice_presentation')) {
                        delete config[name].voice_presentation;
                    }
                    if (!card.dataset.version
                            && !Object.prototype.hasOwnProperty.call(metadata, 'alias_of')
                            && !Object.prototype.hasOwnProperty.call(metadata, 'alias')) {
                        delete config[name].alias_of;
                    }
                    if (!Object.prototype.hasOwnProperty.call(metadata, 'ready')) {
                        delete config[name].ready;
                    }
                }
                // A state version is saved as a whole, whatever its saved voices look like.
                if (card.dataset.version) { return; }
                if (cardUnedited && !isCardMetadataSendable(metadata)) {
                    skippedDamaged.add(name);
                } else {
                    config[name] = getEntryWithSendableCandidates(config[name]);
                }
            });
            const merged = Object.create(null);
            cards.forEach(card => {
                const name = card.dataset.voice;
                if (!card.dataset.version) {
                    const key = getVoiceCardKey(card);
                    if (skippedDamaged.has(key)) { return; }
                    merged[name] = config[key];
                }
            });
            cards.forEach(card => {
                if (!card.dataset.version) { return; }
                const name = card.dataset.voice;
                const key = getVoiceCardKey(card);
                const fields = config[key];
                fields.description ??= getVoiceCardDescription(card);
                delete fields.alias_of;
                const metadata = getVoiceCardMetadata(card);
                // Pending cards must not become generated voices merely by rendering.
                const source = window._voicesByName?.[name]?.persona_states?.find(state => state.version_id === card.dataset.version);
                if (!metadata.persona_state || (source && source.current !== true)) { return; }
                if (!merged[name]) {
                    if (skippedDamaged.has(name) && !editedCards.has(key)) { return; }
                    merged[name] = getEntryWithSendableCandidates({...(window._voicesByName?.[name]?.config || {})});
                }
                merged[name].versions = {...(merged[name].versions || {}), [card.dataset.version]: fields};
            });
            return merged;
        }

        function isPlainVoiceObject(value) {
            return !!value && typeof value === 'object' && !Array.isArray(value);
        }

        function hasUnsendableVoiceCandidates(metadata) {
            if (!metadata || !Object.prototype.hasOwnProperty.call(metadata, 'candidates') || metadata.candidates === undefined) {
                return false;
            }
            if (!Array.isArray(metadata.candidates)) {
                return true;
            }
            return metadata.candidates.some(item => !isPlainVoiceObject(item));
        }

        // The rule of _has_damaged_candidates in routers/voices.py.
        function hasDamagedVoiceCandidates(entry) {
            const saved = entry?.candidates;
            return !!saved && !Array.isArray(saved) && (typeof saved !== 'object' || Object.keys(saved).length > 0);
        }

        // The save route takes a list of objects only. An empty list for damaged saved voices makes it
        // refuse the save and name the character (#3866). A list with a bad row is left out and stays as saved.
        function getEntryWithSendableCandidates(entry) {
            if (!hasUnsendableVoiceCandidates(entry)) { return entry; }
            const {candidates, ...rest} = entry;
            return hasDamagedVoiceCandidates(entry) ? {...rest, candidates: []} : rest;
        }

        // Damaged saved voices or another damaged field. A list of saved voices with a bad row can be saved.
        function isVoiceSaveRefused(entry) {
            const {candidates, ...rest} = entry || {};
            return hasDamagedVoiceCandidates(entry) || !isCardMetadataSendable(rest);
        }

        function isCardMetadataSendable(metadata) {
            if (hasUnsendableVoiceCandidates(metadata)) {
                return false;
            }
            if (Object.prototype.hasOwnProperty.call(metadata, 'versions') && metadata.versions !== undefined) {
                if (!isPlainVoiceObject(metadata.versions) || Object.values(metadata.versions).some(v => !isPlainVoiceObject(v))) {
                    return false;
                }
            }
            for (const key of ['style_timeline', 'version_timeline']) {
                if (Object.prototype.hasOwnProperty.call(metadata, key) && metadata[key] !== null && metadata[key] !== undefined) {
                    if (!Array.isArray(metadata[key]) || metadata[key].some(item => item !== null && !isPlainVoiceObject(item))) {
                        return false;
                    }
                }
            }
            if (Object.prototype.hasOwnProperty.call(metadata, 'adapter_generation_sha256')
                    && metadata.adapter_generation_sha256 !== null && metadata.adapter_generation_sha256 !== undefined) {
                if (typeof metadata.adapter_generation_sha256 !== 'string' || !/^[0-9a-f]{64}$/.test(metadata.adapter_generation_sha256)) {
                    return false;
                }
            }
            for (const key of ['persona_status', 'voice_status']) {
                if (Object.prototype.hasOwnProperty.call(metadata, key) && metadata[key] !== undefined && typeof metadata[key] !== 'string') {
                    return false;
                }
            }
            for (const key of ['active_version', 'active_candidate', 'age_group']) {
                if (Object.prototype.hasOwnProperty.call(metadata, key) && metadata[key] !== null && metadata[key] !== undefined && typeof metadata[key] !== 'string') {
                    return false;
                }
            }
            return true;
        }

        function isCardNonVoiceUnchanged(card, metadata, alias, presentation, readyBox) {
            if (presentation) {
                // As the one-line box shows it: no line breaks, and a number as text.
                const savedPresentation = String(metadata.voice_presentation || '').replace(/[\r\n]/g, '').trim();
                if (presentation.value.trim() !== savedPresentation) {
                    return false;
                }
            }
            if (!card.dataset.version && card.querySelector('.alias-select')) {
                const rawAlias = metadata.alias_of || metadata.alias || '';
                const savedAlias = (typeof rawAlias === 'string' && rawAlias.trim()) ? rawAlias : '';
                if ((alias || '') !== savedAlias) {
                    return false;
                }
            }
            if (readyBox && !!readyBox.checked !== !!metadata.ready) {
                return false;
            }
            const persona = card.querySelector('.voice-type:checked')?.value === 'clone' ? card.querySelector('.persona-description') : null;
            const getLines = value => String(value ?? '').replace(/\r\n?/g, '\n').replace(/^\n/, '');
            if (persona && getLines(persona.value) !== getLines(metadata.description)) {
                return false;
            }
            return true;
        }

        // The fields that make a card's voice. Only Voice Design speaks its description.
        function getVoiceFormKeys(type) {
            return ['type', 'voice', 'character_style', 'default_style', 'seed', 'ref_audio', 'ref_text',
                'adapter_id', 'adapter_path', 'members', ...(type === 'design' ? ['description'] : [])];
        }

        // Does the card show the voice that is saved? The page shows no value as '' (no seed as -1), a
        // number as text, two lines as one, a preset's old default_style as its style, and ensemble
        // members in script order. A saved value that cannot be rendered or shown (an empty seed or
        // adapter path, no preset name, a member who left the book) is not the one on the card.
        function isSavedVoiceShown(saved, shown) {
            const getText = value => String(value ?? '').replace(/[\r\n]/g, '');
            const getMembers = value => JSON.stringify([...new Set(value)].sort());
            const voice = {...saved, type: saved.type || 'custom'};
            if (voice.type === 'custom') { voice.character_style ||= voice.default_style; }
            return getVoiceFormKeys(shown.type).filter(key => key in shown).every(key => {
                if (key === 'seed') { return String(voice.seed === undefined ? -1 : voice.seed) === shown.seed; }
                if (key === 'members') { return Array.isArray(voice.members) && getMembers(voice.members) === getMembers(shown.members); }
                return getText(voice[key]) === getText(shown[key]);
            });
        }

        function onVoiceReadyChange(box) {
            const card = box.closest('.voice-card');
            if (card) {
                card.dataset.ready = box.checked ? '1' : '0';
                card.classList.toggle('border-success', box.checked);
                const summary = card.querySelector?.('.voice-next-step');
                if (summary) {
                    if (box.checked) { setUiMessage(summary, 'voices.essential.ready', 'Ready is explicitly selected. Review persona and voice approvals separately.'); }
                    else { setUiMessage(summary, 'voices.essential.next', 'Next: pick a voice, listen, then mark Ready.'); }
                }
            }
            renderReadyCount();
            onToggleHideReady();
        }

        function renderReadyCount() {
            const el = document.getElementById('voices-ready-count');
            if (!el) {
                return;
            }
            const cards = document.querySelectorAll('.voice-card');
            const ready = Array.from(cards).filter(c => c.dataset.ready === '1').length;
            el.textContent = cards.length ? t('voice.ready.count', '{ready} / {total} ready', {ready, total: cards.length}) : '';
        }

        function onToggleHideReady() {
            const hide = !!document.getElementById('voices-hide-ready')?.checked;
            const filter = document.getElementById('voices-state-filter')?.value || 'all';
            document.querySelectorAll('.voice-card').forEach(card => {
                const states = card.dataset.hasStates === '1';
                const filtered = (filter === 'states' && !states) || (filter === 'single' && states);
                card.style.display = filtered || (hide && card.dataset.ready === '1') ? 'none' : '';
            });
            const groups = new Set(Array.from(document.querySelectorAll('.voice-card'))
                .map(card => card.closest?.('.voice-character-group')).filter(Boolean));
            groups.forEach(group => {
                group.style.display = Array.from(group.querySelectorAll('.voice-card')).every(card => card.style.display === 'none') ? 'none' : '';
            });
        }

        let _voiceStatusClearTimer = null;
        let _voiceSaveSnapshot = null;
        const voiceDraftPrefix = 'alexandria.voice-draft.v1.';
        let _voiceDraftRecord = null;
        let _voiceDraftStorageError = null;
        let _voiceRecoveryDrafts = [];

        function saveVoiceDraftRecord(record) {
            try {
                const value = JSON.stringify(record);
                window.localStorage.setItem(record.key, value);
                if (window.localStorage.getItem(record.key) !== value) { throw new Error(t('safety.voice.draft_storage', 'Draft storage did not retain the edit.')); }
                _voiceDraftStorageError = null;
                return true;
            } catch (error) {
                _voiceDraftStorageError = error;
                return false;
            }
        }

        function removeVoiceDraftRecord(record) {
            try {
                // Another tab may have recovered this draft; only remove our exact version.
                if (window.localStorage.getItem(record.key) === JSON.stringify(record)) {
                    window.localStorage.removeItem(record.key);
                }
            } catch (error) {
                _voiceDraftStorageError = error;
            }
        }

        function enqueueVoiceDraft(voices, recovered = null) {
            const key = _voiceDraftRecord?.key || voiceDraftPrefix +
                (window.crypto?.randomUUID?.() || Date.now() + '-' + Math.random().toString(36).slice(2));
            const record = { version: 1, key, book_token: _voiceSaveSnapshot.book_token,
                revision: _voiceSaveSnapshot.revision, book_id: _voiceSaveSnapshot.book_id || '',
                generation: (_voiceDraftRecord?.generation || 0) + 1,
                voices: JSON.parse(JSON.stringify(voices)), updated: new Date().toISOString() };
            _voiceDraftRecord = record;
            // Synchronous storage precedes the debounce timer and any network request.
            saveVoiceDraftRecord(record);
            voiceSaveQueue.enqueue({ book_token: record.book_token, voices: record.voices,
                draft_generation: record.generation, recovered });
        }

        function renderVoiceDrafts() {
            const panel = document.getElementById('voice-save-drafts');
            if (!panel) { return; }
            _voiceRecoveryDrafts = [];
            let invalid = false;
            try {
                const storage = window.localStorage;
                for (let index = 0; index < storage.length; index++) {
                    const key = storage.key(index);
                    if (!key?.startsWith(voiceDraftPrefix) || key === _voiceDraftRecord?.key) { continue; }
                    try {
                        const record = JSON.parse(storage.getItem(key));
                        if (record.version !== 1 || record.key !== key || !/^[0-9a-f]{64}$/.test(record.book_token) ||
                            !/^[0-9a-f]{64}$/.test(record.revision) || !record.voices || Array.isArray(record.voices) ||
                            typeof record.voices !== 'object') { throw new Error(t('safety.voice.draft_invalid', 'Invalid saved voice draft')); }
                        _voiceRecoveryDrafts.push(record);
                    } catch (error) { invalid = true; }
                }
                panel.innerHTML = _voiceRecoveryDrafts.map((record, index) => {
                    const matches = record.book_token === _voiceSaveSnapshot?.book_token;
                    return `<div class="alert alert-warning"><strong>${escapeHtml(t('voice.draft.title', 'Unsaved voice draft'))}</strong> ${escapeHtml(record.book_id || t('voice.draft.unnamed-book', 'unnamed book'))} · ${escapeHtml(record.updated || '')}
                        <details><summary>${escapeHtml(t('voice.draft.view-edits', 'View saved edits'))}</summary><pre class="text-wrap">${escapeHtml(JSON.stringify(record.voices, null, 2))}</pre></details>
                        ${matches ? `<button type="button" class="btn btn-sm btn-warning" onclick="recoverVoiceDraft(${index})">${escapeHtml(t('voice.draft.recover', 'Recover edits'))}</button>` : escapeHtml(t('voice.draft.load-original', 'Load the original book version to recover this draft.'))}
                        <button type="button" class="btn btn-sm btn-link" onclick="discardStoredVoiceDraft(${index})">${escapeHtml(t('voice.draft.discard', 'Discard draft'))}</button></div>`;
                }).join('') + (invalid ? '<div class="alert alert-danger">' + escapeHtml(t('safety.voice.draft_unreadable', 'A saved voice draft could not be read. It has been retained in browser storage.')) + '</div>' : '');
            } catch (error) {
                _voiceDraftStorageError = error;
                panel.textContent = t('safety.voice.draft_storage_unavailable', 'Browser draft storage is unavailable. Keep this tab open until voice edits are saved.');
            }
        }

        async function recoverVoiceDraft(index) {
            const record = _voiceRecoveryDrafts[index];
            if (!record || voiceSaveQueue.isDirty()) { showToast(t('voice.draft.save-first', 'Save or discard current edits before recovering a draft.'), 'warning'); return; }
            const localRevision = voiceSaveQueue.getRevision();
            const snapshot = _voiceSaveSnapshot;
            if (!snapshot || record.book_token !== snapshot.book_token) { showToast(t('voice.draft.load-before', 'Load the original book version before recovering these edits.'), 'warning'); return; }
            if (record.revision !== snapshot.revision) {
                showToast(t('safety.voice.draft_changed', 'Saved voices have changed since this draft. View the saved edits and copy the changes you want into the current voices; the draft has been retained.'), 'warning');
                return;
            }
            if (!await showConfirm(t('safety.voice.draft_recover_title', 'Recover these voice edits?{content}', {content: '\n' + JSON.stringify(record.voices, null, 2)}), {title: t('voice.draft.recover.title', 'Recover saved voice draft?'), actionLabel: t('voice.draft.recover.action', 'Recover edits'), danger: false})) { return; }
            if (voiceSaveQueue.getRevision() !== localRevision || _voiceSaveSnapshot !== snapshot) {
                showToast(t('safety.voice.draft_voices_changed', 'Voices changed during recovery. The draft has been retained.'), 'warning'); return;
            }
            enqueueVoiceDraft(record.voices, record);
            try { await flushVoiceSaves(); await loadVoices(); }
            catch (error) { showActionError(t('safety.voice.draft_recovery_failed', 'Voice draft recovery failed'), error, t('safety.voice.draft_recovery_recovery', 'The draft is retained. Check the current book and saved voices before recovering the draft again.'), 'warning'); }
        }

        async function discardStoredVoiceDraft(index) {
            const record = _voiceRecoveryDrafts[index];
            if (!record || !await showConfirm(formatUiSafetyText('safety.voice.draft_discard_title', 'Discard this saved voice draft?{content}', {content: '\n' + JSON.stringify(record.voices, null, 2)}), {title: t('voice.draft.discard.title', 'Discard saved voice draft?'), actionLabel: t('voice.draft.discard.action', 'Discard draft'), danger: true})) { return; }
            removeVoiceDraftRecord(record);
            renderVoiceDrafts();
        }

        const voiceSaveQueue = createSerializedSaveQueue({
            delay: 800,
            guardAmbiguous: true,
            write: async draft => {
                // Owned pre-send binding guard: provably no request is
                // sent, so mark it definitely-not-sent (never a server
                // refusal or an unknown outcome). The generic queue
                // classification honors only this explicit marker.
                if (!_voiceSaveSnapshot || _voiceSaveSnapshot.book_token !== draft.book_token) {
                    const presend = new Error(t('safety.voice.presend_changed', 'The active book changed before this voice save was sent. Nothing was sent; your unsaved voice edits were retained.'));
                    presend.voiceSaveNotSent = true;
                    throw presend;
                }
                const result = await API.post('/api/voice_config/save', {
                    revision: _voiceSaveSnapshot.revision,
                    book_token: draft.book_token,
                    voices: draft.voices,
                }, {timeoutMs: 60000});
                if (result.book_token !== draft.book_token || !/^[0-9a-f]{64}$/.test(result.revision)) {
                    throw new Error(t('safety.voice.save_unconfirmed', 'The voice save could not be confirmed. Your edits were retained.'));
                }
                const prevRevision = _voiceSaveSnapshot.revision;
                syncVoiceSaveSeedRepair(prevRevision, draft.book_token, result);
                window.refreshEditorForVoiceChange?.();
                if (draft.recovered) { removeVoiceDraftRecord(draft.recovered); }
                if (_voiceDraftRecord?.generation === draft.draft_generation) {
                    removeVoiceDraftRecord(_voiceDraftRecord);
                    _voiceDraftRecord = null;
                } else if (_voiceDraftRecord) {
                    _voiceDraftRecord = { ..._voiceDraftRecord, revision: result.revision };
                    saveVoiceDraftRecord(_voiceDraftRecord);
                }
            },
            onDirty: () => {
                clearTimeout(_voiceStatusClearTimer);
                const statusEl = document.getElementById('voice-save-status');
                if (statusEl) { statusEl.textContent = _voiceDraftStorageError ? t('voice.save.unsaved_no_storage', 'unsaved — browser draft unavailable; keep this tab open') : t('voice.save.unsaved', 'unsaved — draft retained in this browser'); }
            },
            onSaved: () => {
                const statusEl = document.getElementById('voice-save-status');
                if (statusEl) {
                    statusEl.innerHTML = _voiceDraftStorageError ? escapeHtml(t('voice.save.draft_cleanup_failed', 'saved — browser draft cleanup failed')) : '<i class="fas fa-check text-success me-1"></i>' + escapeHtml(t('voice.save.saved', 'saved'));
                    if (!_voiceDraftStorageError) { _voiceStatusClearTimer = setTimeout(() => { statusEl.innerHTML = ''; }, 4000); }
                }
            },
            onError: error => {
                console.error('Failed to save voice config:', error);
                const statusEl = document.getElementById('voice-save-status');
                if (statusEl) {
                    // Surface the specific blocked-unknown / not-sent /
                    // retained-draft reason through the existing
                    // action/error formatter (original detail and cause
                    // preserved); unknown vs no-write distinctions stay
                    // in the underlying error itself. If the formatter
                    // is unavailable in this slice context, fall back to
                    // the raw detail rather than replacing the error.
                    let detail;
                    try {
                        detail = getActionErrorMessage(t('voice.save.failed', 'Voice save failed'), error,
                            t('safety.voice.save_recovery', 'Your edits are retained in this browser. Use Discard edits and reload in Voices to reconcile; do not retry blindly.'));
                    } catch (_formatterError) {
                        detail = t('safety.voice.save_failed_fallback', 'Voice save failed. Details: {detail} Your edits retained in this browser; use Discard edits and reload in Voices to reconcile.', {detail: (error && (error.message || error.detail)) || t('voice.save.failed', 'Voice save failed')});
                    }
                    let escaped;
                    try {
                        escaped = escapeHtml(detail);
                    } catch (_escapeError) {
                        escaped = String(detail).replaceAll('&', '&amp;').replaceAll('<', '&lt;');
                    }
                    statusEl.innerHTML = `<i class="fas fa-times text-danger me-1"></i>${escaped} <button type="button" class="btn btn-link btn-sm" onclick="discardVoiceEditsAndReload()">${escapeHtml(t('voice.discard.button', 'Discard edits and reload'))}</button>`;
                }
            },
        });

        function saveVoicesDebounced() {
            if (window._singleVoiceApplying) {
                showToast(t('safety.voice.single_applying', 'A book-wide voice change is being saved; card edits are paused until Voices refreshes.'), 'warning');
                return;
            }
            if (document.querySelectorAll('.voice-card').length === 0) { return; }
            if (!_voiceSaveSnapshot) {
                showToast(t('safety.voice.wait_load', 'Wait for voices to finish loading before editing them.'), 'warning');
                return;
            }
            enqueueVoiceDraft(collectVoiceConfig());
        }

        // Ordinary implicit flushes refuse an ambiguous outcome at the
        // queue seam (DS3014); only an explicit retry reconciles it,
        // alongside the existing Discard-edits-and-reload recovery.
        async function flushVoiceSaves(options = {}) {
            await voiceSaveQueue.flush(options);
        }

        async function discardVoiceEditsAndReload() {
            if (!await showConfirm(formatUiSafetyText('safety.voice.discard_all', 'Discard all unsaved voice edits and reload the saved voices?'), {title: t('voice.discard.title', 'Discard unsaved voice edits?'), actionLabel: t('voice.discard.action', 'Discard edits'), danger: true})) { return; }
            try {
                await voiceSaveQueue.discard();
                if (_voiceDraftRecord) { removeVoiceDraftRecord(_voiceDraftRecord); _voiceDraftRecord = null; }
                await loadVoices();
            } catch (error) {
                showActionError(t('voice.reload_failed', 'Voice reload failed'), error, t('safety.voice.reload_recovery', 'Check the current book and saved voices before retrying. Review any unsaved edits shown in Voices.'), 'warning');
            }
        }

        // pagehide is best-effort; the synchronous draft is the reload/closure safety net.
        window.addEventListener('pagehide', () => { flushVoiceSaves().catch(error => { reportBrowserFailure('save_pagehide', error); }); });
        window.addEventListener('beforeunload', event => {
            if (voiceSaveQueue.isDirty()) { event.preventDefault(); event.returnValue = ''; }
        });

        // Auto-save on any change inside the voices list
        document.getElementById('voices-list').addEventListener('change', () => {
            saveVoicesDebounced();
        });
        document.getElementById('voices-list').addEventListener('input', () => {
            saveVoicesDebounced();
        });

        restoreVoiceReviewVisibility();

        // Defer early navigation and model-picker listeners until classic
        // scripts finish loading so slow networks cannot trigger activateTab()
        // or refreshLlmModels() before later core or sibling bindings exist.
        function _runWhenScriptsReady(fn) {
            if (typeof document !== 'undefined' && document.readyState === 'loading'
                    && typeof document.addEventListener === 'function') {
                document.addEventListener('DOMContentLoaded', fn, { once: true });
                return;
            }
            fn();
        }
        _runWhenScriptsReady(bindTabNavigationListeners);
        _runWhenScriptsReady(bindLlmModelPickerListeners);

        // --- Editor Tab: text integrity (issue #522 s7.4/7.5) ---
        let editorIntegrityView = 0;
        let editorIntegrityPending = null;
        let textDiffRequest = 0;

        function invalidateEditorIntegrity(message = 'Source check pending') {
            editorIntegrityView++;
            const badge = document.getElementById('editor-integrity-badge');
            if (badge) {
                if (message === 'Save edits before checking source') {
                    setUiMessage(badge, 'editor.integrity.save-first', 'Save edits before checking source');
                } else if (message === 'Edits awaiting save') {
                    setUiMessage(badge, 'editor.integrity.unsaved', 'Edits awaiting save');
                } else {
                    setUiMessage(badge, 'editor.integrity.pending', 'Source check pending');
                }
                badge.className = 'badge bg-secondary';
            }
        }

        function showFailedEditorIntegrity(badge) {
            const failed = getFailedChunkEdits();
            const first = failed[0];
            editorIntegrityView++;
            if (failed.length === 1) {
                setUiMessage(badge, 'editor.integrity.save-failed-one', 'Line {line} failed to save — {reason}',
                    () => ({line: first.line, reason: first.reason}));
            } else {
                setUiMessage(badge, 'editor.integrity.save-failed', '{count} line edits failed to save — {reason}',
                    () => ({count: failed.length, reason: first.reason}));
            }
            badge.className = 'badge bg-danger';
        }

        async function refreshEditorIntegrity() {
            const badge = document.getElementById('editor-integrity-badge');
            if (!badge) { return; }
            if (typeof getEditorFailedEditsSummary === 'function' && getEditorFailedEditsSummary()) {
                showFailedEditorIntegrity(badge);
                return;
            }
            if (isEditorEditPending()) {
                invalidateEditorIntegrity('Save edits before checking source');
                return;
            }
            if (editorIntegrityPending === editorIntegrityView) { return; }
            const view = ++editorIntegrityView;
            editorIntegrityPending = view;
            const edits = chunkEditsRevision;
            try {
                const report = await API.get('/api/editor/integrity', {timeoutMs: 10000});
                if (view !== editorIntegrityView || edits !== chunkEditsRevision) { return; }
                if (report.status === 'verified') {
                    setUiMessage(badge, 'editor.integrity.verified', 'Saved text matches source');
                    badge.className = 'badge bg-success';
                } else if (report.status === 'differences' && Array.isArray(report.hunks)) {
                    if (pluralForm(report.hunks.length) === 'one') {
                        setUiMessage(badge, 'editor.integrity.differences-one', '{count} word difference', {count: report.hunks.length});
                    } else {
                        setUiMessage(badge, 'editor.integrity.differences', '{count} word differences', {count: report.hunks.length});
                    }
                    badge.className = 'badge bg-warning text-dark';
                } else {
                    setUiMessage(badge, 'editor.integrity.unavailable', 'Source comparison unavailable');
                    badge.className = 'badge bg-secondary';
                }
            } catch (e) {
                if (view === editorIntegrityView) {
                    setUiMessage(badge, 'editor.integrity.unavailable', 'Source comparison unavailable');
                    badge.className = 'badge bg-secondary';
                }
            } finally {
                if (editorIntegrityPending === view) { editorIntegrityPending = null; }
            }
        }

        async function refreshRuntimeEstimate() {
            const label = document.getElementById('editor-runtime-estimate');
            if (!label) { return; }
            try {
                const estimate = await API.get('/api/audio/estimate');
                renderRuntimeEstimate(label, estimate);
            } catch (e) {
                label.removeAttribute('data-i18n');
                label.textContent = '';
            }
        }

        function formatRuntimeEstimate(estimate) {
            const node = document.createElement('span');
            renderRuntimeEstimate(node, estimate);
            return node.textContent;
        }

        function renderRuntimeEstimate(node, estimate) {
            if (estimate.basis === 'fallback') {
                setUiMessage(node, 'editor.estimate.rough', '≈ {total} (rough: fewer than 3 chunks rendered)', () => ({total: formatRuntimeDuration(estimate.total_seconds)}));
                return;
            }
            const sizeMb = Math.round(estimate.mp3_bytes / (1024 * 1024));
            const values = () => ({total: formatRuntimeDuration(estimate.total_seconds), range: `${formatRuntimeDuration(estimate.low_seconds)} – ${formatRuntimeDuration(estimate.high_seconds)}`, size: sizeMb, count: estimate.samples});
            if (pluralForm(estimate.samples) === 'one') {
                setUiMessage(node, 'editor.estimate.sample-one', '≈ {total} ({range}) · ≈ {size} MB MP3 · from {count} rendered chunk', values);
            } else {
                setUiMessage(node, 'editor.estimate.samples', '≈ {total} ({range}) · ≈ {size} MB MP3 · from {count} rendered chunks', values);
            }
        }

        function formatRuntimeDuration(seconds) {
            const totalMinutes = Math.max(0, Math.round((Number(seconds) || 0) / 60));
            const hours = Math.floor(totalMinutes / 60);
            const minutes = totalMinutes % 60;
            return t('editor.estimate.duration', '{hours} h {minutes} m', {hours, minutes});
        }

        async function ensureMergeIntegrityApproval(actionLabel) {
            await ensureEditorRenderSnapshot();
            const report = await API.get('/api/editor/integrity');
            if (!report || !['verified', 'differences', 'unavailable'].includes(report.status)
                    || typeof report.snapshot !== 'string' || !/^[0-9a-f]{64}$/.test(report.snapshot)
                    || !Array.isArray(report.hunks)) {
                throw new Error('Source comparison is unavailable; refresh and try again.');
            }
            renderTextDiff(report);
            const message = report.status === 'verified'
                ? (actionLabel || 'Merge all valid audio chunks into final audiobook?')
                : report.status === 'differences'
                    ? `${report.hunks.length} word differences are shown in Text integrity. Continue with this exact text? Cancel to fix them first.`
                    : `Source comparison unavailable: ${report.reason || 'No original source is on record.'} Continue without a verified source match?`;
            if (!await showConfirm(message, {title: 'Continue with this source text?', actionLabel: actionLabel ? `Continue: ${actionLabel}` : 'Continue with text', danger: false})) { return null; }
            return report.snapshot;
        }

        // R2: the read-along Result tab reuses this exact integrity flow
        // (same snapshot semantics, appropriate action wording).
        window.ensureReadalongIntegrityApproval = (actionLabel) => ensureMergeIntegrityApproval(actionLabel);

        async function openTextDiff() {
            const panel = document.getElementById('text-diff-panel');
            const summary = document.getElementById('text-diff-summary');
            if (!panel) {
                return;
            }
            const request = ++textDiffRequest;
            const book = currentBookFilename;
            const edits = chunkEditsRevision;
            const isCurrent = () => request === textDiffRequest
                && book === currentBookFilename && edits === chunkEditsRevision;
            if (panel.style.display !== 'none') {
                panel.style.display = 'none';
                return;
            }
            summary.textContent = t('editor.integrity.comparing', 'Comparing…');
            try {
                const diff = await API.get('/api/editor/integrity');
                if (!isCurrent()) { return; }
                renderTextDiff(diff);
            } catch (e) {
                if (!isCurrent()) { return; }
                summary.textContent = '';
                showActionError(t('editor.integrity.failed', 'Text integrity unavailable'), e, t('editor.integrity.failed-recovery', 'Refresh the Editor and run Text integrity again. A failed check does not establish that the source matches.'), "error");
            }
        }

        function renderTextDiff(diff) {
            const panel = document.getElementById('text-diff-panel');
            const summary = document.getElementById('text-diff-summary');
            if (diff.status === 'unavailable') {
                summary.textContent = t('editor.integrity.unavailable', 'Source comparison unavailable');
                panel.style.display = '';
                panel.textContent = diff.reason || t('editor.integrity.no-source', 'No original source is on record.');
                textDiffRequest++;
                return;
            }
            const totals = diff.totals || {};
            const hunks = diff.hunks || [];
            const diffValues = {script: totals.script_words, source: totals.source_words, deleted: totals.deleted,
                inserted: totals.inserted, replaced: totals.replaced, count: hunks.length};
            summary.textContent = pluralForm(hunks.length) === 'one'
                ? t('editor.integrity.summary-one', '{script} script words vs {source} source · {deleted} dropped, {inserted} added, {replaced} changed · {count} place', diffValues)
                : t('editor.integrity.summary', '{script} script words vs {source} source · {deleted} dropped, {inserted} added, {replaced} changed · {count} places', diffValues);
            const kindClass = { delete: 'table-danger', insert: 'table-success', replace: 'table-warning' };
            const preparationNote = typeof diff.preparation_note === 'string' && diff.preparation_note
                ? `<div class="small text-muted mt-2" data-preparation-note>${escapeHtml(diff.preparation_note)}</div>`
                : '';
            const rows = hunks.map(h => `
                <tr class="${kindClass[h.kind] || ''}">
                    <td class="text-nowrap small">${escapeHtml(h.kind)}<br><span class="text-muted">${escapeHtml(t('editor.integrity.chunk', 'chunk {number}', {number: String(h.chunk)}))}</span></td>
                    <td class="small"><span class="text-muted">${escapeHtml(h.source_before)}</span> <strong>${escapeHtml(h.source_words) || '∅'}</strong> <span class="text-muted">${escapeHtml(h.source_after)}</span></td>
                    <td class="small"><strong>${escapeHtml(h.script_words) || '∅'}</strong></td>
                    <td class="text-nowrap">${h.entry_index != null ? `<button class="btn btn-sm btn-link p-0" onclick="scrollToChunkRow(${Number(h.entry_index)})">${escapeHtml(t('editor.integrity.entry', 'entry {number}', {number: Number(h.entry_index) + 1}))}</button>` : ''}</td>
                </tr>`).join('');
            panel.style.display = '';
            panel.innerHTML = `
                <div class="card-body p-2">
                    ${hunks.length ? `
                    <div class="table-responsive" style="max-height: 40vh; overflow-y: auto;">
                        <table class="table table-sm mb-0">
                            <thead><tr><th>${escapeHtml(t('editor.integrity.col-kind', 'Kind'))}</th><th>${escapeHtml(t('editor.integrity.col-source', 'Source'))}</th><th>${escapeHtml(t('editor.integrity.col-script', 'Script'))}</th><th></th></tr></thead>
                            <tbody>${rows}</tbody>
                        </table>
                    </div>` : `<div class="small text-success mb-0">${escapeHtml(t('editor.integrity.all-present', 'Every source word is in the script, in order.'))}</div>`}
                    ${preparationNote}
                </div>`;
            textDiffRequest++;
        }

        function scrollToChunkRow(id) {
            const tr = document.querySelector(`tr[data-id="${id}"]`);
            if (!tr) {
                showToast(t('editor.integrity.entry-missing', 'Entry {number} is not in the table yet.', {number: id + 1}), 'warning');
                return;
            }
            if (tr.style.display === 'none') {
                const filter = document.getElementById('chk-drift-only');
                if (filter?.checked) {
                    filter.checked = false;
                    applyDriftFilter();
                    showToast(t('editor.integrity.entry-showing-all', 'Showing all chunks to reveal entry {number}.', {number: id + 1}), 'info');
                }
                if (tr.style.display === 'none') {
                    showToast(t('editor.integrity.entry-hidden', 'Entry {number} is hidden. Show all chunks, then try its link again.', {number: id + 1}), 'warning');
                    return;
                }
            }
            scrollEditorChunkRowIntoView(tr);
            tr.classList.add('table-info');
            setTimeout(() => { tr.classList.remove('table-info'); }, 2000);
        }

        // --- Editor Tab ---
        function scrollEditorChunkRowIntoView(row) {
            // While a long smooth jump crosses unmeasured batches, their
            // heights can change enough to leave the target off screen.
            row.scrollIntoView({behavior: 'instant', block: 'center'});
        }

        let isPlayingSequence = false;
        let playbackSequenceEpoch = 0;
        let sequencePauseTimer = null;
        const SEQUENCE_READY_TIMEOUT_MS = 10000;
        // Keep one entry per recorded line in sequence order. Only nearby or
        // requested lines need the browser's native media controls.
        window._chunkPlayerObserver = typeof IntersectionObserver === 'undefined' ? null : createChunkPlayerObserver();

        function createChunkPlayerObserver() {
            // Replacing native controls during a fast scroll forces a style pass
            // on every frame. Keep only the last transition for each player.
            const pending = new Map();
            let timer;
            return new IntersectionObserver(entries => {
                for (const {target, isIntersecting} of entries) {
                    if ((isIntersecting && target.tagName === 'BUTTON')
                            || (!isIntersecting && target.tagName === 'AUDIO')) {
                        pending.set(target, isIntersecting);
                    } else {
                        pending.delete(target);
                    }
                }
                clearTimeout(timer);
                if (pending.size) { timer = setTimeout(updatePlayers, 120); }
            }, {rootMargin: '400px 0px'});

            function updatePlayers() {
                for (const [target, isIntersecting] of pending) {
                    if (!target.isConnected) { window._chunkPlayerObserver.unobserve(target); continue; }
                    if (document.activeElement === target) { continue; }
                    if (isIntersecting) {
                        ensureChunkAudio(target);
                    } else if (target.preload === 'none' && target.paused && !target.readyState) {
                        // Scrolling past a line must not accumulate unused players.
                        const button = target._chunkPlayButton;
                        button.dataset.src = target.getAttribute('src');
                        // The detached button missed any language changes.
                        applyUiCatalog(button);
                        window._chunkPlayerObserver.unobserve(target);
                        target.replaceWith(button);
                        window._chunkPlayerObserver.observe(button);
                    }
                }
                pending.clear();
            }
        }

        function getChunkPlayerMarkup(id, src) {
            return `<button type="button" class="chunk-audio btn btn-sm btn-outline-secondary" data-help-key="playEditorReviewLine" data-id="${id}" data-src="${escapeHtml(src)}" style="width: 200px; height: 30px;" onclick="if (selectEditorReviewLineById(${id}, false)) { playEditorReviewLine(); }">${uiMessageMarkup('editor.inspector.play-line', 'Play line')}</button>`;
        }

        function getChunkPlayerSource(player) {
            return player?.dataset?.src || player?.getAttribute?.('src');
        }

        function ensureChunkAudio(player) {
            if (!player?.dataset?.src) { return player; }
            const audio = document.createElement('audio');
            audio.className = 'chunk-audio';
            audio.dataset.id = player.dataset.id;
            audio.controls = true;
            audio.preload = 'none';
            audio.src = player.dataset.src;
            audio.style.cssText = player.style.cssText;
            audio.setAttribute('onplay', `stopOthers(${player.dataset.id})`);
            audio._chunkPlayButton = player;
            const focused = document.activeElement === player;
            window._chunkPlayerObserver?.unobserve(player);
            player.replaceWith(audio);
            window._chunkPlayerObserver?.observe(audio);
            if (focused) { audio.focus({preventScroll: true}); }
            return audio;
        }

        let isRenderingAll = false;
        let chunkSnapshotBookToken = null;
        let cachedChunks = []; // Cache to track changes
        let chunkSnapshotRevision = null;
        let chunkSnapshotBook = null;
        let loadChunksTimer = null; // Pending standalone editor poll
        let chunkRefreshPromise = null;
        let chunkRefreshAgain = false;
        let chunkRefreshForced = false;

        function buildSpeakerSelect(chunk) {
            const roster = ensureVoiceRosterCache();
            const current = (chunk.speaker || '').trim();
            const label = current && !roster.editorSet.has(current) ? t('core.editor.speaker-custom', '{name} (custom)', {name: current}) : current;
            const option = `<option value="${escapeHtml(current)}" selected>${escapeHtml(label || t('core.editor.no-speaker-selected', '-- No speaker selected --'))}</option>`;
            return `<label class="visually-hidden" for="chunk-speaker-${chunk.id}">${escapeHtml(t('core.editor.speaker-line', 'Speaker for line {line}', {line: chunk.id + 1}))}</label><select id="chunk-speaker-${chunk.id}" class="form-select form-select-sm" data-voice-roster="speaker" data-roster-book="${escapeHtml(roster.book)}" onchange="updateChunk(${chunk.id}, 'speaker', this.value)">${option}</select>${buildHtmlChoice(chunk)}`;
        }

        function buildHtmlChoice(chunk) {
            if (chunk.html_choices?.length) {
                return chunk.html_choices.map(choice => {
                    const source = t('core.editor.html-source', 'Source entry {entry}', {entry: choice.source_index + 1});
                    return `<div class="small chunk-html-choice"><strong>${escapeHtml(source)}</strong> ${escapeHtml(getHtmlReading(choice))}</div>`;
                }).join('');
            }
            const choice = chunk.html_choice;
            if (!choice) { return ''; }
            const pick = getHtmlReading(choice);
            const speaker = choice.role === 'system' ? 'SYSTEM' : choice.speaker || '';
            const story = choice.role === 'system'
                ? t('core.editor.html-system', 'Story text (System)')
                : t('core.editor.html-speech', 'Story text (choose speaker)');
            return `<div class="small chunk-html-choice">
                <strong>${escapeHtml(t('core.editor.html-question', 'HTML or story text?'))}</strong> ${escapeHtml(pick)}
                <button type="button" class="btn btn-sm btn-outline-secondary" data-speaker="NARRATOR" onclick="onHtmlChoice(this)">${escapeHtml(t('core.editor.html-narrate', 'HTML (Narrator)'))}</button>
                <button type="button" class="btn btn-sm btn-outline-secondary" data-speaker="${escapeHtml(speaker)}" onclick="onHtmlChoice(this)">${escapeHtml(story)}</button>
            </div>`;
        }

        function getHtmlReading(choice) {
            const isStory = choice.model === 'story';
            let pick;
            if (choice.origin === 'model') {
                pick = isStory ? t('core.editor.html-picked-story', 'Model chose story text.')
                    : t('core.editor.html-picked-markup', 'Model chose HTML.');
            } else if (choice.origin === 'paste') {
                pick = isStory ? t('core.editor.html-paste-story', 'Pasted reply chose story text.')
                    : t('core.editor.html-paste-markup', 'Pasted reply chose HTML.');
            } else if (choice.origin === 'marks') {
                pick = isStory ? t('core.editor.html-marks-story', 'Quote marks indicate story text.')
                    : t('core.editor.html-marks-markup', 'Quote marks indicate HTML.');
            } else {
                pick = isStory ? t('core.editor.html-saved-story', 'Saved as story text.')
                    : t('core.editor.html-saved-markup', 'Saved as HTML.');
            }
            return pick;
        }

        function onHtmlChoice(button) {
            const row = button.closest('.chunk-row');
            if (!row) { return; }
            const select = row.querySelector('select');
            if (!row.isConnected || !ensureVoiceRosterOptions(select)) { return; }
            const speaker = button.dataset.speaker;
            if (!speaker) {
                select.focus();
                select.showPicker?.();
                return;
            }
            if (!Array.from(select.options).some(option => option.value === speaker)) {
                select.add(new Option(speaker, speaker));
            }
            select.value = speaker;
            select.dispatchEvent(new Event('change', {bubbles: true}));
        }

        // Check if any audio is currently playing
        function isAudioPlaying() {
            const audios = document.querySelectorAll('audio');
            for (const audio of audios) {
                if (!audio.paused && !audio.ended) { return true; }
            }
            return false;
        }

        // Update only changed rows instead of full redraw
        // --- Voice drift: a rendered chunk that doesn't sound like its speaker's reference ---
        function _driftKey(drift) {
            return drift ? `${drift.score}|${drift.flagged}|${drift.error || ''}` : '';
        }

        function _driftBadge(chunk) {
            const d = chunk.drift;
            if (!d || !d.flagged || chunk.status !== 'done' || !chunk.audio_path) { return ''; }
            const title = `Voice drift: similarity ${d.score} to ${d.reference} (threshold ${d.threshold}). Regenerate with Gen.`;
            return ` <span class="badge bg-warning text-dark drift-badge" title="${escapeHtml(title)}"><i class="fas fa-fingerprint me-1"></i>drift ${d.score}</span>`;
        }

        function applyDriftFilter() {
            const only = document.getElementById('chk-drift-only');
            const flaggedOnly = !!(only && only.checked);
            // A filtered batch can be empty and must not reserve its old height.
            document.getElementById('chunks-table-body')?.classList.toggle('drift-only', flaggedOnly);
            document.querySelectorAll('#chunks-table-body tr[data-id]').forEach(tr => {
                applyRowDriftFilter(tr, flaggedOnly);
            });
        }

        function applyRowDriftFilter(tr, flaggedOnly = document.getElementById('chk-drift-only')?.checked) {
            tr.style.display = flaggedOnly && !tr.querySelector('.drift-badge') ? 'none' : '';
        }

        async function runDriftCheck(indices) {
            const btn = document.getElementById('btn-drift-check');
            if (btn && btn.disabled) { return; }
            if (btn) { btn.disabled = true; }
            try {
                const res = await API.post('/api/chunks/drift_check', indices ? { indices } : {});
                if (!res.measured) {
                    if (btn) { btn.disabled = false; }
                    showToast(t('editor.drift.not-measured', 'Voice check not measured: no speechbrain interpreter configured (Voice Lab → rocm_python).'), 'warning');
                    return;
                }
                _startPolling('logs:drift_check', () => API.get('/api/status/drift_check', {timeoutMs: 10000}), {
                    doneCheck: s => !s.running,
                    onTick: () => {},
                    onDone: async (s) => {
                        if (btn) { btn.disabled = false; }
                        await loadChunks(true);
                        const last = (s.logs || []).slice(-1)[0] || '';
                        showToast(last.startsWith('NOT MEASURED') ? last : t('editor.drift.result', 'Voice check: {result}', {result: last}), /\b0 flagged\b/.test(last) ? 'success' : 'warning');
                    },
                });
            } catch (e) {
                if (btn) { btn.disabled = false; }
                showActionError(t('editor.drift.failed', 'Voice check failed'), e, t('editor.drift.failed-recovery', 'Check the Voice Lab interpreter and speechbrain setup, then check the voice-check task status before starting again.'), "error");
            }
        }

        function updateChunkRow(chunk, row) {
            const tr = row || document.querySelector(`tr[data-id="${chunk.id}"]`);
            if (!tr) { return false; }
            renderChunkDeliveryNote(tr, chunk);

            const statusColor = chunk.status === 'done' ? 'success' :
                              chunk.status === 'generating' ? 'warning' :
                              chunk.status === 'error' ? 'danger' : 'secondary';
            if (typeof getChunkRowState === 'function') { tr.dataset.renderState = getChunkRowState(chunk); }

            // Update status badge. Keep the locale selector class and the
            // data-status it repaints from; otherwise a save freezes the badge
            // in the language that happened to be active at save time.
            const badge = tr.querySelector('.badge');
            if (badge) {
                const statusLabel = typeof chunkStatusLabel === 'function' ? chunkStatusLabel(chunk.status) : chunk.status;
                badge.className = `badge bg-${statusColor} chunk-status-label`;
                badge.setAttribute?.('data-status', chunk.status);
                badge.innerText = statusLabel;
                const oldDrift = tr.querySelector('.drift-badge');
                if (oldDrift) { oldDrift.remove(); }
                badge.insertAdjacentHTML('afterend', _driftBadge(chunk));
                tr.classList.toggle('drift-flagged', !!_driftBadge(chunk));
            }
            applyRowDriftFilter(tr);

            // Update action area (button/progress)
            const actionContainer = tr.querySelector('.chunk-actions');
            if (actionContainer) {
                const button = actionContainer.querySelector('button');
                const existingBtn = button?.dataset?.src ? null : button;
                const existingProgress = actionContainer.querySelector('.tp');

                if (chunk.status === 'generating') {
                    if (existingBtn && !existingProgress) {
                        // Per-line bars are indeterminate by design: one line has
                        // no fraction to report (dither, the audio texture).
                        const progressBar = document.createElement('div');
                        progressBar.className = 'tp tp-dither tp-sm tp-indeterminate';
                        progressBar.style.width = '100px';
                        progressBar.innerHTML = `<span class="tp-label" role="status" aria-label="${escapeHtml(t('core.editor.generating-aria', 'Generating audio'))}">${escapeHtml(t('core.editor.generating', 'Generating…'))}</span>`;
                        actionContainer.replaceChild(progressBar, existingBtn);
                    }
                } else {
                    if (existingProgress && !existingBtn) {
                        const btn = document.createElement('button');
                        btn.className = 'btn btn-sm btn-primary';
                        btn.onclick = () => generateChunk(chunk.id);
                        btn.innerHTML = `<i class="fas fa-play"></i> ${escapeHtml(t('core.editor.generate-short', 'Gen'))}`;
                        actionContainer.replaceChild(btn, existingProgress);
                    }
                    const action = actionContainer.querySelector('button');
                    if (action) {
                        action.innerHTML = `<i class="fas fa-play"></i> ${escapeHtml(chunk.status === 'error'
                            ? t('core.editor.retry-line', 'Retry') : t('core.editor.generate-short', 'Gen'))}`;
                        action.classList?.toggle('btn-outline-danger', chunk.status === 'error');
                        action.classList?.toggle('btn-primary', chunk.status !== 'error');
                    }
                }

                // The player is owned by the audio identity, not by the row
                // status. A pause-only save leaves that identity untouched and
                // must not interrupt playback; 'generating' with valid audio
                // keeps the old take listenable. Only a cleared path removes it.
                const existingAudio = actionContainer.querySelector('.chunk-audio');
                if (chunk.audio_path) {
                    const path = encodeURI(`/${chunk.audio_path}`);
                    const currentSrc = getChunkPlayerSource(existingAudio);
                    // Legacy rows have no revision. Keep their original cache
                    // buster while the audio path remains the same.
                    const newSrc = !chunk.audio_revision && currentSrc?.startsWith(`${path}?t=`)
                        ? currentSrc : `${path}?t=${encodeURIComponent(chunk.audio_revision || Date.now())}`;
                    if (existingAudio?.dataset?.src) {
                        existingAudio.dataset.src = newSrc;
                    } else if (existingAudio) {
                        if (currentSrc !== newSrc) {
                            existingAudio.src = newSrc;
                            existingAudio.load?.();
                        }
                    } else {
                        const existingNoAudio = actionContainer.querySelector('.text-muted');
                        const audioHtml = getChunkPlayerMarkup(chunk.id, newSrc);
                        if (existingNoAudio) { existingNoAudio.outerHTML = audioHtml; }
                        else if (typeof actionContainer.insertAdjacentHTML === 'function') { actionContainer.insertAdjacentHTML('beforeend', audioHtml); }
                        window._chunkPlayerObserver?.observe(actionContainer.querySelector('.chunk-audio'));
                    }
                } else {
                    // A semantic edit can downgrade a previously rendered row to
                    // pending with no audio. Stop and remove the stale player so
                    // neither the table nor the inspector can play the old take.
                    if (existingAudio) {
                        window._chunkPlayerObserver?.unobserve(existingAudio);
                        try { existingAudio.pause?.(); existingAudio.removeAttribute?.('src'); existingAudio.load?.(); } catch (error) {}
                        try { existingAudio.remove?.(); } catch (error) {}
                    }
                    if (!actionContainer.querySelector('.text-muted')) {
                        const noAudio = typeof document.createElement === 'function' ? document.createElement('span') : null;
                        if (noAudio) {
                            noAudio.className = 'text-muted small';
                            if (typeof setUiMessage === 'function' && typeof noAudio.setAttribute === 'function') {
                                setUiMessage(noAudio, 'core.editor.no-audio', 'No audio');
                            } else {
                                noAudio.textContent = t('core.editor.no-audio', 'No audio');
                            }
                            if (typeof actionContainer.appendChild === 'function') { actionContainer.appendChild(noAudio); }
                            else if (typeof actionContainer.insertAdjacentHTML === 'function') { actionContainer.insertAdjacentHTML('beforeend', `<span class="text-muted small">${uiMessageMarkup('core.editor.no-audio', 'No audio')}</span>`); }
                        } else if (typeof actionContainer.insertAdjacentHTML === 'function') {
                            actionContainer.insertAdjacentHTML('beforeend', `<span class="text-muted small">${uiMessageMarkup('core.editor.no-audio', 'No audio')}</span>`);
                        }
                    }
                }
            }
            return true;
        }

        function renderChunkDeliveryNote(row, chunk) {
            const note = row.querySelector('.chunk-delivery-note');
            if (!note) { return; }
            const cloneMode = typeof getTtsExternalCloneDeliveryMode === 'function' ? getTtsExternalCloneDeliveryMode() : 'local';
            const show = chunk?.clone_ignores_delivery === true && cloneMode !== 'supported' && row.dataset.uid === chunk.uid
                && row.dataset.bookToken === chunkSnapshotBookToken
                && row.querySelector('select').value === (chunk.speaker || '').trim();
            if (row.dataset) { row.dataset.cloneIgnoresDelivery = chunk?.clone_ignores_delivery === true ? 'true' : 'false'; }
            if (show !== note.hasChildNodes()) {
                const markup = typeof getCloneDeliveryNoteMarkup === 'function'
                    ? getCloneDeliveryNoteMarkup()
                    : uiMessageMarkup('voice.card.clone-delivery-note', 'Clone voices ignore per-line delivery instructions.');
                note.innerHTML = show ? markup : '';
                const field = row.querySelector('.chunk-instruct');
                const descriptions = new Set((field.getAttribute('aria-describedby') || '').split(/\s+/).filter(Boolean));
                if (show) { descriptions.add(note.id); }
                else { descriptions.delete(note.id); }
                if (descriptions.size) { field.setAttribute('aria-describedby', [...descriptions].join(' ')); }
                else { field.removeAttribute('aria-describedby'); }
                field.disabled = show && cloneMode === 'unsupported';
            }
        }

        function ensureChunkRefresh(forceFullRedraw = false, {timeoutMs = 10000} = {}) {
            chunkRefreshForced = chunkRefreshForced || forceFullRedraw;
            if (chunkRefreshPromise) {
                chunkRefreshAgain = true;
                return chunkRefreshPromise;
            }
            chunkRefreshPromise = (async () => {
                try {
                    let chunks;
                    do {
                        chunkRefreshAgain = false;
                        const forced = chunkRefreshForced;
                        chunkRefreshForced = false;
                        chunks = await refreshChunkSnapshot(forced, {timeoutMs});
                        if (chunks !== cachedChunks) {
                            // A confirmed write overtook this read. All waiting callers
                            // share the next request, even when the Editor is idle.
                            chunkRefreshAgain = true;
                            chunkRefreshForced = chunkRefreshForced || forced;
                        }
                    } while (chunkRefreshAgain);
                    // Batch rendering and speech rechecks also install snapshots
                    // directly, without going through loadChunks.
                    if (chunkSnapshotBook === currentBookFilename) { void window.refreshEditorIntegrity?.(); }
                    return chunks;
                } finally { chunkRefreshPromise = null; }
            })();
            return chunkRefreshPromise;
        }

        let deliveryReviewView = 0;
        let deliveryRetryClaim = null;
        let deliveryRetryPending = false;

        function renderDeliveryReview(info) {
            const panel = document.getElementById('delivery-review-panel');
            if (!panel) { return; }
            if (!info || !Number.isInteger(info.count) || !Array.isArray(info.rows)) {
                panel.style.display = '';
                panel.textContent = t('editor.delivery.unavailable', 'Delivery review is unavailable; refresh before relying on its warnings.');
                return;
            }
            panel.style.display = info.count || deliveryRetryClaim ? '' : 'none';
            const rows = info.rows.map(row => `<li><strong>${escapeHtml(t('editor.delivery.row', 'Entry {entry} · {speaker}', {entry: String(row.entry), speaker: row.speaker}))}</strong>: ${escapeHtml(row.text)}<br><small>${escapeHtml(row.instruct)}</small></li>`).join('');
            const heading = pluralForm(info.count) === 'one'
                ? t('editor.delivery.heading-one', 'Needs delivery review: {count} entry', {count: info.count})
                : t('editor.delivery.heading', 'Needs delivery review: {count} entries', {count: info.count});
            panel.innerHTML = `<strong>${escapeHtml(heading)}</strong>
                <p class="small mb-2">${escapeHtml(t('editor.delivery.explanation', 'Step 3 exhausted its retries for these entries and used generic delivery instructions. Text and speakers were retained.'))}</p>
                <div style="max-height:16rem;overflow:auto"><ol>${rows}</ol></div>
                ${info.retry_refusal ? `<p class="small">${escapeHtml(info.retry_refusal)}</p>` : ''}
                <button class="btn btn-sm btn-outline-warning" onclick="retryDeliveryInstructions()" ${!info.retry_available || deliveryRetryPending || deliveryRetryClaim ? 'disabled' : ''}>${escapeHtml(t('editor.delivery.retry-only', 'Retry delivery only'))}</button>
                ${deliveryRetryClaim ? `<button class="btn btn-sm btn-outline-danger ms-2" onclick="cancelDeliveryInstructions()">${escapeHtml(t('editor.delivery.cancel-retry', 'Cancel delivery retry'))}</button>` : ''}`;
        }

        async function refreshDeliveryReview() {
            const view = ++deliveryReviewView;
            try {
                const info = await API.get('/api/annotated_script/delivery_review');
                if (view !== deliveryReviewView) { return null; }
                renderDeliveryReview(info);
                return info;
            } catch (e) {
                if (view === deliveryReviewView) { renderDeliveryReview(null); }
                return null;
            }
        }

        window.retryDeliveryInstructions = async () => {
            if (deliveryRetryPending || deliveryRetryClaim) { return; }
            deliveryRetryPending = true;
            try {
                await ensureEditorRenderSnapshot();
                const info = await refreshDeliveryReview();
                if (!info || !info.count || !info.retry_available) { return; }
                if (!await confirmIfRemote(t('core.remote.task.delivery-retry', 'this delivery-only retry'), true)) { return; }
                const started = await API.post('/api/annotated_script/delivery_review/retry', {snapshot: info.snapshot});
                deliveryRetryClaim = started.claim_id;
                renderDeliveryReview(info);
                const claim = deliveryRetryClaim;
                _startPolling('delivery_retry', () => API.get('/api/annotated_script/delivery_review/status/' + encodeURIComponent(claim), {timeoutMs: 10000}), {
                    intervalMs: 1500,
                    doneCheck: status => !status.running,
                    onDone: async () => {
                        if (deliveryRetryClaim !== claim) { return; }
                        deliveryRetryClaim = null;
                        await loadChunks(true);
                        await refreshDeliveryReview();
                        showToast(t('editor.delivery.no-longer-running', 'Delivery retry is no longer running. Review the refreshed flagged entries before generating audio.'), 'info');
                    },
                });
            } catch (e) {
                showActionError(t('editor.delivery.retry-failed', 'Delivery retry failed'), e, t('editor.delivery.retry-failed-recovery', 'Check the delivery retry status and refreshed flagged entries before retrying. For an LLM refusal, use Setup → Test Connection.'), "warning");
            } finally {
                deliveryRetryPending = false;
                await refreshDeliveryReview();
            }
        };

        window.cancelDeliveryInstructions = async () => {
            if (!deliveryRetryClaim) { return; }
            const claim = deliveryRetryClaim;
            try {
                await API.post('/api/annotated_script/delivery_review/cancel', {claim_id: claim});
                showToast(t('editor.delivery.cancel-queued', 'Cancellation queued; the provider call must return before ownership is released.'), 'info');
            } catch (e) {
                showActionError(t('editor.delivery.cancel-failed', 'Delivery cancellation failed'), e, t('editor.delivery.cancel-failed-recovery', 'Check delivery retry status before cancelling again; the provider call may still be running.'), "warning");
            }
        };

        function chunkStatusLabel(status) {
            return {
                done: t('core.editor.status.done', 'done'), generating: t('core.editor.status.generating', 'generating'),
                error: t('core.editor.status.error', 'error'), pending: t('core.editor.status.pending', 'pending'),
                skipped: t('core.editor.status.skipped', 'skipped'),
            }[status] || status;
        }

        // The Script tab's ingest controls sit in three different blocks; these
        // buttons only move focus to each one, in the order the work happens.
        function focusScriptIngestStep(step) {
            const targets = { upload: '#file-upload', existing: '#existing-upload-select', generate: '#btn-gen-script', analyze: '#btn-build-cast-list' };
            const selector = targets[step];
            const node = selector ? document.querySelector(selector) : null;
            if (!node) { return; }
            if (typeof revealWorkflowTarget === 'function') { revealWorkflowTarget(node); return; }
            node.scrollIntoView({ block: 'center', behavior: 'smooth' });
            node.focus({ preventScroll: true });
        }

        function scheduleGenerationChunkPoll(book, selectionEpoch, delay = 2000) {
            const isCurrent = () => !isRenderingAll && book === currentBookFilename
                && selectionEpoch === window._bookSelectionEpoch;
            if (!isCurrent()) { return; }
            clearTimeout(loadChunksTimer?.id);
            const id = setTimeout(() => {
                loadChunksTimer = null;
                if (isCurrent()) { return loadChunks(false, {generationPoll: true}); }
            }, delay);
            loadChunksTimer = {id, isCurrent};
        }

        async function loadChunks(forceFullRedraw = false, {generationPoll = false} = {}) {
            const book = currentBookFilename;
            const selectionEpoch = window._bookSelectionEpoch;
            let retryGenerationPoll = generationPoll;
            if (!generationPoll) {
                invalidateEditorIntegrity();
                window.markEditorReviewStale?.();
            }
            ++deliveryReviewView;
            try {
                const status = document.getElementById('chunk-load-status');
                if (status && (forceFullRedraw || !cachedChunks.length || chunkSnapshotBook !== currentBookFilename)) {
                    status.innerHTML = uiMessageMarkup('core.editor.loading', 'Loading chunks...');
                }
                if (window._voiceRosterStartupPending) { await window._voiceRosterStartupPending; }
                // This refresh clears the timer. Carry its retry through a failed read.
                retryGenerationPoll ||= loadChunksTimer?.isCurrent();
                const chunks = await ensureChunkRefresh(forceFullRedraw);
                if (status) { status.innerHTML = ''; }
                void refreshRuntimeEstimate();
                if (generationPoll) { window.refreshEditorReview?.({background: true}); }
                else { window.refreshEditorReview?.(); }
                await refreshDeliveryReview();
                return chunks;
            } catch (e) {
                console.error("Error loading chunks:", e);
                invalidateEditorIntegrity();
                window.markEditorReviewStale?.();
                // A first load that fails would otherwise leave the loading row
                // in place, so the table reads "Loading chunks..." forever while
                // the only explanation sits in the status line above it.
                const table = document.getElementById('chunks-table-body');
                const placeholder = table?.rows?.[1];
                const refused = e.status === 409 || e.status === 400 || e.status === 422;
                if (retryGenerationPoll && !refused && !loadChunksTimer) {
                    scheduleGenerationChunkPoll(book, selectionEpoch);
                }
                const message = refused
                    ? t('core.editor.prerequisite-refused', 'Editor is unavailable for the selected source. {reason} Open Script to review the source and publish its script before editing.', {reason: describeApiError(e)})
                    : t('core.editor.load-failed', 'Could not load editor chunks. Displayed rows may be out of date. Check that Alexandria is running, then retry.');
                if (placeholder && placeholder.children.length === 1) {
                    placeholder.children[0].textContent = message;
                }
                const status = document.getElementById('chunk-load-status');
                if (status) {
                    status.innerHTML = `<div class="alert alert-warning mb-2">${escapeHtml(message)}</div> `
                        + (refused
                            ? `<button type="button" class="btn btn-sm btn-outline-secondary" data-help-key="openScriptWorkspace" onclick="activateTab('script')">${escapeHtml(t('home.workspace.open-script', 'Open Script'))}</button>`
                            : `<button type="button" class="btn btn-sm btn-outline-secondary" onclick="loadChunks(true)">${escapeHtml(t('core.editor.retry', 'Retry chunks'))}</button>`)
                        + ` <a href="/api/logs/diagnostics?download=true" class="btn btn-sm btn-outline-secondary" download>${escapeHtml(t('setup.tts.failure-log-download', 'Download failure log'))}</a>`
                        + `<p class="small text-muted mt-2">${escapeHtml(t('diagnostics.failure-log.privacy', 'The failure log is separate from the support report and may contain private paths and error details. Review and redact before sharing.'))}</p>`;
                }
            }
        }

        function isOnlyDeliveryNoteChange(previous, chunk) {
            const fields = new Set([...Object.keys(previous), ...Object.keys(chunk)]);
            fields.delete('clone_ignores_delivery');
            for (const field of fields) {
                if (previous[field] !== chunk[field]
                        && JSON.stringify(previous[field]) !== JSON.stringify(chunk[field])) {
                    return false;
                }
            }
            return true;
        }

        function getChunkAudioIdentity(chunk) {
            const revision = chunk.audio_revision || null;
            return JSON.stringify([chunk.audio_path, revision,
                ...(revision ? [] : [chunk.text, chunk.instruct, chunk.speaker])]);
        }

        // --- Textured progress bars (#2042) ---
        // The ONE renderer for every progress bar in the app (Rule 15). `el` is
        // the `.tp` track; its `.tp-fill` child carries the fraction and the
        // `.tp-lead`/`.tp-lead2` siblings are the texture's fill-edge
        // transition. Every colour lives in index.html's component CSS, so a
        // theme switch recolours a bar with no re-render.
        //
        // `fraction` is 0-1 (values outside that range are clamped) and `null`
        // means the task has not reported one yet: indeterminate, so no fill,
        // no aria-valuenow, and a slowly sliding track texture.
        //
        // Texture per bar, one texture for one meaning:
        //   ticks    - Script Review, script generation, casting review
        //   dither   - rendering audio (whole book and the per-line bars)
        //   halftone - LoRA training and the Voice Lab pipeline
        //   hatch    - dataset builder and dataset preparer
        //
        // `task` is the translated task name; passing it builds the spoken
        // value here so no caller re-derives it.
        function renderTexturedProgress(el, { fraction = null, label = '', valueText = null, task = '', state = null } = {}) {
            if (!el) { return; }
            const indeterminate = fraction === null || fraction === undefined
                || !Number.isFinite(Number(fraction));
            const percentage = indeterminate
                ? 0 : Math.round(Math.min(1, Math.max(0, Number(fraction))) * 100);
            // Slice harnesses hand this function a bare element stub, so every
            // child is optional: without them the element itself is painted.
            const fill = el.querySelector?.('.tp-fill') || el;
            const wrap = el.closest?.('.tp-wrap') || null;
            const labelEl = wrap ? wrap.querySelector('.tp-label') : null;
            const valueEl = wrap ? wrap.querySelector('.tp-value') : null;
            // The bar's accessible NAME belongs to the markup: an aria-label, or
            // an aria-labelledby pointing at the head-row label's id. This
            // renderer never touches either attribute and never rewrites that
            // id, so the name survives every render -- but for a labelledby bar
            // the label's TEXT is the name, so an empty `label` must not blank
            // it, or the bar would end up nameless.
            const namedByLabel = !!labelEl && !!labelEl.id
                && (el.getAttribute?.('aria-labelledby') || '')
                    .split(/\s+/).includes(labelEl.id);
            if (el.classList) {
                if (indeterminate) { el.classList.add?.('tp-indeterminate'); }
                else { el.classList.remove?.('tp-indeterminate'); }
            }
            const resolvedState = state || (indeterminate ? 'indeterminate' : percentage >= 100 ? 'done' : 'running');
            const quartile = indeterminate ? '0' : percentage >= 75 ? '3' : percentage >= 50 ? '2' : percentage >= 25 ? '1' : '0';
            if (el.dataset) {
                el.dataset.tpState = resolvedState;
                el.dataset.tpQ = quartile;
            }
            fill.style.width = indeterminate ? '' : `${percentage}%`;
            if (labelEl) {
                if (label || !namedByLabel) { labelEl.textContent = label; }
            } else if (fill === el || !fill.querySelector?.('.tp-layer')) {
                fill.innerText = label;
            }
            if (valueEl) { valueEl.textContent = indeterminate ? '' : `${percentage}%`; }
            el.ariaValueMin = '0';
            el.ariaValueMax = '100';
            // Both forms: the IDL property reflects to the attribute in a
            // browser, and slice harnesses read one or the other off a stub.
            if (indeterminate) {
                el.removeAttribute?.('aria-valuenow');
                el.ariaValueNow = null;
            } else {
                el.setAttribute?.('aria-valuenow', String(percentage));
                el.ariaValueNow = String(percentage);
            }
            if (valueText === null) {
                valueText = !task ? label
                    : indeterminate
                        ? t('core.progress.indeterminate', '{task}: progress is not reported yet', {task})
                        : t('core.progress.value', '{task}: {percentage}%', {task, percentage});
            }
            el.ariaValueText = valueText;
            el.ariaBusy = indeterminate ? 'true' : 'false';
        }
        window.renderTexturedProgress = renderTexturedProgress;
        // --- End textured progress bars ---

        async function refreshChunkSnapshot(forceFullRedraw = false, {timeoutMs = null} = {}) {
            const refreshBook = currentBookFilename;
            const selectionEpoch = window._bookSelectionEpoch;
            const tokenAtRead = chunkSnapshotBookToken;
            const isCurrentBook = token => token === chunkSnapshotBookToken
                && refreshBook === currentBookFilename && selectionEpoch === window._bookSelectionEpoch;
            // Reads are serialized. An accepted row edit replaces this array even
            // when the opaque server revision stays unchanged after normalization.
            const rowsAtRead = cachedChunks;
            const castAtRead = window._editorVoiceChangeEpoch;
            const isCurrentRead = () => rowsAtRead === cachedChunks && castAtRead === window._editorVoiceChangeEpoch;
            // Cancel any pending poll so re-entrant calls don't stack up
            if (loadChunksTimer) {
                clearTimeout(loadChunksTimer.id);
                loadChunksTimer = null;
            }

            const table = document.getElementById('chunks-table-body');

            // Show loading only if empty
            if (!table.rows[1]?.dataset.uid) {
                table.replaceChildren(table.tHead);
                table.insertAdjacentHTML('beforeend', `<tbody><tr><td colspan="6" class="text-center">${escapeHtml(t('core.editor.loading', 'Loading chunks...'))}</td></tr></tbody>`);
                forceFullRedraw = true;
            }

            const query = !forceFullRedraw && chunkSnapshotRevision
                ? `?revision=${encodeURIComponent(chunkSnapshotRevision)}` : '';
            let snapshot;
            try { snapshot = await API.get('/api/chunks/status' + query, timeoutMs !== null ? {timeoutMs} : undefined); }
            catch (error) {
                if (!isCurrentBook(tokenAtRead)) { return cachedChunks; }
                if (!isCurrentRead()) { return null; }
                throw error;
            }
            if (!isCurrentBook(tokenAtRead)) { return cachedChunks; }
            if (!isCurrentRead()) { return null; }
            if (!snapshot || typeof snapshot.revision !== 'string' || typeof snapshot.full !== 'boolean'
                    || !Array.isArray(snapshot.chunks) || !Array.isArray(snapshot.changed_ids)
                    || !Number.isInteger(snapshot.total) || snapshot.total < 0) {
                chunkSnapshotRevision = null;
                throw new Error(t('core.editor.snapshot-unavailable', 'Editor snapshot is unavailable.'));
            }
            if (chunkSnapshotBookToken !== snapshot.book_token) { window.resetExportQualityView?.(); window.resetAbsPreview?.(); }
            chunkSnapshotBookToken = snapshot.book_token;
            let chunks;
            if (snapshot.full) {
                chunks = snapshot.chunks;
            } else {
                const changed = new Map(snapshot.chunks.map(chunk => [chunk.id, chunk]));
                const previous = new Map(cachedChunks.map(chunk => [chunk.id, chunk]));
                if (snapshot.total !== cachedChunks.length || changed.size !== snapshot.chunks.length
                        || snapshot.chunks.some(chunk => !previous.has(chunk.id) || previous.get(chunk.id).uid !== chunk.uid)) {
                    chunkSnapshotRevision = null;
                    throw new Error(t('core.editor.snapshot-changed', 'Editor snapshot changed; refresh required.'));
                }
                chunks = cachedChunks.map(chunk => changed.get(chunk.id) || chunk);
            }
            if (chunks.length !== snapshot.total) {
                chunkSnapshotRevision = null;
                throw new Error(t('core.editor.snapshot-incomplete', 'Editor snapshot is incomplete.'));
            }
            const sameBook = chunkSnapshotBook === refreshBook && tokenAtRead === snapshot.book_token;
            // The source badge compares text. Render and speech status change
            // the row revision used by the audio review.
            if (tokenAtRead && (!sameBook || snapshot.revision !== chunkSnapshotRevision)) {
                if (!sameBook || chunks.length !== cachedChunks.length
                        || chunks.some((chunk, index) => chunk.text !== cachedChunks[index].text)) {
                    invalidateEditorIntegrity();
                }
                window.markEditorReviewStale?.();
            }
            const hadGeneratingChunk = sameBook && cachedChunks.some(c => c.status === 'generating');
            const completed = chunks.filter(c => c.status === 'done').length;
            window.renderPendingCount?.(chunks);
            const total = chunks.length;
            const percentage = total > 0 ? Math.round((completed / total) * 100) : 0;
            renderTexturedProgress(document.getElementById('full-progress-bar'), {
                fraction: total > 0 ? completed / total : 0,
                label: t('core.editor.render-progress-label', 'Rendered {completed} of {total} lines', {completed, total}),
                valueText: t('core.editor.render-progress-value', 'Rendered {completed} of {total} lines ({percentage}%)', {completed, total, percentage}),
                state: total > 0 && completed === total ? 'done' : 'running',
            });
            if (chunks.length === 0) {
                window._chunkPlayerObserver?.disconnect();
                table.replaceChildren(table.tHead);
                table.insertAdjacentHTML('beforeend', `<tbody><tr><td colspan="6" class="text-center">${escapeHtml(t('core.editor.no-chunks', 'No chunks found. Please generate script first.'))}</td></tr></tbody>`);
                cacheChunkSnapshot(chunks, refreshBook, snapshot);
                window.renderEditorQualityInbox?.();
                return chunks;
            }

            const playing = sameBook && !forceFullRedraw && (isPlayingSequence || isAudioPlaying());
            // The native rows collection spans all batches, after the header.
            const mounted = Array.from(table.rows).slice(1);
            const sameRows = !forceFullRedraw &&
                                cachedChunks.length === chunks.length &&
                                mounted.length === chunks.length &&
                                chunks.every((chunk, i) => cachedChunks[i].id === chunk.id
                                    && cachedChunks[i].uid === chunk.uid
                                    && mounted[i].dataset.id === String(chunk.id)
                                    && mounted[i].dataset.uid === chunk.uid
                                    && mounted[i].dataset.bookToken === snapshot.book_token);
            // An ACK clears the delta revision. A full reply containing only new
            // delivery notes can still patch the mounted rows and retain focus.
            const notesOnlyFull = sameRows && snapshot.full && !playing
                && chunks.some((chunk, i) => cachedChunks[i].clone_ignores_delivery !== chunk.clone_ignores_delivery)
                && chunks.every((chunk, i) => isOnlyDeliveryNoteChange(cachedChunks[i], chunk));

            if (playing || notesOnlyFull || (sameRows && !snapshot.full)) {
                const changed = new Set(snapshot.changed_ids);
                const byId = sameRows ? null : new Map(mounted.map(row => [row.dataset.id, row]));
                chunks.forEach((chunk, i) => {
                    if (!snapshot.full && !changed.has(chunk.id)) { return; }
                    const row = byId ? byId.get(String(chunk.id)) : mounted[i];
                    if (!row || row.dataset.uid !== chunk.uid || row.dataset.bookToken !== snapshot.book_token) { return; }
                    const cached = cachedChunks[i];
                    const markerChanged = cached?.clone_ignores_delivery !== chunk.clone_ignores_delivery;
                    if (sameRows && markerChanged && (notesOnlyFull || isOnlyDeliveryNoteChange(cached, chunk))) {
                        renderChunkDeliveryNote(row, chunk);
                    } else if (playing || markerChanged || cached.status !== chunk.status
                            || getChunkAudioIdentity(cached) !== getChunkAudioIdentity(chunk)
                            || _driftKey(cached.drift) !== _driftKey(chunk.drift)) {
                        updateChunkRow(chunk, row);
                    }
                });
                cacheChunkSnapshot(chunks, refreshBook, snapshot);
            } else {
                const renderBatchSize = 20;
                const yieldRender = async () => {
                    if (globalThis.scheduler?.yield) { await globalThis.scheduler.yield(); }
                    else { await new Promise(resolve => setTimeout(resolve, 0)); }
                };
                const activeField = document.activeElement;
                table.setAttribute('aria-busy', 'true');
                table.inert = true;
                try {
                    const editorFields = [
                        ['.chunk-text', 'text'], ['.chunk-instruct', 'instruct'],
                        ['.chunk-pause-after', 'pause_after'], ['select', 'speaker']
                    ];
                    const drafts = new Map();
                    if (sameBook) {
                        const previous = new Map(cachedChunks.map(chunk => [String(chunk.id), chunk]));
                        const previousRows = Array.from(table.querySelectorAll?.('.chunk-row') || []);
                        for (const [rowIndex, row] of previousRows.entries()) {
                            if (rowIndex && rowIndex % renderBatchSize === 0) {
                                await yieldRender();
                                if (!isCurrentBook(snapshot.book_token)) { return cachedChunks; }
                                if (!isCurrentRead()) { return null; }
                            }
                            const chunk = previous.get(row.dataset.id);
                            if (!chunk?.uid || row.dataset.bookToken !== snapshot.book_token) { continue; }
                            const controls = editorFields.map(([selector, key]) => {
                                const field = row.querySelector(selector);
                                if (!field) { return null; }
                                return {selector, value: field.value,
                                    dirty: getEditorFieldValue(key, field.value, String(chunk[key] ?? '')) !== String(chunk[key] ?? ''),
                                    focused: field === activeField,
                                    selectionStart: field.selectionStart, selectionEnd: field.selectionEnd,
                                    selectionDirection: field.selectionDirection};
                            }).filter(control => control && (control.dirty || control.focused));
                            const expanded = row.classList.contains('expanded');
                            if (expanded || controls.length) { drafts.set(chunk.uid, {expanded, controls}); }
                        }
                    }
                    // Keep an unchanged audition when rebuilding the surrounding rows.
                    const playingAudio = Array.from(document.querySelectorAll('#chunks-table-body audio.chunk-audio'))
                        .find(audio => !audio.paused && !audio.ended);
                    const playingChunk = playingAudio
                        ? cachedChunks.find(chunk => String(chunk.id) === playingAudio.dataset.id) : null;
                    const retainedChunk = sameBook && playingChunk?.uid && chunks.find(chunk => chunk.uid === playingChunk.uid
                        && chunk.audio_path && getChunkAudioIdentity(chunk) === getChunkAudioIdentity(playingChunk));
                    const playbackTime = playingAudio?.currentTime;
                    // Full redraw needed
                    const renderChunk = chunk => {
                        const statusColor = chunk.status === 'done' ? 'success' :
                                          chunk.status === 'generating' ? 'warning' :
                                          chunk.status === 'error' ? 'danger' : 'secondary';
                        const cloneDeliveryMode = typeof getTtsExternalCloneDeliveryMode === 'function' ? getTtsExternalCloneDeliveryMode() : 'local';
                        const cloneDeliveryInert = chunk.clone_ignores_delivery === true && cloneDeliveryMode !== 'supported';
                        const cloneDeliveryExternalOff = cloneDeliveryInert && cloneDeliveryMode === 'unsupported';
                        const cloneDeliveryNoteHtml = cloneDeliveryInert
                            ? (typeof getCloneDeliveryNoteMarkup === 'function' ? getCloneDeliveryNoteMarkup() : uiMessageMarkup('voice.card.clone-delivery-note', 'Clone voices ignore per-line delivery instructions.'))
                            : '';
                        const cloneDeliveryAttrs = (cloneDeliveryInert ? ` aria-describedby="chunk-delivery-note-${chunk.id}"` : '')
                            + (cloneDeliveryExternalOff ? ' disabled' : '');

                        const audioPlayer = chunk.audio_path ?
                            getChunkPlayerMarkup(chunk.id, `${encodeURI(`/${chunk.audio_path}`)}?t=${encodeURIComponent(chunk.audio_revision || Date.now())}`) :
                            `<span class="text-muted small">${uiMessageMarkup('core.editor.no-audio', 'No audio')}</span>`;

                        const actionArea = chunk.status === 'generating' ?
                            `<div class="tp tp-dither tp-sm tp-indeterminate" style="width: 100px;"><span class="tp-label" role="status" aria-label="${escapeHtml(t('core.editor.generating-aria', 'Generating audio'))}">${escapeHtml(t('core.editor.generating', 'Generating…'))}</span></div>` :
                            `<button class="btn btn-sm ${chunk.status === 'error' ? 'btn-outline-danger' : 'btn-primary'}" onclick="generateChunk(${chunk.id})"><i class="fas fa-play"></i> ${chunk.status === 'error' ? uiMessageMarkup('core.editor.retry-line', 'Retry') : uiMessageMarkup('core.editor.generate-short', 'Gen')}</button>`;

                        return `
                            <tr data-id="${chunk.id}" data-uid="${escapeHtml(chunk.uid)}" data-book-token="${escapeHtml(snapshot.book_token)}" data-render-state="${window.getChunkRowState?.(chunk) || 'pending'}" data-clone-ignores-delivery="${chunk.clone_ignores_delivery === true ? 'true' : 'false'}" class="chunk-row">
                                <td class="text-center align-middle" style="white-space:nowrap;">
                                    <button type="button" class="chunk-action-btn" onclick="selectEditorReviewLineById(${chunk.id})" aria-label="${escapeHtml(t('core.editor.inspect-line', 'Inspect line {line}', {line: chunk.id + 1}))}"><i class="fas fa-magnifying-glass"></i></button><button class="chunk-action-btn chunk-toggle-btn" onclick="toggleChunkExpand(this)" aria-label="${escapeHtml(t('core.editor.expand', 'Expand/collapse'))}"><i class="fas fa-chevron-down"></i></button><button class="chunk-action-btn" onclick="insertChunkAfter(${chunk.id})" aria-label="${escapeHtml(t('core.editor.insert-line', 'Insert line below'))}"><i class="fas fa-plus"></i></button><button class="chunk-action-btn" onclick="deleteChunk(${chunk.id})" aria-label="${escapeHtml(t('core.editor.delete-line', 'Delete line'))}"><i class="fas fa-trash" style="color:#dc3545;"></i></button><button class="chunk-action-btn" onclick="voiceChangesHere(${chunk.id})" aria-label="${escapeHtml(t('core.editor.voice-change', 'Voice changes here: from this line on, this character sounds different (time skip, older)'))}"><i class="fas fa-user-clock"></i></button>${document.getElementById('reproducible-takes')?.checked === true ? `<button class="chunk-action-btn" onclick="differentTake(${chunk.id})" aria-label="${escapeHtml(t('core.editor.different-take', 'Different take: render this line again with a new seed'))}"><i class="fas fa-dice"></i></button>` : ''}
                                </td>
                                <td>${buildSpeakerSelect(chunk)}</td>
                                <td><label class="visually-hidden" for="chunk-text-${chunk.id}">${escapeHtml(t('core.editor.text-line', 'Text for line {line}', {line: chunk.id + 1}))}</label><textarea id="chunk-text-${chunk.id}" class="form-control form-control-sm chunk-text" rows="2" onchange="updateChunk(${chunk.id}, 'text', this.value)">${escapeHtml(chunk.text)}</textarea></td>
                                <td>
                                    <label class="visually-hidden" for="chunk-instruct-${chunk.id}">${escapeHtml(t('core.editor.delivery-line', 'Delivery instruction for line {line}', {line: chunk.id + 1}))}</label><textarea id="chunk-instruct-${chunk.id}" class="form-control form-control-sm chunk-instruct" rows="2"${cloneDeliveryAttrs} onchange="updateChunk(${chunk.id}, 'instruct', this.value)" title="${escapeHtml(t('core.editor.delivery-title', 'Delivery instruction (3-8 words)'))}">${escapeHtml(chunk.instruct || '')}</textarea>
                                    <small class="chunk-delivery-note text-muted" id="chunk-delivery-note-${chunk.id}">${cloneDeliveryNoteHtml}</small>
                                    <div class="chunk-pause-row d-none mt-1 align-items-center gap-1">
                                        <small class="text-muted text-nowrap">${escapeHtml(t('core.editor.pause-after', 'Pause after (ms):'))}</small>
                                        <label class="visually-hidden" for="chunk-pause-after-${chunk.id}">${escapeHtml(t('core.editor.pause-line', 'Pause after line {line} (milliseconds)', {line: chunk.id + 1}))}</label>
                                        <input id="chunk-pause-after-${chunk.id}" type="number" class="form-control form-control-sm chunk-pause-after" style="width:80px;" value="${chunk.pause_after ?? ''}" placeholder="${escapeHtml(t('core.editor.pause-default', 'default'))}" min="0"${typeof maxPauseMs !== 'undefined' && maxPauseMs != null ? ` max="${maxPauseMs}"` : ''} step="50" onchange="updateChunk(${chunk.id}, 'pause_after', this.value === '' ? null : parseInt(this.value))">
                                        <button type="button" class="btn btn-outline-secondary btn-sm" onclick="suggestChunkGap(${chunk.id}, this)" title="${escapeHtml(t('core.editor.suggest-gap-title', 'Opt-in gap suggestion; uses the exact NARRATOR speaker label. Explicit pauses are not replaced.'))}">${escapeHtml(t('core.editor.suggest-gap', 'Suggest gap'))}</button>
                                    </div>
                                </td>
                                <td data-phone-label="${escapeHtml(t('editor.table.status', 'Status'))}"><span class="badge bg-${statusColor} chunk-status-label" data-status="${escapeHtml(chunk.status)}">${escapeHtml(chunkStatusLabel(chunk.status))}</span>${_driftBadge(chunk)}</td>
                                <td data-phone-label="${escapeHtml(t('editor.table.audio-actions', 'Audio / Actions'))}">
                                    <div class="chunk-actions d-flex align-items-center gap-2">
                                        ${actionArea}
                                        ${audioPlayer}
                                    </div>
                                </td>
                            </tr>
                        `;
                    };
                    if (!isCurrentBook(snapshot.book_token)) { return cachedChunks; }
                    if (!isCurrentRead()) { return null; }
                    // Preserve mounted rows, drafts and edit ownership while a replacement
                    // yields. Publish the prepared rows only if the read is still current.
                    const stageReplacement = mounted.some(row => row.dataset?.uid) && chunks.length > renderBatchSize;
                    const fragment = stageReplacement ? document.createDocumentFragment() : null;
                    const range = stageReplacement ? document.createRange() : null;
                    // A save can fail while the detached rows yield. Paint newly
                    // published rows from the failures that still belong to them.
                    const syncPublishedFailures = (start, end) => {
                        if (typeof failedChunkEdits === 'undefined' || !failedChunkEdits.size) { return; }
                        for (let i = start; i < end; i++) {
                            const row = table.rows[i + 1];
                            const key = chunkEditKey(row.dataset.uid, row.dataset.bookToken);
                            if (failedChunkEdits.has(key)) { syncChunkRowFailureMarker(row, key); }
                        }
                    };
                    if (range) { range.selectNodeContents(table); }
                    else {
                        window._chunkPlayerObserver?.disconnect();
                        table.replaceChildren(table.tHead);
                    }
                    for (let offset = 0; offset < chunks.length; offset += renderBatchSize) {
                        // One row group per yield lets the browser skip distant
                        // batches without tracking thousands of layout boundaries.
                        const batch = chunks.slice(offset, offset + renderBatchSize);
                        const html = `<tbody class="chunk-batch" style="--lines:${batch.length}">${batch.map(renderChunk).join('')}</tbody>`;
                        if (fragment) { fragment.append(range.createContextualFragment(html)); }
                        else {
                            table.insertAdjacentHTML('beforeend', html);
                            syncPublishedFailures(offset, Math.min(offset + renderBatchSize, chunks.length));
                        }
                        if (offset + renderBatchSize < chunks.length) {
                            await yieldRender();
                            if (!isCurrentBook(snapshot.book_token)) { return cachedChunks; }
                            if (!isCurrentRead()) { return null; }
                        }
                    }
                    if (fragment) {
                        window._chunkPlayerObserver?.disconnect();
                        table.replaceChildren(table.tHead, fragment);
                        syncPublishedFailures(0, chunks.length);
                    }
                    cacheChunkSnapshot(chunks, refreshBook, snapshot);
                    table.inert = false;
                    for (const chunk of chunks) {
                        const draft = drafts.get(chunk.uid);
                        const row = draft && table.querySelector(`tr[data-id="${chunk.id}"]`);
                        if (!row) { continue; }
                        for (const saved of draft.controls) {
                            const field = row.querySelector(saved.selector);
                            if (!field) { continue; }
                            if (saved.dirty) {
                                if (saved.selector === 'select' && !Array.from(field.options).some(option => option.value === saved.value)) {
                                    const option = document.createElement('option');
                                    option.value = saved.value;
                                    option.textContent = t('core.editor.speaker-custom', '{name} (custom)', {name: saved.value});
                                    field.appendChild(option);
                                }
                                field.value = saved.value;
                                if (saved.selector === 'select') { renderChunkDeliveryNote(row, chunk); }
                            }
                            if (saved.focused) {
                                field.focus({preventScroll: true});
                                if (typeof saved.selectionStart === 'number' && field.setSelectionRange) {
                                    field.setSelectionRange(saved.selectionStart, saved.selectionEnd, saved.selectionDirection);
                                }
                            }
                        }
                        if (draft.expanded) { window.toggleChunkExpand(row.querySelector('.chunk-toggle-btn')); }
                    }
                    if (retainedChunk) {
                        const replacement = table.querySelector(`.chunk-audio[data-id="${retainedChunk.id}"]`);
                        if (replacement) {
                            playingAudio.dataset.id = String(retainedChunk.id);
                            playingAudio.setAttribute('onplay', `stopOthers(${retainedChunk.id})`);
                            playingAudio.addEventListener('loadedmetadata', () => {
                                if (refreshBook !== currentBookFilename || !playingAudio.isConnected) { return; }
                                playingAudio.currentTime = playbackTime;
                                void playingAudio.play().then(() => {
                                    if (refreshBook !== currentBookFilename || !playingAudio.isConnected) { playingAudio.pause(); }
                                }).catch(() => {
                                    showToast(t('editor.playback.resume-failed', 'The editor refreshed, but playback could not resume. Press Play on the chunk to continue listening.'), 'warning');
                                });
                            }, {once: true});
                            replacement.replaceWith(playingAudio);
                            playingAudio.load();
                        }
                    }
                    if (document.getElementById('chk-drift-only')?.checked) { applyDriftFilter(); }
                    if (window._chunkPlayerObserver) {
                        table.querySelectorAll('button.chunk-audio').forEach(button => window._chunkPlayerObserver.observe(button));
                    }
                } finally {
                    table.inert = false;
                    if (sameBook && document.activeElement === document.body && activeField?.isConnected
                            && isCurrentBook(snapshot.book_token) && table.contains(activeField)) {
                        activeField.focus({preventScroll: true});
                    }
                    table.setAttribute('aria-busy', 'false');
                }
            }

            window.renderEditorQualityInbox?.();

            // If any chunk is generating, poll (without full redraw). Once a
            // single-chunk render finishes, reload the saved-server clone
            // delivery state because the request may have observed a schema change.
            const pendingDelivery = window._pendingSingleChunkDeliveryRefresh;
            const pendingMatchesBook = !!(pendingDelivery
                && pendingDelivery.book === refreshBook
                && pendingDelivery.token === snapshot.book_token);
            const hasGeneratingChunk = chunks.some(c => c.status === 'generating');
            if (!isRenderingAll && hasGeneratingChunk) {
                scheduleGenerationChunkPoll(refreshBook, selectionEpoch);
            } else if (!isRenderingAll && (hadGeneratingChunk || pendingMatchesBook)) {
                finishRenderDeliveryRefresh();
            }

            return chunks;
        }

        function finishRenderDeliveryRefresh() {
            window._pendingSingleChunkDeliveryRefresh = null;
            window.refreshTtsExternalCloneDeliveryState?.();
        }

        function cacheChunkSnapshot(chunks, book, snapshot) {
            cachedChunks = chunks;
            chunkSnapshotBook = book;
            chunkSnapshotRevision = snapshot.revision;
            // Only a complete snapshot proves that a refused edit's UID is
            // gone. An index may now belong to a different line.
            if (snapshot.full && typeof failedChunkEdits !== 'undefined' && failedChunkEdits.size) {
                const presentUids = new Set(chunks.map(chunk => chunk.uid));
                for (const key of failedChunkEdits.keys()) {
                    const {bookToken, uid} = readChunkEditKey(key);
                    if (bookToken === snapshot.book_token && uid && !presentUids.has(uid)) {
                        failedChunkEdits.delete(key);
                    }
                }
            }
        }

        window.toggleChunkExpand = (btn) => {
            const row = btn.closest('tr');
            const expanding = !row.classList.contains('expanded');
            row.classList.toggle('expanded');

            row.querySelectorAll('.chunk-text, .chunk-instruct').forEach(ta => {
                if (expanding) {
                    // Auto-size to content
                    ta.style.height = 'auto';
                    ta.style.height = ta.scrollHeight + 'px';
                    ta.style.overflow = 'visible';
                } else {
                    // Collapse back to 2 rows
                    ta.style.height = '';
                    ta.style.overflow = '';
                }
            });

            // Show/hide pause_after control
            row.querySelectorAll('.chunk-pause-row').forEach(el => {
                if (expanding) {
                    el.classList.remove('d-none');
                    el.classList.add('d-flex');
                } else {
                    el.classList.remove('d-flex');
                    el.classList.add('d-none');
                }
            });
        };

        function captureChunkMutation(id) {
            const book = currentBookFilename;
            const token = chunkSnapshotBookToken;
            const uid = cachedChunks.find(chunk => chunk.id === id)?.uid;
            if (document.getElementById('chunks-table-body')?.getAttribute?.('aria-busy') === 'true') {
                throw new Error(t('editor.loading-wait', 'Wait for the Editor to finish loading before changing a line.'));
            }
            if (!token || !uid || chunkSnapshotBook !== book) {
                throw new Error('Reload the Editor before changing this row.');
            }
            return {
                query: new URLSearchParams({expected_book_token: token, expected_uid: uid}).toString(),
                uid, bookToken: token,
                isCurrent: () => book === currentBookFilename && token === chunkSnapshotBookToken
            };
        }

        window.clearSynthesisRecoveryWindows = async () => {
            const book = currentBookFilename;
            const token = chunkSnapshotBookToken;
            try {
                if (!token || chunkSnapshotBook !== book) {
                    throw new Error(t('editor.recovery.open-editor-first', 'Open Editor to load the current book before clearing recovery windows.'));
                }
                await API.post('/api/tts/recovery/clear', {expected_book_token: token});
                if (book === currentBookFilename && token === chunkSnapshotBookToken) {
                    showToast(t('editor.recovery.cleared', 'Retained recovery windows cleared. Saved takes were kept.'), 'success');
                }
            } catch (error) {
                showToast(describeApiError(error), 'error');
            }
        };

        window.differentTake = async (id) => {
            try {
                const context = captureChunkMutation(id);
                const row = cachedChunks.find(chunk => chunk.id === id);
                if (!row) { return; }
                await API.post(`/api/chunks/${id}?${context.query}`, {take: (row.take || 0) + 1});
                if (!context.isCurrent()) { return; }
                await loadChunks();
                await window.generateChunk(id);
            } catch (e) {
                showActionError(t('editor.take.change-failed', 'Failed to change take'), e, t('editor.take.change-failed-recovery', 'Refresh the Editor and check whether the take changed before retrying.'), "error");
            }
        };

        window.insertChunkAfter = async (id) => {
            try {
                const context = captureChunkMutation(id);
                await API.post(`/api/chunks/${id}/insert?${context.query}`, {});
                if (!context.isCurrent()) { return; }
                await loadChunks(true);
            } catch (e) {
                showActionError(t('editor.line.insert-failed', 'Failed to insert line'), e, t('editor.line.insert-failed-recovery', 'Refresh the Editor and check whether the new line exists before inserting again.'), "error");
            }
        };

        let _lastDeleted = null;
        const _deletedChunks = [];
        function renderDeleteUndo() {
            const button = document.getElementById('editor-undo-delete');
            const deleted = _deletedChunks.at(-1);
            _lastDeleted = deleted || null;
            if (!button) { return; }
            button.hidden = !deleted;
            if (deleted) {
                const count = _deletedChunks.length;
                if (pluralForm(count) === 'one') {
                    setUiMessage(button, 'editor.delete.undo-count-one', 'Undo last deletion ({count} deletion available)', {count});
                } else {
                    setUiMessage(button, 'editor.delete.undo-count-many', 'Undo last deletion ({count} deletions available)', {count});
                }
            }
        }
        let _undoToastSequence = 0;
        let _deleteChunkQueue = Promise.resolve();

        window.deleteChunk = async (id) => {
            try {
                const context = captureChunkMutation(id);
                const uid = cachedChunks.find(chunk => chunk.id === id).uid;
                const previous = _deleteChunkQueue;
                let release;
                _deleteChunkQueue = new Promise(resolve => { release = resolve; });
                try {
                    await previous;
                    if (!context.isCurrent()) { return; }
                    const currentId = cachedChunks.find(chunk => chunk.uid === uid)?.id;
                    const request = captureChunkMutation(currentId);
                    const res = await fetch(`/api/chunks/${currentId}?${request.query}`, { method: 'DELETE' });
                    await API._handleError(res);
                    const data = await res.json();
                    if (!context.isCurrent()) { return; }

                    // Store for undo
                    const toastId = 'toast-undo-' + Date.now() + '-' + (++_undoToastSequence);
                    _deletedChunks.push({ chunk: data.deleted, at_index: currentId, undo_token: data.undo_token, toastId, book: currentBookFilename, bookToken: chunkSnapshotBookToken });
                    if (_deletedChunks.length > 128) { _deletedChunks.shift(); }
                    renderDeleteUndo();

                    // Show toast with undo action
                    const container = document.getElementById('toast-container');
                    const wrapper = document.createElement('div');
                    wrapper.innerHTML = `
                        <div id="${toastId}" class="toast align-items-center text-white bg-warning border-0" role="alert">
                            <div class="d-flex">
                                <div class="toast-body text-dark"><span class="deleted-line-summary"></span>
                                    <a href="#" class="ms-2 fw-bold text-dark">${escapeHtml(t('editor.delete.undo', 'Undo'))}</a>
                                </div>
                                <button type="button" class="btn-close me-2 m-auto" data-bs-dismiss="toast" aria-label="${escapeHtml(t('core.toast.dismiss', 'Dismiss notification'))}"></button>
                            </div>
                        </div>`;
                    const el = wrapper.firstElementChild;
                    setUiMessage(el.querySelector('.deleted-line-summary'), 'editor.delete.summary', 'Line deleted ({speaker}: "{text}...")', {speaker: data.deleted.speaker, text: (data.deleted.text || '').substring(0, 40)});
                    setUiMessage(el.querySelector('a'), 'editor.delete.undo', 'Undo');
                    el.querySelector('a').addEventListener('click', (event) => {
                        event.preventDefault();
                        undoDeleteChunk(toastId);
                    });
                    container.appendChild(el);
                    const toast = new bootstrap.Toast(el, { delay: 8000 });
                    toast.show();
                    el.addEventListener('hidden.bs.toast', () => { el.remove(); });

                    await loadChunks(true);
                } finally {
                    release();
                }
            } catch (e) {
                showActionError(t('editor.line.delete-failed', 'Failed to delete line'), e, t('editor.line.delete-failed-recovery', 'Refresh the Editor and check whether the line was removed before deleting again. Use Undo if the completed deletion is still offered.'), "error");
            }
        };

        window.undoDeleteChunk = async (toastId = _lastDeleted?.toastId) => {
            if (!_lastDeleted || _lastDeleted.toastId !== toastId) {
                showToast(t('editor.delete.nothing', 'Nothing to undo'), 'warning');
                return;
            }

            const deleted = _lastDeleted;
            if (deleted.book !== currentBookFilename || deleted.bookToken !== chunkSnapshotBookToken) {
                _deletedChunks.length = 0;
                renderDeleteUndo();
                showToast(t('editor.delete.stale', 'Undo is unavailable because the book changed. Refresh the Editor.'), 'warning');
                return;
            }
            _deletedChunks.pop();
            _lastDeleted = null;
            const button = document.getElementById('editor-undo-delete');
            if (button) { button.disabled = true; }
            try {
                await API.post('/api/chunks/restore', {
                    chunk: deleted.chunk,
                    at_index: deleted.at_index,
                    undo_token: deleted.undo_token
                });

                // Dismiss the toast
                const el = document.getElementById(toastId);
                if (el) {
                    const toast = bootstrap.Toast.getInstance(el);
                    if (toast) { toast.hide(); }
                }

                showToast(t('editor.delete.restored', 'Line restored'), 'success');
                await loadChunks(true);
            } catch (e) {
                showActionError(t('editor.delete.undo-failed', 'Undo failed'), e, t('editor.delete.undo-failed-recovery', 'Refresh the Editor and check whether the deleted line was restored before using Undo again.'), "error");
            } finally {
                if (button) { button.disabled = false; }
                renderDeleteUndo();
            }
        };

        window.stopOthers = (id) => {
            if (isPlayingSequence) { return; } // Sequence player handles its own logic
            document.querySelectorAll('audio').forEach(audio => {
                if (audio.dataset.id != id) {
                    audio.pause();
                }
            });
        };

        window.playSequence = async () => {
            const sequenceEpoch = ++playbackSequenceEpoch;
            isPlayingSequence = true;
            clearTimeout(sequencePauseTimer);
            sequencePauseTimer = null;
            const isCurrentSequence = () => isPlayingSequence && sequenceEpoch === playbackSequenceEpoch;
            const btn = document.getElementById('btn-play-seq');
            btn.innerHTML = `<i class="fas fa-stop me-1"></i>${escapeHtml(t('editor.sequence.stop', 'Stop'))}`;
            btn.onclick = stopSequence;
            btn.classList.replace('btn-primary', 'btn-danger');

            let currentIndex = 0;
            let skippedCount = 0;
            let pausePlan = new Map();
            let trimPlan = new Map();
            let playableIds = null;
            let lastPlayedId = null;
            let lastPlayedEndedAt = null;
            let skippedSinceLastPlayed = false;
            try {
                const plan = await API.get('/api/chunks/playback_plan');
                if (!isCurrentSequence()) { return; }
                pausePlan = new Map(((plan && plan.pauses) || []).map(
                    row => [Number(row.chunk_id), Number(row.pause_ms)]));
                const trims = plan && Array.isArray(plan.trims) ? plan.trims : null;
                trimPlan = new Map((trims || []).filter(row => row
                    && Number.isFinite(Number(row.chunk_id))
                    && Number.isFinite(Number(row.start_ms))
                    && Number.isFinite(Number(row.end_ms))
                    && Number(row.end_ms) > Number(row.start_ms)).map(row => [Number(row.chunk_id), {
                    start_ms: Number(row.start_ms),
                    end_ms: Number(row.end_ms)}]));
                // An explicit empty trim list means nothing decodable is
                // playable. Only an older payload without trims falls open.
                playableIds = trims ? new Set(trimPlan.keys()) : null;
            } catch (error) {
                if (!isCurrentSequence()) { return; }
                console.error('Playback timing plan failed:', error);
                showActionError(t('editor.playback.timing-failed', 'Could not load playback timing'), error, t('editor.playback.timing-failed-recovery', 'Check the reported error and your connection, then try playing the sequence again.'), 'warning');
                stopSequence();
                return;
            }

            const getAudioId = (audio) => {
                const direct = audio.dataset && audio.dataset.id;
                if (direct !== undefined && direct !== null && direct !== '') {
                    return Number(direct);
                }
                const row = audio.closest('tr');
                return row && row.dataset ? Number(row.dataset.id) : NaN;
            };
            const getTrim = (chunkId) => trimPlan.get(chunkId) || null;
            const isPlayable = (audio) => {
                if (!getChunkPlayerSource(audio)) { return false; }
                const chunkId = getAudioId(audio);
                return playableIds === null || playableIds.has(chunkId);
            };
            const fetchGap = async (fromId, toId) => {
                if (!Number.isFinite(fromId) || !Number.isFinite(toId)) { return 0; }
                try {
                    const response = await API.get(
                        `/api/chunks/playback_gap?from_id=${fromId}&to_id=${toId}`);
                    const pause = Number(response && response.pause_ms);
                    return Number.isFinite(pause) && pause > 0 ? pause : 0;
                } catch (error) {
                    console.error('Playback gap lookup failed:', error);
                    return 0;
                }
            };
            const schedule = (delay, callback) => {
                if (delay > 0) {
                    sequencePauseTimer = setTimeout(() => {
                        sequencePauseTimer = null;
                        if (isCurrentSequence()) { callback(); }
                    }, delay);
                } else {
                    callback();
                }
            };
            const scheduleGap = (delay, callback) => {
                // The gap starts when the previous chunk ended, not when this
                // one became ready or when a failed play attempt returned.
                const elapsed = lastPlayedEndedAt === null
                    ? 0 : Math.max(0, Date.now() - lastPlayedEndedAt);
                const remaining = Number.isFinite(Number(delay))
                    ? Math.max(0, Number(delay) - elapsed) : 0;
                schedule(remaining, callback);
            };
            const finish = () => {
                stopSequence();
                if (skippedCount > 0) {
                    showToast(t('editor.sequence.finished', 'Play Sequence finished - {count} chunk(s) skipped due to playback errors', {count: skippedCount}), 'warning');
                }
            };
            const startAudio = (audio, chunkId) => {
                if (typeof audio._clearSequenceAttempt === 'function') {
                    audio._clearSequenceAttempt();
                }
                const trim = getTrim(chunkId);
                const startMs = trim && Number.isFinite(trim.start_ms) ? trim.start_ms : 0;
                // Always reset, including a zero trim start: a word-timing
                // seek or an inline preview may have left this element
                // mid-clip.
                try { audio.currentTime = startMs / 1000; } catch (error) {}
                let advanced = false;
                let trimTimer = null;
                const clearAttempt = () => {
                    if (trimTimer !== null) {
                        clearTimeout(trimTimer);
                        trimTimer = null;
                    }
                    audio.onended = null;
                    audio.onerror = null;
                    audio.ontimeupdate = null;
                    if (audio._clearSequenceAttempt === clearAttempt) {
                        delete audio._clearSequenceAttempt;
                    }
                };
                audio._clearSequenceAttempt = clearAttempt;
                const advanceOnce = (isSkip) => {
                    if (advanced || !isCurrentSequence()) { return; }
                    advanced = true;
                    clearAttempt();
                    if (isSkip) {
                        skippedCount++;
                        skippedSinceLastPlayed = true;
                    } else {
                        lastPlayedId = chunkId;
                        lastPlayedEndedAt = Date.now();
                        skippedSinceLastPlayed = false;
                    }
                    currentIndex++;
                    playNext();
                };
                if (trim && Number.isFinite(trim.end_ms)) {
                    const stopAtTrimEnd = () => {
                        if (!advanced && isCurrentSequence()
                                && audio.currentTime * 1000 >= trim.end_ms - 15) {
                            try { audio.pause(); } catch (error) {}
                            advanceOnce(false);
                        }
                    };
                    audio.ontimeupdate = stopAtTrimEnd;
                    // timeupdate is only ~4 Hz; schedule the canonical end too
                    // so the kept tail is not left audible.
                    const remaining = trim.end_ms - startMs;
                    if (remaining > 0) {
                        trimTimer = setTimeout(() => {
                            trimTimer = null;
                            if (!advanced && isCurrentSequence() && !audio.paused) {
                                stopAtTrimEnd();
                            }
                        }, remaining + 10);
                    }
                }
                audio.onended = () => advanceOnce(false);
                audio.onerror = () => {
                    console.error('Audio error, skipping');
                    advanceOnce(true);
                };
                const playPromise = audio.play();
                if (playPromise !== undefined) {
                    playPromise.catch(e => {
                        console.error('Play failed (empty or skipped):', e);
                        advanceOnce(true);
                    });
                }
            };
            const playNext = () => {
                if (!isCurrentSequence()) { return; }
                const audios = Array.from(document.querySelectorAll('.chunk-audio'));
                while (currentIndex < audios.length && !isPlayable(audios[currentIndex])) {
                    if (getChunkPlayerSource(audios[currentIndex])) {
                        skippedCount++;
                        skippedSinceLastPlayed = true;
                    }
                    currentIndex++;
                }
                if (currentIndex >= audios.length) { finish(); return; }
                const audio = ensureChunkAudio(audios[currentIndex]);
                const chunkId = getAudioId(audio);
                const tr = audio.closest('tr');
                document.querySelectorAll('tr').forEach(r => r.classList.remove('table-primary'));
                tr.classList.add('table-primary');
                scrollEditorChunkRowIntoView(tr);

                const ready = () => {
                    if (!isCurrentSequence()) { return; }
                    const apply = () => {
                        if (isCurrentSequence()) { startAudio(audio, chunkId); }
                    };
                    if (lastPlayedId === null) { apply(); return; }
                    if (!skippedSinceLastPlayed) {
                        scheduleGap(Number(pausePlan.get(lastPlayedId)) || 0, apply);
                        return;
                    }
                    fetchGap(lastPlayedId, chunkId).then(delay => {
                        if (isCurrentSequence()) { scheduleGap(delay, apply); }
                    });
                };
                if (typeof audio.addEventListener === 'function'
                        && audio.readyState !== undefined && audio.readyState < 3) {
                    let readyTimer = null;
                    let settled = false;
                    function clearReady() {
                        audio.removeEventListener('canplay', onReady);
                        audio.removeEventListener('error', onError);
                        if (readyTimer !== null) {
                            clearTimeout(readyTimer);
                            readyTimer = null;
                        }
                        if (audio._clearSequenceAttempt === clearReady) {
                            delete audio._clearSequenceAttempt;
                        }
                    }
                    function skipUnready() {
                        if (settled) { return; }
                        settled = true;
                        clearReady();
                        if (!isCurrentSequence()) { return; }
                        skippedCount++;
                        skippedSinceLastPlayed = true;
                        currentIndex++;
                        playNext();
                    }
                    function onReady() {
                        if (settled) { return; }
                        settled = true;
                        clearReady();
                        if (isCurrentSequence()) { ready(); }
                    }
                    function onError() {
                        skipUnready();
                    }
                    audio.addEventListener('canplay', onReady);
                    audio.addEventListener('error', onError);
                    audio._clearSequenceAttempt = clearReady;
                    readyTimer = setTimeout(skipUnready, SEQUENCE_READY_TIMEOUT_MS);
                    if (audio.preload !== 'auto' || audio.networkState === undefined || audio.networkState === 0) {
                        audio.preload = 'auto';
                        try { audio.load(); } catch (error) {}
                    }
                } else {
                    ready();
                }
            };

            playNext();
        };

        window.stopSequence = () => {
            clearTimeout(sequencePauseTimer);
            sequencePauseTimer = null;
            playbackSequenceEpoch++;
            isPlayingSequence = false;
            document.querySelectorAll('audio').forEach(a => {
                if (typeof a._clearSequenceAttempt === 'function') {
                    try { a._clearSequenceAttempt(); } catch (error) {}
                }
                delete a._clearSequenceAttempt;
                a.pause();
                a.currentTime = 0;
                a.onended = null;
                a.onerror = null;
                a.ontimeupdate = null;
            });
            document.querySelectorAll('tr').forEach(r => r.classList.remove('table-primary'));

            const btn = document.getElementById('btn-play-seq');
            if (btn) {
                btn.innerHTML = `<i class="fas fa-play me-1"></i>${escapeHtml(t('editor.toolbar.play-sequence', 'Play Sequence'))}`;
                btn.onclick = playSequence;
                btn.classList.replace('btn-danger', 'btn-primary');
            }
        };

        window.retirePlaybackSequence = () => {
            if (isPlayingSequence) { stopSequence(); }
        };

        const pendingChunkEdits = new Map();
        const failedChunkEdits = new Map();
        const queuedChunkEdits = new Map();
        let chunkEditsRevision = 0;
        let chunkEditOrder = 0;

        // A numeric row id is reused after a reorder or a book switch, and the
        // same uid can move to a different index. Work and failures are owned
        // by the stable book token + uid (with the field kept in the failure
        // map), never by the transient index.
        function chunkEditKey(uid, bookToken) {
            return JSON.stringify([bookToken, uid]);
        }

        function readChunkEditKey(key) {
            if (typeof key !== 'string') { return {bookToken: null, uid: null, id: Number(key)}; }
            try {
                const [bookToken, uid, id] = JSON.parse(key);
                return {bookToken, uid, id};
            } catch (error) {
                return {bookToken: null, uid: null, id: Number(key)};
            }
        }

        function isRelevantChunkEditKey(key, bookToken = chunkSnapshotBookToken, uids = null) {
            const owner = readChunkEditKey(key);
            return owner.bookToken === null || (owner.bookToken === bookToken && (!uids || uids.has(owner.uid)));
        }

        function getCurrentChunkEditRow(id, uid, bookToken) {
            if (bookToken !== chunkSnapshotBookToken) { return null; }
            const row = document.querySelector(`#chunks-table-body tr[data-id="${id}"]`);
            return row?.dataset.uid === uid && row?.dataset.bookToken === bookToken ? row : null;
        }

        function getFailedChunkEntries(key) {
            const entry = failedChunkEdits.get(key);
            if (!entry) { return []; }
            if (entry.failures instanceof Map) { return Array.from(entry.failures.values()); }
            return [{error: entry.error || entry, fields: entry.field ? String(entry.field).split(', ') : []}];
        }

        function isCurrentChunkEditRow(id, uid, bookToken) {
            return !!getCurrentChunkEditRow(id, uid, bookToken)
                && cachedChunks.find(chunk => chunk.id === id && chunk.uid === uid)?.uid === uid;
        }

        function getFailedChunkEdits() {
            return Array.from(failedChunkEdits.entries(), ([key, entry]) => {
                if (!isRelevantChunkEditKey(key)) { return null; }
                const {uid} = readChunkEditKey(key);
                // The line number follows the uid in the *current* snapshot,
                // not the index captured when the save was first refused.
                const current = typeof cachedChunks !== 'undefined' && Array.isArray(cachedChunks)
                    ? cachedChunks.find(chunk => chunk.uid === uid) : null;
                const failures = getFailedChunkEntries(key);
                return {
                    line: (current ? current.id : (entry?.id ?? 0)) + 1,
                    field: Array.from(new Set(failures.flatMap(failure => failure.fields || []))).join(', '),
                    reason: failures[0]?.error?.message || String(failures[0]?.error || ''),
                };
            }).filter(Boolean);
        }

        function getEditorFailedEditsSummary() {
            const failed = getFailedChunkEdits();
            if (!failed.length) { return ''; }
            const first = failed[0];
            return failed.length === 1
                ? t('editor.integrity.save-failed-one', 'Line {line} failed to save — {reason}', {line: first.line, reason: first.reason})
                : t('editor.integrity.save-failed', '{count} line edits failed to save — {reason}', {count: failed.length, reason: first.reason});
        }
        window.getEditorFailedEditsSummary = getEditorFailedEditsSummary;

        function setFailedChunkEdits(key, id, uid, bookToken, fields, error, order) {
            let entry = failedChunkEdits.get(key);
            if (!(entry?.failures instanceof Map)) {
                entry = {failures: new Map(), error, field: '', id, uid, bookToken};
                failedChunkEdits.set(key, entry);
            }
            for (const field of fields) { entry.failures.set(field, {error, fields, order}); }
            entry.error = error;
            entry.field = Array.from(entry.failures.keys()).join(', ');
        }

        function clearFailedChunkEdits(key, fields, order) {
            const entry = failedChunkEdits.get(key);
            if (!entry) { return; }
            if (!(entry.failures instanceof Map)) {
                const recorded = String(entry.field || '').split(', ').filter(Boolean);
                if (!recorded.length || recorded.some(field => fields.includes(field))) { failedChunkEdits.delete(key); }
                return;
            }
            for (const field of fields) {
                const failure = entry.failures.get(field);
                if (failure && failure.order <= order) { entry.failures.delete(field); }
            }
            if (!entry.failures.size) { failedChunkEdits.delete(key); return; }
            entry.field = Array.from(entry.failures.keys()).join(', ');
            entry.error = entry.failures.values().next().value.error;
        }

        // The red marker is derived, never set directly: an unrelated field
        // settling or a full redraw must not hide a still-outstanding failure.
        function syncChunkRowFailureMarker(row, key) {
            if (!row?.classList) { return; }
            const failed = getFailedChunkEntries(key).length > 0;
            if (typeof row.classList.toggle === 'function') { row.classList.toggle('text-danger', failed); }
            else if (failed && typeof row.classList.add === 'function') { row.classList.add('text-danger'); }
            else if (!failed && typeof row.classList.remove === 'function') { row.classList.remove('text-danger'); }
        }

        function applyChunkEdits(id, data) {
            const row = document.querySelector(`#chunks-table-body tr[data-id="${id}"]`);
            const uid = row?.dataset.uid;
            const bookToken = row?.dataset.bookToken;
            if (!uid || !bookToken) { throw new Error('Reload the Editor before saving this row.'); }
            const key = chunkEditKey(uid, bookToken);
            const query = new URLSearchParams({expected_book_token: bookToken, expected_uid: uid}).toString();
            const previous = pendingChunkEdits.get(key);
            const captured = JSON.parse(JSON.stringify(data));
            const fields = Object.keys(captured);
            if (fields.includes('speaker')) {
                renderChunkDeliveryNote(row, cachedChunks.find(chunk => chunk.uid === uid));
            }
            chunkEditsRevision++;
            const order = ++chunkEditOrder;
            let intents = queuedChunkEdits.get(key);
            if (!intents) { intents = new Map(); queuedChunkEdits.set(key, intents); }
            intents.set(order, captured);
            invalidateEditorIntegrity('Edits awaiting save');
            window.markEditorReviewStale?.();
            const request = (async () => {
                if (previous) { await previous.catch(() => {}); }
                try {
                    const rowsAtPost = cachedChunks;
                    const saved = await API.post(`/api/chunks/${id}?${query}`, captured);
                    if (!isCurrentChunkEditRow(id, uid, bookToken)) { return; }
                    const newerRows = rowsAtPost !== cachedChunks;
                    cachedChunks = cachedChunks.map(chunk => {
                        if (chunk.id !== id || chunk.uid !== uid) { return chunk; }
                        const next = {...chunk, ...captured};
                        if (fields.includes('speaker') && !(newerRows && chunk.speaker === saved?.speaker)) {
                            next.clone_ignores_delivery = saved?.clone_ignores_delivery === true;
                        }
                        if (saved && typeof saved === 'object') {
                            // Only the confirmed reply may change cached state.
                            // Queued field drafts stay in the DOM until their own
                            // POST succeeds, so a full redraw keeps showing them.
                            for (const field of [...fields, 'status', 'error', 'audio_path', 'audio_revision', 'drift']) {
                                if (Object.prototype.hasOwnProperty.call(saved, field)) { next[field] = saved[field]; }
                            }
                        }
                        return next;
                    });
                    // The server can normalize an edit without changing its revision.
                    chunkSnapshotRevision = null;
                    clearFailedChunkEdits(key, fields, order);
                    const activeRow = getCurrentChunkEditRow(id, uid, bookToken);
                    syncChunkRowFailureMarker(activeRow, key);
                    const confirmed = cachedChunks.find(chunk => chunk.id === id && chunk.uid === uid);
                    if (confirmed && activeRow && typeof updateChunkRow === 'function') { updateChunkRow(confirmed); }
                    if (fields.includes('speaker')) {
                        // A concurrent cast refresh or earlier poll can finish on either side of this ACK.
                        if (chunkRefreshPromise) { chunkRefreshAgain = true; }
                        else if (newerRows) { window.refreshEditorForVoiceChange?.(); }
                    }
                } catch (error) {
                    // A refusal belongs to the saved UID even if it moved.
                    // A different book or a removed UID has no row to mark.
                    if (bookToken !== chunkSnapshotBookToken) { return; }
                    const current = cachedChunks.find(chunk => chunk.uid === uid);
                    if (!current) { return; }
                    setFailedChunkEdits(key, current.id, uid, bookToken, fields, error, order);
                    const activeRow = getCurrentChunkEditRow(current.id, uid, bookToken);
                    syncChunkRowFailureMarker(activeRow, key);
                    throw error;
                } finally {
                    intents.delete(order);
                    if (!intents.size) { queuedChunkEdits.delete(key); }
                }
            })();
            pendingChunkEdits.set(key, request);
            request.finally(() => {
                if (pendingChunkEdits.get(key) === request) { pendingChunkEdits.delete(key); }
                window.renderEditorLineInspector?.();
                void refreshEditorIntegrity();
            }).catch(() => {});
            return request;
        }

        function isEditorEditPending() {
            const currentBook = typeof chunkSnapshotBookToken === 'undefined' ? null : chunkSnapshotBookToken;
            const inBook = key => {
                if (typeof key !== 'string') { return true; }
                try { return currentBook === null || JSON.parse(key)[0] === currentBook; }
                catch (error) { return true; }
            };
            return Array.from(pendingChunkEdits.keys()).some(inBook)
                || Array.from(failedChunkEdits.keys()).some(inBook);
        }

        async function flushChunkEdits() {
            return flushChunkEditsFor(chunkSnapshotBookToken);
        }

        async function flushChunkEditsFor(bookToken, uids = null) {
            while (true) {
                const pending = Array.from(pendingChunkEdits.entries())
                    .filter(([key]) => isRelevantChunkEditKey(key, bookToken, uids))
                    .map(([, request]) => request);
                if (!pending.length) { break; }
                await Promise.allSettled(pending);
            }
            const failure = Array.from(failedChunkEdits.entries())
                .find(([key]) => isRelevantChunkEditKey(key, bookToken, uids));
            if (failure) { throw failure[1].error; }
        }

        async function ensureEditorRenderSnapshot() {
            // Pin the book for the whole barrier. Another book can become
            // active while A's writes are still in flight; its pending save
            // must not be mistaken for A's, and its snapshot must never be
            // returned as A's.
            const bookToken = chunkSnapshotBookToken;
            const stillCurrent = () => chunkSnapshotBookToken === bookToken;
            const refuse = () => { throw new Error(t('safety.core.editor.restart-render', 'Active book changed; restart rendering for the current book.')); };
            while (true) {
                if (!stillCurrent()) { refuse(); }
                // Includes the focused textarea whose onchange has not fired yet.
                await Promise.all(Array.from(document.querySelectorAll('#chunks-table-body tr[data-id]'))
                    .filter(row => row.dataset.bookToken === bookToken)
                    .map(row => saveRowEdits(Number(row.dataset.id), true)));
                if (!stillCurrent()) { refuse(); }
                await flushChunkEditsFor(bookToken);
                if (!stillCurrent()) { refuse(); }
                const revision = chunkEditsRevision;
                const chunks = await API.get('/api/chunks');
                if (!stillCurrent()) { refuse(); }
                if (revision === chunkEditsRevision) { return chunks; }
            }
        }

        function getEditorFieldValue(field, value, saved) {
            // Textareas expose CRLF and CR as LF. An unchanged visible value
            // must retain the saved bytes, including during a render barrier.
            if ((field === 'text' || field === 'instruct') && typeof saved === 'string'
                    && value === saved.replace(/\r\n?/g, '\n')) { return saved; }
            return value;
        }

        window.suggestChunkGap = async (id, button) => {
            button.disabled = true;
            try {
                await ensureEditorRenderSnapshot();
                const target = captureChunkMutation(id);
                const url = `/api/chunks/${id}/gap_suggestion?${target.query}`;
                const suggestion = await API.get(url);
                if (!target.isCurrent()) { throw new Error(t('safety.core.editor.book-changed', 'Active book changed; request a new suggestion.')); }
                if (suggestion.pause_after === null) {
                    showToast(t('core.editor.no-gap', 'No suggested gap here. Existing explicit pauses are kept.'), 'info');
                    return;
                }
                if (!await showConfirm(formatUiSafetyText('safety.core.editor.apply-gap', 'Set pause after this line to {pause} ms? Uses NARRATOR as the narrator. Speech, delivery instructions and takes stay unchanged.', {pause: suggestion.pause_after}), {title: t('safety.core.editor.apply-gap.title', 'Apply suggested gap?'), actionLabel: t('core.editor.apply-gap', 'Apply gap')})) { return; }
                await flushChunkEditsFor(target.bookToken, new Set([target.uid]));
                if (!target.isCurrent()) { throw new Error(t('safety.core.editor.book-changed', 'Active book changed; request a new suggestion.')); }
                await API.post(url, {expected_revision: suggestion.revision});
                if (!target.isCurrent()) { return; }
                await loadChunks();
                showToast(t('core.editor.gap-saved', 'Gap saved. Re-export to update joined audio; no speech regeneration needed.'), 'success');
            } catch (error) {
                showActionError(t('core.editor.suggest-gap-action', 'Suggest gap'), error);
            } finally {
                button.disabled = false;
            }
        };

        window.updateChunk = async (id, field, value) => {
            try {
                const data = {};
                data[field] = value;
                await applyChunkEdits(id, data);
                // Don't reload entire table to preserve focus, but maybe update status badge if needed
                // For now, next loadChunks will show updated status (pending)
            } catch (e) {
                console.error("Update failed", e);
                showActionError(t('core.editor.save-line-failed', 'Could not save this line'), e,
                    t('core.editor.save-line-recovery', 'Fix the reported problem, then edit and save the line again. Reload the Editor if it keeps refusing.'));
            }
        };

        // Save all pending edits from a row before generation
        async function saveRowEdits(id, changedOnly = false) {
            const tr = document.querySelector(`tr[data-id="${id}"]`);
            if (!tr) { return; }

            const inputs = tr.querySelectorAll('input, textarea, select');
            const data = {};
            const editKey = chunkEditKey(tr.dataset.uid, tr.dataset.bookToken);
            const cached = cachedChunks.find(chunk => chunk.id === id && chunk.uid === tr.dataset.uid);

            inputs.forEach(input => {
                const changeHandler = input.getAttribute('onchange');
                if (changeHandler) {
                    // Extract field name from onchange="updateChunk(id, 'field', this.value)"
                    const match = changeHandler.match(/updateChunk\(\d+,\s*'(\w+)'/);
                    if (match) {
                        data[match[1]] = getEditorFieldValue(match[1], input.value, cached?.[match[1]]);
                    }
                }
            });

            // Coerce pause_after: empty string means clear the override
            if ('pause_after' in data) {
                data.pause_after = data.pause_after === '' ? null : parseInt(data.pause_after);
            }

            if (changedOnly && !pendingChunkEdits.has(editKey) && !failedChunkEdits.has(editKey)) {
                if (cached) {
                    for (const field of Object.keys(data)) {
                        const saved = field === 'pause_after' ? (cached[field] ?? null) : (cached[field] ?? '');
                        if (data[field] === saved) { delete data[field]; }
                    }
                }
            }

            // Save all fields at once
            if (Object.keys(data).length > 0) {
                console.log(`Saving chunk ${id} with data:`, data);
                await applyChunkEdits(id, data);
                console.log(`Chunk ${id} saved successfully`);
            }
        }

        window.generateChunk = async (id) => {
            try {
                const book = currentBookFilename;
                const selectionEpoch = window._bookSelectionEpoch;
                const context = captureChunkMutation(id);
                // First, save any pending edits in this row
                await saveRowEdits(id);
                if (!context.isCurrent()) { throw new Error(t('safety.core.editor.restart-render', 'Active book changed; restart rendering for the current book.')); }

                // Skip empty lines
                const tr = document.querySelector(`tr[data-id="${id}"]`);
                if (tr) {
                    const textArea = tr.querySelector('.chunk-text');
                    if (textArea && !textArea.value.trim()) {
                        showToast(t('core.editor.empty-line', 'Cannot generate audio for an empty line'), 'error');
                        return;
                    }
                }

                // Optimistic UI update
                if (tr) {
                    const statusBadge = tr.querySelector('.badge');
                    if (statusBadge) {
                        statusBadge.className = 'badge bg-warning chunk-status-label';
                        statusBadge.setAttribute?.('data-status', 'generating');
                        statusBadge.innerText = typeof chunkStatusLabel === 'function' ? chunkStatusLabel('generating') : t('core.editor.status.generating', 'generating');
                    }

                    // Replace button with progress bar
                    const container = tr.querySelector('.d-flex');
                    const btn = container.querySelector('button');
                    if (btn) {
                        // Same indeterminate per-line bar as updateChunkRow's.
                         const progressBar = document.createElement('div');
                         progressBar.className = 'tp tp-dither tp-sm tp-indeterminate';
                         progressBar.style.width = '100px';
                         progressBar.innerHTML = `<span class="tp-label" role="status" aria-label="${escapeHtml(t('core.editor.generating-aria', 'Generating audio'))}">${escapeHtml(t('core.editor.generating', 'Generating…'))}</span>`;
                         container.replaceChild(progressBar, btn);
                    }
                }

                await API.post(`/api/chunks/${id}/generate?${context.query}`, {});
                window._pendingSingleChunkDeliveryRefresh = {book, token: context.bookToken};

                // Start polling with incremental updates (no full redraw)
                scheduleGenerationChunkPoll(book, selectionEpoch, 1000);
            } catch (e) {
                showActionError(t('core.editor.generate-failed', 'Failed to start generation'), e, t('core.editor.generate-recovery', 'Check the audio task status and the line audio before starting again. If refused, review the selected voice and TTS configuration.'), "error");
                loadChunks(true); // Revert UI with full redraw
            }
        };

        window.cancelRender = async (skipApi = false) => {
            isRenderingAll = false;
            window._stopEditorBatchPoll?.();
            window._stopEditorBatchPoll = null;
            document.getElementById('btn-batch-fast').style.display = 'inline-block';
            document.getElementById('btn-regen-all').style.display = 'inline-block';
            document.getElementById('btn-cancel-render').style.display = 'none';
            if (!skipApi) {
                // The batch poll has ended, but its worker may still be running.
                scheduleGenerationChunkPoll(currentBookFilename, window._bookSelectionEpoch);
                await cancelTask('/api/cancel_audio', { onSuccess: async () => {
                    const byId = new Map(cachedChunks.map(chunk => [String(chunk.id), chunk]));
                    document.querySelectorAll('#chunks-table-body tr.table-info').forEach(row => {
                        const chunk = byId.get(row.dataset.id);
                        if (chunk) { updateChunkRow(chunk); }
                        row.classList.remove('table-info');
                    });
                    await loadChunks(false);
                } });
            }
        };

        window.startRender = (regenerateAll = false, repairPreview = null) => {
            const mode = document.getElementById('tts-mode').value;
            if (mode === 'external') {
                return renderAll(regenerateAll, repairPreview);
            } else {
                return renderBatchFast(regenerateAll, repairPreview);
            }
        };

        // Shared by renderAll/renderBatchFast - identical except the endpoint
        // and how each one's response describes what it started (the two
        // endpoints return different fields, so that can't be a static
        // template). See FIXED.md F-065.
        async function _runBatchRender(endpoint, regenerateAll, { label, describeStart, repairPreview = null }) {
            const batchBook = currentBookFilename;
            const batchToken = chunkSnapshotBookToken;
            let rowsMarked = false;
            let dispatched = false;
            isRenderingAll = true;
            document.getElementById('btn-batch-fast').style.display = 'none';
            document.getElementById('btn-regen-all').style.display = 'none';
            document.getElementById('btn-cancel-render').style.display = 'inline-block';

            try {
                if (!batchToken || chunkSnapshotBook !== batchBook) { throw new Error(t('core.editor.reload-before-render', 'Reload the Editor before rendering.')); }
                const chunks = await ensureEditorRenderSnapshot();
                await refreshDeliveryReview();
                // A chapter selection without regenerate renders only its pending
                // lines (#1921); repair and Regenerate All replace what they select.
                const selectRows = rows => (repairPreview ? getEditorRepairSelection(rows, repairPreview) : rows)
                    .filter(c => regenerateAll || isChunkPendingRender(c));
                let toProcess = selectRows(chunks)
                    .filter(c => c.text && c.text.trim());

                if (toProcess.length === 0) {
                    showToast(t('core.editor.no-renderable', 'No non-empty chunks to render!'), 'warning');
                    cancelRender(true);
                    return false;
                }

                if (regenerateAll) {
                    const confirmBody = repairPreview
                        ? formatUiSafetyText('safety.core.editor.regenerate-selection', 'Regenerate these {count} selected lines? Existing audio for this selection will be replaced.', {count: toProcess.length})
                        : formatUiSafetyText('safety.core.editor.regenerate-all', 'Regenerate all {count} non-empty chunks? This will replace existing audio.', {count: toProcess.length});
                    if (!await showConfirm(confirmBody, {title: repairPreview ? t('safety.core.editor.regenerate-selection.title', 'Replace selected audio?') : t('safety.core.editor.regenerate-all.title', 'Replace all rendered audio?'), actionLabel: repairPreview ? t('core.editor.regenerate-selection', 'Regenerate selection') : t('core.editor.regenerate-all', 'Regenerate all'), danger: true})) {
                        cancelRender(true);
                        return false;
                    }
                    // Re-fetch after the user confirms - showConfirm only
                    // resolves on a click, so server-side chunk state can
                    // have changed in the meantime (e.g. another tab
                    // finished a chunk). Using the pre-confirm snapshot here
                    // could send indices for chunks that already moved on.
                    const freshChunks = await ensureEditorRenderSnapshot();
                    toProcess = selectRows(freshChunks).filter(c => c.text && c.text.trim());
                }

                if (batchBook !== currentBookFilename || batchToken !== chunkSnapshotBookToken) {
                    throw new Error(t('safety.core.editor.restart-render', 'Active book changed; restart rendering for the current book.'));
                }
                rowsMarked = true;
                // Mark all chunks as generating in UI
                const indices = toProcess.map(c => c.id);
                const selectedUids = new Map(toProcess.map(chunk => [chunk.id, chunk.uid]));
                for (const id of indices) {
                    const tr = document.querySelector(`tr[data-id="${id}"]`);
                    if (tr) {
                        tr.classList.add('table-info');
                        const badge = tr.querySelector('.badge');
                        if (badge) {
                            badge.className = 'badge bg-warning chunk-status-label';
                            badge.setAttribute?.('data-status', 'generating');
                            badge.innerText = typeof chunkStatusLabel === 'function' ? chunkStatusLabel('generating') : t('core.editor.status.generating', 'generating');
                        }
                    }
                }

                const response = await API.post(endpoint, {
                    indices, expected_book_token: batchToken,
                    expected_uids: toProcess.map(chunk => chunk.uid),
                    ...(repairPreview ? {expected_repair_revision: repairPreview.repair_revision} : {})
                });
                dispatched = true;
                console.log(`${label} started: ${describeStart(response)}`);
                // Cancel can arrive before the server admits the batch.
                if (!isRenderingAll) {
                    scheduleGenerationChunkPoll(batchBook, window._bookSelectionEpoch);
                    return dispatched;
                }

                // Poll for completion via the shared engine - gets the
                // staleness guard and bounded-retry-then-toast behavior every
                // other poller in this file already has, instead of a 9th
                // bespoke setInterval loop with console-only error handling.
                let stopPoll = null;
                const ownsPoll = () => isRenderingAll && window._stopEditorBatchPoll === stopPoll;
                stopPoll = _startPolling('render_batch', async () => {
                    try {
                        const audio = await API.get('/api/status/audio', {timeoutMs: 10000});
                        if (!ownsPoll()) { return; }
                        if (typeof audio.running !== 'boolean') { throw new Error(t('core.audio.status-unavailable', 'Audio task status is unavailable.')); }
                        const chunks = await ensureChunkRefresh(false, {timeoutMs: 10000});
                        if (!ownsPoll()) { return; }
                        // Each finished row would flash the review stale, then saved.
                        if (!audio.running) { window.refreshEditorReview?.({background: true}); }
                        return { audio, chunks };
                    } catch (error) {
                        if (!ownsPoll()) { return; }
                        invalidateEditorIntegrity();
                        window.markEditorReviewStale?.();
                        throw error;
                    }
                }, {
                    intervalMs: 2000,
                    doneCheck: updated => !isRenderingAll || (!updated.audio.running && !updated.audio.ownership_unconfirmed),
                    onDone: async (updated) => {
                        if (!isRenderingAll) { return; }
                        document.querySelectorAll('tr').forEach(r => r.classList.remove('table-info'));
                        cancelRender(true);
                        finishRenderDeliveryRefresh();

                        if (batchBook !== currentBookFilename || batchToken !== chunkSnapshotBookToken) {
                            showToast(t('safety.core.editor.previous-book', 'Render finished for a previous book. Open that book to check its audio.'), 'warning');
                            return;
                        }
                        const selected = updated.chunks.filter(chunk => indices.includes(chunk.id)
                            && selectedUids.get(chunk.id) === chunk.uid);
                        const outcome = getBatchOutcome(selected, indices.length);
                        const message = outcome.complete
                            ? t('core.editor.batch.complete', 'Batch complete: {completed} succeeded, {failed} failed, {cancelled} cancelled, {unfinished} unfinished', {completed: outcome.completed, failed: outcome.failed, cancelled: outcome.cancelled, unfinished: outcome.unfinished})
                            : t('core.editor.batch.incomplete', 'Batch incomplete: {completed} succeeded, {failed} failed, {cancelled} cancelled, {unfinished} unfinished', {completed: outcome.completed, failed: outcome.failed, cancelled: outcome.cancelled, unfinished: outcome.unfinished});
                        showToast(message, outcome.complete ? 'success' : 'warning');
                        if (outcome.completed > 0) {
                            runDriftCheck(selected.filter(chunk => chunk.status === 'done').map(chunk => chunk.id));
                        }
                        if (typeof window.refreshEditorChapterMap === 'function') { window.refreshEditorChapterMap(); }
                    },
                });
                window._stopEditorBatchPoll = stopPoll;
                return dispatched;

            } catch (e) {
                console.error(`${label} error:`, e);
                showActionError(t('core.editor.batch-failed', 'Error during batch rendering'), e, t('core.editor.batch-recovery', 'Check the audio task status and refreshed chunks before starting another render; some audio may already have been generated.'), "error");
                cancelRender(true);
                if (rowsMarked) { await loadChunks(true); }
                return false;
            }
        }

        function isChunkPendingRender(chunk) {
            return chunk.status !== 'done' && !!chunk.text?.trim();
        }

        window.renderAll = (regenerateAll = false, repairPreview = null) => _runBatchRender('/api/generate_batch', regenerateAll, {
            label: 'Batch generation', repairPreview,
            describeStart: r => `${r.total_chunks} chunks with ${r.workers} workers`
        });

        window.renderBatchFast = (regenerateAll = false, repairPreview = null) => _runBatchRender('/api/generate_batch_fast', regenerateAll, {
            label: 'Fast batch', repairPreview,
            describeStart: r => `${r.total_chunks} chunks (batch_size=${r.batch_size}, seed=${r.batch_seed})`
        });

        document.getElementById('btn-merge').addEventListener('click', async () => {
             try {
                 const confirmation = await ensureMergeIntegrityApproval();
                 if (confirmation === null) { return; }
                 window.resetExportMasteringView?.(); window.resetExportQualityView?.();
                 await API.post('/api/merge', { integrity_confirmation: confirmation,
                     ...(window.getExportMasteringOptions?.() ? {mastering: window.getExportMasteringOptions()} : {}),
                     ...(window.getExportQualityOptions?.() ? {export_quality: window.getExportQualityOptions()} : {}) });
                 // Switch to Result tab and poll
                 document.querySelector('[data-tab="audio"]').click();
                 const cancelBtn = document.getElementById('btn-cancel-merge');
                 cancelBtn.style.display = '';
                 pollLogs('audio', 'audio-logs', () => { cancelBtn.style.display = 'none'; window.resetExportMasteringView?.(); window.resetExportQualityView?.(); });
             } catch (e) {
                 showActionError(t('core.audio.merge-failed', 'Merge failed'), e, t('core.audio.merge-recovery', 'Check the audio task status and Result output before merging again. Review any source-match refusal below.'), "error");
             }
        });
        document.getElementById('btn-cancel-merge').addEventListener('click', async () => {
            await cancelTask('/api/cancel_audio');
        });


        // --- Audacity Export ---
        function isExportComplete(status) {
            return status.result?.status === 'done' && typeof status.result.message === 'string';
        }

        function pollExport(taskName) {
            const exports = {
                audacity_export: { statusId: 'audacity-status', url: '/api/export_audacity', filename: 'audacity_export.zip' },
                m4b_export: { statusId: 'm4b-status', cancelId: 'm4b-cancel-btn', url: '/api/audiobook_m4b', filename: 'audiobook.m4b' },
                chapter_export: { statusId: 'chapter-status', cancelId: 'chapter-cancel-btn' },
            };
            const config = exports[taskName];
            if (!config) { throw new Error(t('core.export.unknown-task', 'Unknown export task')); }
            claimTaskStart(taskName);
            const generation = (exportStatusGenerations.get(taskName) || 0) + 1;
            exportStatusGenerations.set(taskName, generation);
            const statusEl = document.getElementById(config.statusId);
            const cancelBtn = config.cancelId ? document.getElementById(config.cancelId) : null;
            statusEl.textContent = t('core.export.in-progress', 'Exporting...');
            if (cancelBtn) { cancelBtn.style.display = ''; }
            _startPolling(taskName, () => API.get(`/api/status/${taskName}`, {timeoutMs: 10000}), {
                doneCheck: status => !status.running,
                onTick: status => {
                    const last = status.logs[status.logs.length - 1] || '';
                    if (cancelBtn && (last.startsWith('Writing') || last.startsWith('Encoding M4B:'))) { statusEl.textContent = last; }
                },
                onDone: status => {
                    releaseTaskStart(taskName);
                    window.resetExportQualityView?.();
                    if (taskName === 'm4b_export' || taskName === 'chapter_export') { window.resetExportMasteringView?.(); }
                    if (cancelBtn) { cancelBtn.style.display = 'none'; }
                    const result = status.result;
                    const message = typeof result?.message === 'string' ? result.message : t('core.export.result-unavailable', 'Export result unavailable. Check the logs before downloading.');
                    const complete = isExportComplete(status);
                    if (!complete) {
                        statusEl.innerHTML = `<span class="text-danger"><i class="fas fa-times me-1"></i>${escapeHtml(message)}</span>`;
                    } else if (taskName === 'chapter_export') {
                        statusEl.innerHTML = `<span class="text-success"><i class="fas fa-check me-1"></i>${escapeHtml(message)}</span>`;
                        loadChapterExports();
                    } else {
                        statusEl.innerHTML = `<span class="text-success"><i class="fas fa-check me-1"></i>${escapeHtml(t('core.export.done', 'Done!'))}</span>`;
                        const a = document.createElement('a');
                        a.href = `${config.url}?t=${Date.now()}`;
                        a.download = config.filename;
                        document.body.appendChild(a);
                        a.click();
                        document.body.removeChild(a);
                        setTimeout(() => {
                            if (exportStatusGenerations.get(taskName) === generation && !taskStartClaims.has(taskName)) {
                                statusEl.innerHTML = '';
                            }
                        }, 5000);
                    }
                },
            });
        }

        window.exportAudacity = async () => {
            if (!claimTaskStart('audacity_export')) { return; }
            const statusEl = document.getElementById('audacity-status');
            statusEl.innerHTML = `<span class="text-info"><i class="fas fa-spinner fa-spin me-1"></i>${escapeHtml(t('core.export.in-progress', 'Exporting...'))}</span>`;

            try {
                window.resetExportQualityView?.();
                await API.post('/api/export_audacity', {});

                pollExport('audacity_export');
            } catch (e) {
                releaseTaskStart('audacity_export');
                statusEl.innerHTML = `<span class="text-danger"><i class="fas fa-times me-1"></i>${escapeHtml(getActionErrorMessage(t('safety.core.export.audacity-unconfirmed', 'Audacity export start is unconfirmed'), e, t('safety.core.export.audacity-recovery', 'Check the export task status and output list before starting again. If the server refused the request, review the validation details below.')))}</span>`;
            }
        };

        // --- Chapter-by-chapter export ---
        const CHAPTER_PRESETS_KEY = 'alexandria.chapter-template-presets';
        function getLocalStorageValue(key, fallback = null) {
            try { return localStorage.getItem(key) ?? fallback; } catch (e) { return fallback; }
        }
        function setLocalStorageValue(key, value) {
            try { localStorage.setItem(key, value); return true; } catch (e) { return false; }
        }
        function getChapterTemplatePresets() {
            try {
                const parsed = JSON.parse(getLocalStorageValue(CHAPTER_PRESETS_KEY, '{}'));
                return parsed && typeof parsed === 'object' && !Array.isArray(parsed)
                    ? Object.assign(Object.create(null), parsed) : Object.create(null);
            } catch (e) { return Object.create(null); }
        }
        function renderChapterTemplatePresets() {
            const select = document.getElementById('chapter-template-preset');
            if (!select) { return; }
            const current = select.value;
            select.innerHTML = `<option value="">${escapeHtml(t('audio.chapters.saved-presets', 'Saved presets'))}</option>`;
            Object.keys(getChapterTemplatePresets()).sort().forEach(name => {
                const option = document.createElement('option');
                option.value = name;
                option.textContent = name;
                select.appendChild(option);
            });
            select.value = current;
        }
        window.loadChapterTemplatePreset = function loadChapterTemplatePreset(name) {
            if (!name) { return; }
            const preset = getChapterTemplatePresets()[name];
            if (preset) {
                document.getElementById('chapter-template').value = preset.template || '';
                document.getElementById('chapter-padding').value = String(preset.padding ?? 2);
                document.getElementById('chapter-selection').value = preset.selection || '';
            }
        };
        window.saveChapterTemplatePreset = async function saveChapterTemplatePreset() {
            const getSnapshot = () => JSON.stringify({presets: getChapterTemplatePresets(),
                template: document.getElementById('chapter-template').value,
                padding: document.getElementById('chapter-padding').value,
                selection: document.getElementById('chapter-selection').value});
            const snapshot = getSnapshot();
            const values = await showPresetEditor({title: t('core.export.preset.save-title', 'Save chapter filename preset'), includeDescription: false});
            if (!values) { return; }
            if (getSnapshot() !== snapshot) {
                showToast(t('safety.core.export.preset.changed', 'The chapter settings or presets changed. Review them before saving.'), 'warning');
                return;
            }
            const {name} = values;
            const presets = getChapterTemplatePresets();
            if (Object.hasOwn(presets, name.trim())) {
                if (!await showConfirm(formatUiSafetyText('safety.core.export.preset.replace', 'Replace chapter filename preset "{name}"? Its saved template, padding and chapter selection will be replaced.', {name: name.trim()}), {title: t('safety.core.export.preset.replace-title', 'Replace chapter filename preset?'), actionLabel: t('core.export.preset.replace-action', 'Replace preset'), danger: true})) { return; }
                if (getSnapshot() !== snapshot) {
                    showToast(t('safety.core.export.preset.changed', 'The chapter settings or presets changed. Review them before saving.'), 'warning');
                    return;
                }
            }
            presets[name.trim()] = {
                template: document.getElementById('chapter-template').value.trim(),
                padding: parseInt(document.getElementById('chapter-padding').value, 10),
                selection: document.getElementById('chapter-selection').value.trim(),
            };
            if (setLocalStorageValue(CHAPTER_PRESETS_KEY, JSON.stringify(presets))) {
                renderChapterTemplatePresets();
                document.getElementById('chapter-template-preset').value = name.trim();
                showToast(t('core.export.preset.saved', 'Chapter filename preset saved.'), 'success');
            } else { showToast(t('core.export.preset.save-failed', 'Could not save preset: browser storage is unavailable.'), 'error'); }
        };
        let chapterPresetDeletePending = false;
        window.deleteChapterTemplatePreset = async function deleteChapterTemplatePreset() {
            if (chapterPresetDeletePending) { return; }
            const select = document.getElementById('chapter-template-preset');
            const name = select?.value;
            if (!name) { return; }
            const presets = getChapterTemplatePresets();
            if (!Object.hasOwn(presets, name)) { return; }
            const snapshot = JSON.stringify(presets);
            chapterPresetDeletePending = true;
            try {
                if (!await showConfirm(formatUiSafetyText('safety.core.export.preset.delete', 'Delete chapter filename preset "{name}"? This cannot be undone unless you exported your presets.', {name}), {title: t('safety.core.export.preset.delete-title', 'Delete chapter filename preset?'), actionLabel: t('core.export.preset.delete-action', 'Delete preset'), danger: true})) { return; }
                if (select.value !== name || JSON.stringify(getChapterTemplatePresets()) !== snapshot) {
                    showToast(t('safety.core.export.preset.delete-changed', 'The presets changed. Review the current selection before deleting.'), 'warning');
                    return;
                }
                delete presets[name];
                if (setLocalStorageValue(CHAPTER_PRESETS_KEY, JSON.stringify(presets))) {
                    renderChapterTemplatePresets();
                    showToast(t('core.export.preset.deleted', 'Chapter filename preset deleted.'), 'success');
                } else { showToast(t('core.export.preset.delete-failed', 'Could not delete preset: browser storage is unavailable.'), 'error'); }
            } finally {
                chapterPresetDeletePending = false;
            }
        };
        window.exportChapterTemplatePresets = function exportChapterTemplatePresets() {
            const blob = new Blob([JSON.stringify(getChapterTemplatePresets(), null, 2)], {type: 'application/json'});
            const link = document.createElement('a');
            link.href = URL.createObjectURL(blob);
            link.download = 'alexandria-chapter-presets.json';
            link.click();
            URL.revokeObjectURL(link.href);
        };
        window.importChapterTemplatePresets = function importChapterTemplatePresets(input) {
            const file = input.files?.[0];
            input.value = '';
            if (!file) { return; }
            const request = {};
            window._chapterPresetImportRequest = request;
            const isCurrent = () => window._chapterPresetImportRequest === request;
            if (file.size > 1048576) { showToast(t('audio.presets.too-large', 'Could not import presets: file exceeds the 1 MiB limit.'), 'error'); return; }
            const reader = new FileReader();
            reader.onload = () => {
                if (!isCurrent()) { return; }
                try {
                    const imported = JSON.parse(reader.result);
                    if (!imported || typeof imported !== 'object' || Array.isArray(imported)) { throw new Error('expected an object'); }
                    const valid = Object.fromEntries(Object.entries(imported).filter(([name, preset]) =>
                        name.trim() && preset && typeof preset === 'object' && typeof preset.template === 'string'));
                    if (!Object.keys(valid).length) { throw new Error('no valid presets found'); }
                    const merged = {...getChapterTemplatePresets(), ...valid};
                    if (!setLocalStorageValue(CHAPTER_PRESETS_KEY, JSON.stringify(merged))) { throw new Error('browser storage is unavailable'); }
                    renderChapterTemplatePresets();
                    showToast(t('audio.presets.imported', 'Imported {count} chapter preset(s).', {count: Object.keys(valid).length}), 'success');
                } catch (e) { showActionError(t('audio.presets.import-failed', 'Could not import presets'), e, t('audio.presets.import-failed-recovery', 'Keep the preset file. Check that it contains valid chapter presets and that browser storage is available, then import again.'), "error"); }
            };
            reader.onerror = () => {
                if (isCurrent()) { showToast(t('audio.presets.unreadable', 'Could not import presets: file could not be read.'), 'error'); }
            };
            reader.readAsText(file);
        };
        renderChapterTemplatePresets();
        // One parser for every chapter-range box: Result-tab export and the
        // Editor's generate-by-chapter panel (#1921). Returns zero-based numbers.
        window.parseChapterSelection = parseChapterSelection;
        function parseChapterSelection(value) {
            const text = value || '';
            if (text.length > 65536) { throw new Error('Chapter selection exceeds the 65,536-character input limit.'); }
            if (!text.trim()) { return null; }
            const selected = new Set();
            let expanded = 0;
            for (const part of text.split(',')) {
                const token = part.trim();
                if (!token) { continue; }
                const [first, last = first] = token.split('-').map(Number);
                if (!/^\d+(?:\s*-\s*\d+)?$/.test(token) || first < 1 || last < first) {
                    throw new Error(t('editor.chapters.enter', 'Enter chapter numbers, for example 1-3, 5.'));
                }
                if (!Number.isSafeInteger(first) || !Number.isSafeInteger(last)) {
                    throw new Error('Chapter numbers must be safe whole numbers.');
                }
                const count = last - first + 1;
                if (count > 10000 - expanded) { throw new Error('Chapter selection exceeds the 10,000-entry expansion limit.'); }
                expanded += count;
                for (let n = first; n <= last; n += 1) { selected.add(n - 1); }
            }
            if (!selected.size) { throw new Error(t('editor.chapters.enter', 'Enter chapter numbers, for example 1-3, 5.')); }
            return Array.from(selected).sort((a, b) => a - b);
        }
        function chapterExportParams() {
            return {
                format: document.getElementById('chapter-format').value,
                per_chunk_chapters: document.getElementById('chapter-per-chunk').checked,
                template: document.getElementById('chapter-template').value.trim() || '{chapter_number} - {chapter_name}',
                padding: parseInt(document.getElementById('chapter-padding').value, 10),
                book_name: document.getElementById('chapter-book-name').value.trim(),
                series_name: document.getElementById('chapter-series-name').value.trim(),
                volume_number: document.getElementById('chapter-volume').value.trim(),
                chapters: parseChapterSelection(document.getElementById('chapter-selection').value),
                changed_only: document.getElementById('chapter-changed-only').checked,
                require_ready: document.getElementById('chapter-require-ready').checked,
                ...(window.getExportMasteringOptions?.() ? {mastering: window.getExportMasteringOptions()} : {}),
                ...(window.getExportQualityOptions?.() ? {export_quality: window.getExportQualityOptions()} : {})
            };
        }
        function renderChapterList(rows, exported) {
            const el = document.getElementById('chapter-list');
            document.getElementById('chapter-zip-link').style.display = exported && rows.some(r => r.exists) ? '' : 'none';
            if (!rows.length) { el.innerHTML = `<span class="text-muted">${escapeHtml(exported ? t('audio.chapters.none-exported', 'No exported chapter files found.') : t('audio.chapters.none-planned', 'No chapter files are currently planned. Export checks saved files before keeping them.'))}</span>`; return; }
            el.innerHTML = '<ol class="mb-0 ps-3">' + rows.map(r => {
                const name = escapeHtml(r.file);
                if (exported && r.exists) {
                    return `<li><a href="/api/chapter_exports/file/${encodeURIComponent(r.file)}" download="${name}">${name}</a> <span class="text-muted">${(r.bytes / 1048576).toFixed(1)} MB</span></li>`;
                }
                return `<li><span class="font-monospace">${name}</span></li>`;
            }).join('') + '</ol>';
        }
        async function loadChapterExports() {
            const request = ++chapterPreviewRequest;
            const book = currentBookFilename;
            try {
                const m = await API.get('/api/chapter_exports');
                if (request !== chapterPreviewRequest || book !== currentBookFilename) { return; }
                if (Array.isArray(m.chapters)) { renderChapterList(m.chapters, true); }
            } catch (e) { /* nothing exported yet */ }
        }
        async function getChapterExportPreview(params) {
            const q = new URLSearchParams({ format: params.format, per_chunk_chapters: params.per_chunk_chapters, template: params.template,
                padding: params.padding, book_name: params.book_name, series_name: params.series_name, volume_number: params.volume_number,
                changed_only: params.changed_only, require_ready: params.require_ready });
            if (params.mastering) { q.set('mastering', JSON.stringify(params.mastering)); }
            if (params.chapters !== null) {
                params.chapters.forEach(index => q.append('chapters', index));
            }
            return API.get('/api/export_chapters/preview?' + q.toString());
        }
        let chapterPreviewRequest = 0;
        document.getElementById('chapter-preview-btn').addEventListener('click', async () => {
            const request = ++chapterPreviewRequest;
            const book = currentBookFilename;
            try {
                const params = chapterExportParams();
                const result = await getChapterExportPreview(params);
                if (request !== chapterPreviewRequest || book !== currentBookFilename ||
                    JSON.stringify(params) !== JSON.stringify(chapterExportParams())) { return; }
                renderChapterList(result.chapters, false);
                document.getElementById('chapter-status').textContent = params.changed_only
                    ? t('audio.chapters.planned-changed-only', '{count} chapter(s) planned for export with Changed only enabled. Saved files are checked during export.', {count: result.chapters.length})
                    : t('audio.chapters.planned', '{count} chapter(s) planned for export. Saved files are checked during export.', {count: result.chapters.length});
            } catch (e) {
                if (request === chapterPreviewRequest && book === currentBookFilename) {
                    showActionError(t('audio.chapters.preview-failed', 'Preview failed'), e, t('audio.chapters.preview-failed-recovery', 'Review the chapter range and filename template, then preview the export again.'), "error");
                }
            }
        });
        document.getElementById('chapter-export-btn').addEventListener('click', async () => {
            if (!claimTaskStart('chapter_export')) { return; }
            chapterPreviewRequest += 1;
            const statusEl = document.getElementById('chapter-status');
            const cancelBtn = document.getElementById('chapter-cancel-btn');
            statusEl.innerHTML = `<span class="text-info"><i class="fas fa-spinner fa-spin me-1"></i>${escapeHtml(t('core.export.in-progress', 'Exporting...'))}</span>`;
            cancelBtn.style.display = '';
            try {
                const book = currentBookFilename;
                const params = chapterExportParams();
                await getChapterExportPreview(params);
                if (book !== currentBookFilename || JSON.stringify(params) !== JSON.stringify(chapterExportParams())) {
                    throw new Error(t('audio.chapters.export.settings-changed', 'The book or chapter settings changed. Preview the current selection before exporting.'));
                }
                statusEl.textContent = params.changed_only
                    ? t('audio.chapters.exporting-changed-only', 'Checking saved files and exporting selected chapters with Changed only enabled…')
                    : t('audio.chapters.exporting', 'Checking saved files and exporting selected chapters…');
                window.resetExportMasteringView?.(); window.resetExportQualityView?.();
                await API.post('/api/export_chapters', params);
                pollExport('chapter_export');
            } catch (e) {
                releaseTaskStart('chapter_export');
                cancelBtn.style.display = 'none';
                statusEl.innerHTML = `<span class="text-danger"><i class="fas fa-times me-1"></i>${escapeHtml(getActionErrorMessage(t('audio.chapters.export-unconfirmed', 'Chapter export start is unconfirmed'), e, t('safety.core.export.audacity-recovery', 'Check the export task status and output list before starting again. If the server refused the request, review the validation details below.')))}</span>`;
            }
        });
        document.getElementById('chapter-cancel-btn').addEventListener('click', async () => {
            await cancelTask('/api/export_chapters/cancel');
        });
        loadChapterExports();

        // Handle M4B cover image upload
        document.getElementById('m4b-cover-input').addEventListener('change', async (e) => {
            const file = e.target.files[0];
            const statusEl = document.getElementById('m4b-cover-status');
            if (!file) { return; }
            window.invalidateM4bPublicationCover?.();
            const formData = new FormData();
            formData.append('file', file);
            try {
                const resp = await fetch('/api/m4b_cover', { method: 'POST', body: formData });
                await API._handleError(resp);
                statusEl.textContent = t('audio.m4b.cover.uploaded', 'Uploaded');
                statusEl.className = 'small text-success';
            } catch (err) {
                console.error('Failed to upload M4B cover:', err);
                statusEl.textContent = describeApiError(err);
                statusEl.className = 'small text-danger';
            }
        });

        window.removeM4bCover = async () => {
            window.invalidateM4bPublicationCover?.();
            const statusEl = document.getElementById('m4b-cover-status');
            try {
                await API.del('/api/m4b_cover');
                document.getElementById('m4b-cover-input').value = '';
                statusEl.textContent = t('audio.m4b.cover.removed', 'Removed');
                statusEl.className = 'small text-muted';
            } catch (err) {
                console.error('Failed to remove M4B cover:', err);
                statusEl.textContent = describeApiError(err);
                statusEl.className = 'small text-danger';
            }
        };

        window.cancelM4B = () => cancelTask('/api/merge_m4b/cancel');

        window.exportM4B = async () => {
            if (!claimTaskStart('m4b_export')) { return; }
            const statusEl = document.getElementById('m4b-status');
            const perChunk = document.getElementById('m4b-per-chunk').checked;
            statusEl.innerHTML = `<span class="text-info"><i class="fas fa-spinner fa-spin me-1"></i>${escapeHtml(t('audio.m4b.exporting', 'Exporting M4B...'))}</span>`;

            try {
                const publication = await window.getM4bPublicationPayload?.() || {};
                window.resetExportMasteringView?.(); window.resetExportQualityView?.();
                await API.post('/api/merge_m4b', {
                    per_chunk_chapters: perChunk,
                    title: document.getElementById('m4b-title').value,
                    author: document.getElementById('m4b-author').value,
                    narrator: document.getElementById('m4b-narrator').value,
                    year: document.getElementById('m4b-year').value,
                    description: document.getElementById('m4b-description').value,
                    require_ready: document.getElementById('m4b-require-ready').checked,
                    ...publication,
                    ...(window.getExportMasteringOptions?.() ? {mastering: window.getExportMasteringOptions()} : {}),
                    ...(window.getExportQualityOptions?.() ? {export_quality: window.getExportQualityOptions()} : {})
                });

                pollExport('m4b_export');
            } catch (e) {
                releaseTaskStart('m4b_export');
                statusEl.innerHTML = `<span class="text-danger"><i class="fas fa-times me-1"></i>${escapeHtml(getActionErrorMessage(t('audio.m4b.export-unconfirmed', 'M4B export start is unconfirmed'), e, t('safety.core.export.audacity-recovery', 'Check the export task status and output list before starting again. If the server refused the request, review the validation details below.')))}</span>`;
            }
        };

        // --- Polling Logic ---
        // Shared polling engine: every hand-rolled status poller in this file
        // used to implement its own setInterval/setTimeout + try/catch with a
        // different, undocumented error policy (some retried forever
        // silently, some gave up on the first error, one showed a toast and
        // gave up). This is the ONE consistent policy: retry silently up to
        // MAX_SILENT_ERRORS times, then a visible-but-non-blocking warning
        // toast (polling keeps going either way - nothing here needs "give
        // up forever", since every poller's done-condition is server-driven).
        // Also generalizes pollLogs's stale-response generation-counter guard
        // to any poller. See FIXED.md F-053/058/072/073/079.
        const _pollGen = {};
        function syncScriptReservationControls(status) {
            const generate = document.getElementById('btn-gen-script');
            if (generate) { generate.disabled = !!(status.running || status.ownership_unconfirmed || scriptBatchPoller); }
            const display = status.running && !status.worker_pending ? 'inline-block' : 'none';
            for (const id of ['btn-pause-script', 'btn-cancel-script']) {
                const button = document.getElementById(id);
                if (button) { button.style.display = display; }
            }
            syncSnapshotButton(status);
        }

        function pollConfirmedScriptSuccessor(status, previousToken) {
            const claimId = isScriptStopped(status)
                ? status.worker_claim_id || status.task_claim_id : status.task_claim_id;
            const token = window.observeScriptRecoveryRun(claimId, true);
            const successor = window.getScriptAdmissionByToken(token);
            if (!successor || successor.token === previousToken || successor.claimId !== claimId
                || !isCurrentScriptRecoveryRun(successor.token)) {
                return false;
            }
            if (successor.state === 'provisional'
                && !confirmScriptRecoveryRun(successor.token, successor.source, false, claimId)) {
                return false;
            }
            successor.observedByPoll = true;
            successor.observedStartTime = status.start_time;
            pollScriptLogs('script', null, successor.token, status);
            return true;
        }

        function _startPolling(key, fetchFn, { intervalMs = 1000, doneCheck, onTick, onDone, immediate = true, pauseWhenHidden = false, displayLabel = null, scriptRunToken = typeof window !== 'undefined' ? (window._scriptRecoveryRunToken || 0) : 0 } = {}) {
            const myGen = (_pollGen[key] = (_pollGen[key] || 0) + 1);
            const isScriptPoll = key === 'logs:script' || key === 'reattach:script';
            let consecutiveErrors = 0;
            let pendingScriptClaim = null;
            const MAX_SILENT_ERRORS = 3;
            let pending = false;
            const tick = async () => {
                if (myGen !== _pollGen[key] || pending) { return; }
                if (pauseWhenHidden && document.hidden) {
                    setTimeout(tick, intervalMs);
                    return;
                }
                pending = true;
                let completed = false;
                try {
                    const data = await fetchFn();
                    if (myGen !== _pollGen[key]) { return; }
                    consecutiveErrors = 0;
                    let handler = 'onTick';
                    try {
                        const record = isScriptPoll && typeof window !== 'undefined'
                            ? window.getScriptAdmissionByToken?.(scriptRunToken) : null;
                        const restartBound = record?.restartClaimId && record.claimId === record.restartClaimId;
                        const liveClaim = data?.running && !data.ownership_unconfirmed && data.task_claim_id;
                        const terminalClaim = isScriptPoll && data?.worker_claim_id && isScriptStopped(data)
                            ? data.worker_claim_id : null;
                        const successorClaim = liveClaim || terminalClaim;
                        if (restartBound && record.state === 'delivered' && !isCurrentScriptRecoveryRun(scriptRunToken)) {
                            const current = window.getScriptAdmissionByToken(window._scriptRecoveryRunToken);
                            const replacement = current?.restartPredecessor === scriptRunToken;
                            if (!(current === record || (replacement && ['provisional', 'rejected'].includes(current.state)))
                                || record.epoch !== window._bookSelectionEpoch
                                || !scriptRecoverySelectionMatches(record.selection)) { return; }
                            // The stop arrived before this poll saw the successor. A pending
                            // replacement may own the claim when its ACK arrives. A verified
                            // terminal can notify now without taking over that replacement.
                            if (replacement && current.state === 'provisional') {
                                if (!data?.worker_pending && terminalClaim && terminalClaim !== record.claimId) {
                                    notifyScriptCompletion(data, terminalClaim);
                                }
                                setTimeout(tick, intervalMs);
                                return;
                            }
                            const workerClaim = terminalClaim || (data?.worker_claim_id === liveClaim && liveClaim);
                            if (!data?.worker_pending && workerClaim && workerClaim !== record.claimId
                                && pollConfirmedScriptSuccessor(data, scriptRunToken)) { return; }
                            if (data?.worker_pending || data?.running || data?.ownership_unconfirmed) {
                                if (data.worker_pending) {
                                    pendingScriptClaim = data.task_claim_id;
                                    syncScriptReservationControls(data);
                                }
                                setTimeout(tick, intervalMs);
                            } else if (pendingScriptClaim) {
                                syncScriptReservationControls(data);
                            }
                            return;
                        }
                        if (isScriptPoll && data?.worker_pending) {
                            if (scriptRunToken && !isCurrentScriptRecoveryRun(scriptRunToken)) { return; }
                            if (restartBound && data.task_claim_id !== record.claimId) {
                                record.restartContended = true;
                            }
                            pendingScriptClaim = data.task_claim_id;
                            syncScriptReservationControls(data);
                            setTimeout(tick, intervalMs);
                            return;
                        }
                        if (pendingScriptClaim) {
                            if (scriptRunToken && !isCurrentScriptRecoveryRun(scriptRunToken)) { return; }
                            const awaitedClaim = pendingScriptClaim;
                            pendingScriptClaim = null;
                            if (data?.running && !data.ownership_unconfirmed && data.task_claim_id
                                && (!record || (record.claimId && data.task_claim_id !== record.claimId))) {
                                if (!pollConfirmedScriptSuccessor(data, scriptRunToken)) {
                                    pendingScriptClaim = awaitedClaim;
                                    setTimeout(tick, intervalMs);
                                }
                                return;
                            }
                            syncScriptReservationControls(data);
                            if (isScriptStopped(data)) {
                                const endedClaim = data.worker_claim_id || data.task_claim_id;
                                if (endedClaim === awaitedClaim && record?.claimId !== endedClaim
                                    && pollConfirmedScriptSuccessor(data, scriptRunToken)) {
                                    return;
                                }
                                if (!record) { return; }
                                const startTime = restartBound ? record.restartStartTime : record.observedStartTime;
                                if (record.claimId && !isExpectedScriptStop(data, record.claimId, startTime)) {
                                    retireUnverifiedScriptStop(record);
                                    return;
                                }
                            }
                        }
                        if (record?.state === 'accepted' && record.claimId && successorClaim
                            && successorClaim !== record.claimId && isCurrentScriptRecoveryRun(record.token)) {
                            if (pollConfirmedScriptSuccessor(data, scriptRunToken)) { return; }
                            setTimeout(tick, intervalMs);
                            return;
                        }
                        if (restartBound || record?.observedByPoll) {
                            if (!isCurrentScriptRecoveryRun(record.token)) { return; }
                            const startTime = restartBound ? record.restartStartTime : record.observedStartTime;
                            const stopped = isScriptStopped(data);
                            if (stopped && (record.restartInvalidated
                                    || !isExpectedScriptStop(data, record.claimId, startTime))) {
                                retireUnverifiedScriptStop(record);
                                return;
                            }
                            if (data?.task_claim_id && data.task_claim_id !== record.claimId) {
                                if (data.running && !data.ownership_unconfirmed
                                    && pollConfirmedScriptSuccessor(data, scriptRunToken)) {
                                    return;
                                }
                                setTimeout(tick, intervalMs);
                                return;
                            }
                        }
                        if (record?.claimId && data?.running && data.task_claim_id === record.claimId
                            && !Number.isFinite(record.observedStartTime)) {
                            record.observedStartTime = data.start_time;
                        }
                        if (onTick) { await onTick(data); }
                        handler = 'doneCheck';
                        if (myGen !== _pollGen[key]) { return; }
                        if (!data?.ownership_unconfirmed && doneCheck(data)) {
                            completed = true;
                            handler = 'onDone';
                            if (isScriptPoll) {
                                if (typeof window !== 'undefined') { window.onScriptTaskTerminal?.(data, scriptRunToken); }
                            }
                            if (onDone) { await onDone(data); }
                        }
                    } catch (e) {
                        console.error(`Poll ${handler} error (${key}):`, e);
                    }
                } catch (e) {
                    consecutiveErrors++;
                    console.error(`Poll error (${key}):`, e);
                    // Re-toast every MAX_SILENT_ERRORS failures, not just the
                    // first time the threshold is crossed - a permanently
                    // broken endpoint would otherwise warn once and then go
                    // silent for the rest of the failure streak.
                    if (consecutiveErrors % MAX_SILENT_ERRORS === 0) {
                        const taskKey = key.replace(/^reattach:/, '');
                        const label = displayLabel || (typeof TASK_LABELS !== 'undefined' && TASK_LABELS[taskKey] ? getTaskLabel(taskKey) : t('core.task.fallback-label', 'Task'));
                        showToast(t('core.poll.reconnect-trouble', 'Having trouble reaching Alexandria for {task} status updates. It is still retrying and has not cancelled the run from this page. Save your work, check that Alexandria is still running, then reopen the page if this continues.', {task: label}), 'warning');
                    }
                } finally {
                    pending = false;
                }
                if (!completed && myGen === _pollGen[key]) { setTimeout(tick, intervalMs); }
            };
            if (immediate) { tick(); } else { setTimeout(tick, intervalMs); }
            // Callers that need to stop a poll before its own doneCheck fires
            // (e.g. a user-initiated cancel) can call the returned function -
            // it just bumps the generation counter, which the next tick (in
            // flight or scheduled) will see and exit on.
            return () => { _pollGen[key] = (_pollGen[key] || 0) + 1; };
        }

        // A run can pause ITSELF (retries exhausted with "pause and wait for me"
        // set), so the Pause/Resume button follows the server's `paused` flag
        // rather than only its own clicks.
        const PAUSE_BUTTON_FOR_TASK = { script: 'btn-pause-script', batch_script: 'btn-pause-batch-script',
                                        review: 'btn-pause-review', batch_review: 'btn-pause-batch-review',
                                        nicknames: 'btn-pause-nick', voicelab: 'btn-vl-pause' };
        const _autoPauseNotified = {};
        function syncPauseButton(taskName, status) {
            const btn = document.getElementById(PAUSE_BUTTON_FOR_TASK[taskName] || '');
            if (!btn) { return; }
            const showsResume = btn.classList.contains('btn-outline-success');
            if (status.paused && !showsResume) {
                btn.innerHTML = `<i class="fas fa-play me-1"></i>${escapeHtml(t('core.pause.resume', 'Resume'))}`;
                btn.classList.remove('btn-outline-warning');
                btn.classList.add('btn-outline-success');
                if (!_autoPauseNotified[taskName] && status.logs.some(l => l.includes('[AUTO-PAUSE]'))) {
                    _autoPauseNotified[taskName] = true;
                    showToast(t('core.task.paused-self', '{task} paused itself: retries ran out. Fix the provider, then press Resume.', {task: getTaskLabel(taskName)}), 'warning', 8000);
                    notifyJobDone(taskName, 'Paused: API retries ran out. Press Resume when the provider is back.', 'paused');
                }
            } else if (!status.paused && showsResume) {
                _resetPauseBtn(PAUSE_BUTTON_FOR_TASK[taskName]);
                _autoPauseNotified[taskName] = false;
            }
            if (!status.running) { _autoPauseNotified[taskName] = false; }
        }

        // What a run is waiting on, and for how long. A slow model can take
        // minutes per reply and the log window stops moving; the log's own
        // markers ("Step 2 (speakers): window 2/4", "Retrying... (attempt 3
        // of 4)") say what is in flight, and the clock since the log last
        // grew says how long. Client-side only (#588).
        // "Merging duplicate names:" is the speaker alias-merge stage's own
        // marker (core.SPEAKER_MERGE_MARKER, #2037): it runs after the last
        // review batch, so without it the row kept the finished count.
        const ACTIVITY_MARKER = /Step \d \([a-z]+\): |Retrying\.\.\.|Reviewing batch \d+\/\d+|Merging duplicate names: |Progress: \d+\/\d+/;
        const ACTIVITY_QUIET_MS = 10000;
        function getTaskOwnershipMessage(state) {
            const logs = Array.isArray(state.logs) ? state.logs.filter(line => typeof line === 'string') : [];
            const detail = logs.at(-1) || t('core.task.ownership-recovery', 'End the owned processes in Task Manager or restart the app. Locks release automatically after shutdown is confirmed.');
            return t('core.task.ownership-retained', 'Failed — still holding processes. {detail}', {detail});
        }
        function renderActivity(el, status, track) {
            if (!el) { return; }
            if (status.ownership_unconfirmed) {
                el.hidden = false;
                el.textContent = getTaskOwnershipMessage(status);
                return;
            }
            if (!status.running) { el.hidden = true; return; }
            const logs = status.logs || [];
            const now = Date.now();
            if (logs.length !== track.count) { track.count = logs.length; track.changedAt = now; }
            let marker = null, retry = null;
            for (let i = logs.length - 1; i >= 0 && !(marker && retry !== null); i--) {
                const line = logs[i];
                if (marker === null && ACTIVITY_MARKER.test(line) && !line.startsWith('Retrying')) { marker = line.trim(); }
                if (retry === null && line.startsWith('Retrying')) { retry = line.trim(); }
                if (marker !== null && line.startsWith('Step')) { break; }
            }
            const quietMs = now - (track.changedAt || now);
            const waitingForReply = !!status.manual_request;
            const paused = !!status.paused;
            const parts = [paused ? 'Paused (use Resume to continue)' : waitingForReply ? 'Waiting for your reply (manual reply panel at the top of the page)' : 'Working'];
            if (marker) { parts.push(marker); }
            if (retry && (!marker || logs.lastIndexOf(retry) > logs.lastIndexOf(marker))) { parts.push(retry); }
            if (!paused && !waitingForReply && status.eta && status.eta.eta_seconds != null) { parts.push(`about ${formatDuration(status.eta.eta_seconds)} left`); }
            if (!paused && !waitingForReply && quietMs >= ACTIVITY_QUIET_MS) { parts.push(`waiting on the model for ${formatDuration(quietMs / 1000)}`); }
            el.textContent = parts.join(' \u00b7 ');
            el.hidden = false;
        }

        // Every task that renders into the Script tab's log window gets the
        // activity line above it.
        // The Save-snapshot button follows the run, not the path that started
        // it (#612): Generate showed it, Resume failed run never did, and the
        // manual-recovery flow goes through Resume. One rule - visible while
        // the script task is running - applied on every status tick.
        function syncSnapshotButton(status) {
            const snap = document.getElementById('btn-snapshot-script');
            if (snap) { snap.style.display = status?.running && !status.ownership_unconfirmed && !status.worker_pending ? 'inline-block' : 'none'; }
        }

        function pollScriptLogs(taskName, onDone, scriptRunToken, initialStatus) {
            return pollLogs(taskName, 'script-logs', status => {
                if (taskName === 'script') {
                    syncSnapshotButton({ running: false });
                    clearScriptCancellation('script');
                }
                if (onDone) { onDone(status); }
            }, 'script-activity', scriptRunToken, initialStatus);
        }

        // Manual transport (#593): the run is waiting for the user to answer a
        // request. /api/status/<task> says which one (id + where the run is);
        // the full prompt is fetched only when the id changes.
        let _manualShown = null;
        let _manualTask = null;
        let _manualRequested = null;
        let _manualLoadWarningFor = null;
        let _manualReplyFor = null;
        let _manualReplySubmitting = null;
        let _manualReplySequence = 0;
        let _manualFeedbackToast = null;
        let _manualReplyAcknowledged = null;
        let _manualAcknowledgedText = null;
        function clearManualReplyFeedback() {
            if (_manualFeedbackToast) {
                bootstrap.Toast.getInstance(_manualFeedbackToast)?.dispose();
                _manualFeedbackToast.remove();
                _manualFeedbackToast = null;
            }
        }

        function showManualReplyToast(message, type, duration) {
            clearManualReplyFeedback();
            _manualFeedbackToast = showToast(message, type, duration);
        }

        function renderManualReplyHint(text) {
            document.getElementById('manual-llm-hint').textContent = text;
        }

        async function renderManualRequest(status, taskName) {
            const panel = document.getElementById('manual-llm-panel');
            if (!panel) { return; }
            const req = status.running ? status.manual_request : null;
            if (!req) {
                if (_manualTask !== taskName) { return; }
                _manualTask = null;
                _manualRequested = null;
                _manualShown = null;
                window._manualPending = null;
                ++_manualReplySequence;
                _manualReplySubmitting = null;
                clearManualReplyFeedback();
                renderManualReplyHint('');
                const reply = document.getElementById('manual-llm-reply');
                const retained = document.getElementById('manual-llm-retained-replies');
                panel.hidden = !reply.value.trim() && !retained.children.length;
                document.getElementById('manual-llm-submit').disabled = true;
                reply.disabled = false;
                document.getElementById('manual-llm-status').textContent = t('manual.no-longer-waiting', 'The pipeline is no longer waiting for this request. Any reply text is retained below; check the task activity before continuing.');
                return;
            }
            _manualTask = taskName;
            _manualRequested = req.id;
            if (_manualShown === req.id) { return; }
            let full;
            try { full = (await API.get('/api/manual_llm/pending')).pending; } catch (e) {
                if (_manualRequested === req.id && _manualTask === taskName && _manualLoadWarningFor !== req.id && _manualShown !== req.id) {
                    _manualLoadWarningFor = req.id;
                    document.getElementById('manual-llm-status').textContent = t('manual.load-failed', 'Could not load this model request. Automatic checks will continue; if it does not appear, check that Alexandria is still running.');
                }
                console.error('Failed to load manual model request:', e);
                return;
            }
            if (!full || full.id !== req.id || _manualRequested !== req.id ||
                _manualTask !== taskName || _manualShown === req.id) { return; }
            _manualShown = req.id;
            ++_manualReplySequence;
            _manualReplySubmitting = null;
            window._manualPending = full;
            document.getElementById('manual-llm-title').textContent = t('manual.title', 'request {sequence}', {sequence: full.sequence});
            renderManualReplyHint(full.stage_hint || '');
            document.getElementById('manual-llm-prompt').textContent = manualPromptText(full);
            const reply = document.getElementById('manual-llm-reply');
            if (reply.value.trim() && _manualReplyFor !== full.id && (_manualReplyAcknowledged !== _manualReplyFor || reply.value !== _manualAcknowledgedText)) {
                const retained = document.createElement('details');
                const title = document.createElement('summary');
                title.textContent = t('manual.retained-reply', 'Retained reply from an earlier request');
                const draft = document.createElement('textarea');
                draft.value = reply.value;
                draft.readOnly = true;
                draft.className = 'form-control form-control-sm';
                draft.setAttribute('aria-label', 'Retained earlier model reply');
                retained.append(title, draft);
                document.getElementById('manual-llm-retained-replies').appendChild(retained);
            }
            _manualReplyFor = full.id;
            _manualLoadWarningFor = null;
            reply.value = '';
            reply.disabled = false;
            document.getElementById('manual-llm-submit').disabled = false;
            panel.hidden = false;
            document.getElementById('manual-llm-status').textContent = t('manual.your-turn', 'Your turn: request {sequence}. Paste the model’s answer and submit it. Earlier unsent replies, if any, are retained below.', {sequence: full.sequence});
            const message = t('manual.needs-reply', 'The pipeline needs your reply to request {sequence}. Use the manual reply panel at the top of the page.', {sequence: full.sequence});
            showManualReplyToast(message, 'warning', 8000);
            notifyJobDone(taskName, message, 'needs your reply');
        }

        function manualPromptText(req) {
            return (req.messages || []).map(m => `${(m.role || '').toUpperCase()}:\n${m.content}`).join('\n\n');
        }

        async function copyManualPrompt() {
            const req = window._manualPending;
            if (!req) { return; }
            await copyToClipboard(manualPromptText(req), t('core.copy.subject-prompt', 'Prompt'));
        }

        async function submitManualReply() {
            const req = window._manualPending;
            const reply = document.getElementById('manual-llm-reply');
            const btn = document.getElementById('manual-llm-submit');
            if (_manualReplySubmitting) { return; }
            if (!req || req.id !== _manualRequested || _manualReplyFor !== req.id) {
                showManualReplyToast('This request is no longer waiting. Your reply is still here; check the task activity.', 'warning');
                return;
            }
            if (!reply.value.trim()) { showManualReplyToast('Paste the answer first.', 'warning'); return; }
            const submittedText = reply.value;
            const submission = ++_manualReplySequence;
            _manualReplySubmitting = req.id;
            btn.disabled = true;
            reply.disabled = true;
            try {
                await API.post('/api/manual_llm/response', { id: req.id, content: submittedText });
                if (submission !== _manualReplySequence || _manualRequested !== req.id || window._manualPending?.id !== req.id) { return; }
                _manualReplyAcknowledged = req.id;
                _manualAcknowledgedText = submittedText;
                renderManualReplyHint('');
                document.getElementById('manual-llm-status').textContent = t('manual.reply-sent-status', 'Reply to request {sequence} sent. The pipeline will validate it; wait for the next task update.', {sequence: req.sequence});
                showManualReplyToast(t('manual.reply-sent-toast', 'Reply to request {sequence} sent to the pipeline.', {sequence: req.sequence}), 'success');
            } catch (e) {
                console.error('Failed to submit manual model reply:', e);
                if (submission !== _manualReplySequence || _manualRequested !== req.id || window._manualPending?.id !== req.id) { return; }
                const message = t('manual.submit-unconfirmed', 'Could not confirm submission. Your text is still here. Check the task activity; if it is still waiting for this request, select Submit reply again.');
                document.getElementById('manual-llm-status').textContent = message;
                showManualReplyToast(message, 'error');
                btn.disabled = false;
                reply.disabled = false;
            } finally {
                if (submission === _manualReplySequence) { _manualReplySubmitting = null; }
            }
        }

        let finalAudioRequest = 0;
        async function loadFinalAudio() {
            const request = ++finalAudioRequest;
            const player = document.getElementById('audio-player-container');
            const empty = document.getElementById('audio-empty-state');
            try {
                const response = await fetch('/api/audiobook', { method: 'HEAD', cache: 'no-store' });
                if (request !== finalAudioRequest) { return; }
                if (!response.ok && response.status !== 404) {
                    throw new Error(`Audiobook check failed (${response.status})`);
                }
                player.style.display = response.ok ? 'block' : 'none';
                empty.style.display = response.ok ? 'none' : '';
                setUiMessage(empty, 'audio.final.empty-guidance', 'No final audiobook is loaded here yet. In Editor, choose Merge All to build the MP3.');
                const audio = document.getElementById('main-audio');
                const download = document.getElementById('download-link');
                if (response.ok) {
                    audio.src = `/api/audiobook?t=${Date.now()}`;
                    download.href = audio.src;
                } else {
                    audio.pause();
                    audio.removeAttribute('src');
                    download.removeAttribute('href');
                }
            } catch (error) {
                if (request !== finalAudioRequest) { return; }
                console.error('Failed to check final audiobook:', error);
                empty.style.display = '';
                setUiMessage(empty, 'audio.final.check-failed', 'Could not check the final audiobook. Check the connection and reopen Result to retry.');
            }
        }

        async function pollLogs(taskName, elementId, onDone, activityId, scriptRunToken = taskName === 'script' ? (window._scriptRecoveryRunToken || 0) : 0, initialStatus) {
            const el = document.getElementById(elementId);
            const activityEl = activityId ? document.getElementById(activityId) : null;
            const ownsScriptControls = () => !scriptRunToken || window._scriptRecoveryRunToken === scriptRunToken;
            const track = { count: -1, changedAt: Date.now() };
            const renderLogs = createTaskLogRenderer(el);
            const fetchStatus = () => {
                if (!initialStatus) {
                    return API.get(`/api/status/${taskName}`, {timeoutMs: 10000});
                }
                const status = initialStatus;
                initialStatus = null;
                return status;
            };
            _startPolling(`logs:${taskName}`, fetchStatus, {
                scriptRunToken,
                doneCheck: status => !status.running,
                onTick: status => {
                    if (!ownsScriptControls()) { return; }
                    if (taskName === 'script' && window._scriptRecoveryTerminalDelivered) { return; }
                    renderLogs(status);
                    syncPauseButton(taskName, status);
                    if (taskName === 'script') { syncSnapshotButton(status); }
                    renderActivity(activityEl, status, track);
                    if (activityId === 'script-activity') { renderScriptTabProgress(status, taskName); }
                    if (activityId) { renderManualRequest(status, taskName); }
                },
                onDone: status => {
                    if (!ownsScriptControls()) { return; }
                    if (activityEl) { activityEl.hidden = true; }
                    if (activityId === 'script-activity') { renderScriptTabProgress({ running: false }, taskName); }
                    if (activityId) { renderManualRequest({ running: false }, taskName); }
                    if (!scriptRunToken) {
                        notifyJobDone(taskName, '', 'finished', status);
                    }
                    if (['script', 'review', 'cast_list'].includes(taskName) && currentTabName === 'script') { window.refreshScriptIngestFacts?.(); }
                    if (onDone) { onDone(status); }
                    if (taskName === 'audio' && getTaskCompletionOutcome(status) === 'finished' && status.logs.some(l => l.includes("complete"))) {
                        loadFinalAudio();
                    }
                    // Refresh editor chunks when script generation or review completes
                    if ((taskName === 'script' || taskName === 'review') && status.logs.some(l => l.includes("completed successfully"))) {
                        // Clear cached chunks table so next load shows fresh data
                        const table = document.getElementById('chunks-table-body');
                        if (table) { window._chunkPlayerObserver?.disconnect(); table.replaceChildren(table.tHead); }
                        // If editor tab is visible, refresh immediately
                        if (document.getElementById('editor-tab').style.display !== 'none') {
                            loadChunks();
                        }
                    }
                }
            });
        }

        // --- Script tab progress (#2042) ---
        // The Script tab's own bar, next to its activity row. It reads the
        // fraction the server already embeds in the status payload (`eta`, the
        // same estimate /api/status/eta serves) - no extra request, no new
        // endpoint.
        //
        // Two cases have no fraction to draw and go indeterminate:
        //   * the task has not reported one yet (eta.fraction is null);
        //   * the speaker alias-merge stage, whose fraction is 1.0 (it runs
        //     after the last review batch) but whose single model call has no
        //     known length, so core._compute_eta withholds eta_seconds too
        //     (#2037, core.SPEAKER_MERGE_MARKER).
        //
        // Which stage that is comes from the server: core._compute_eta's own
        // tail scan puts the merge line into `eta.progress`. Deciding it here
        // from `status.logs` as well would be a second implementation of the
        // same call, and the two drift (Rule 15).
        const SCRIPT_MERGE_STAGE_MARKER = 'Merging duplicate names:';
        function isSpeakerMergeStage(eta) {
            return String((eta && eta.progress) || '').includes(SCRIPT_MERGE_STAGE_MARKER);
        }

        function renderScriptTabProgress(status, taskName) {
            const wrap = document.getElementById('script-progress');
            if (!wrap) { return; }
            const running = !!(status && status.running);
            wrap.hidden = !running;
            if (!running) { return; }
            const eta = status.eta || null;
            const indeterminate = isSpeakerMergeStage(eta)
                || !eta || !Number.isFinite(eta.fraction);
            renderTexturedProgress(document.getElementById('script-progress-bar'), {
                fraction: indeterminate ? null : eta.fraction,
                label: getTaskLabel(taskName),
                task: getTaskLabel(taskName),
                state: status.paused ? 'paused' : null,
            });
        }

        // Pause decorative pixel-art and indeterminate bar animations while the tab is hidden (#3998, #4000).
        function syncPageHiddenAnimationClass() {
            const root = typeof document !== 'undefined' ? document.documentElement : null;
            if (root && root.classList) {
                root.classList.toggle('pa-hidden', Boolean(document.hidden));
            }
        }
        if (typeof document !== 'undefined' && typeof document.addEventListener === 'function') {
            syncPageHiddenAnimationClass();
            document.addEventListener('visibilitychange', syncPageHiddenAnimationClass);
        }
