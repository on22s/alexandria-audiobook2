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

