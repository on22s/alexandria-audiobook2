        // --- Persona Generation ---
        function toggleAdvancedPersonaOptions() {
            const advanced = document.getElementById('advanced-persona-toggle');
            const options = document.getElementById('advanced-persona-options');
            if (advanced && options) {
                options.style.display = advanced.checked ? 'flex' : 'none';
                document.getElementById('persona-parts').hidden = !advanced.checked;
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
            if (typeof loadPersonaSteps === 'function') { loadPersonaSteps(); }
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
            await startPersonaRun('all');
        }

        // 'all' is the button for the whole run. The other stages each run one
        // part of an advanced run, from what the part before it saved (#4307).
        async function startPersonaRun(stage) {
            if (!claimTaskStart('persona')) { return; }
            const isPart = stage !== 'all';
            let started = false;
            const statusSpan = document.getElementById('persona-status');
            const cancelButton = document.getElementById('btn-cancel-personas');
            const advancedToggle = document.getElementById('advanced-persona-toggle');
            const batchInput = document.getElementById('persona-batch-size');
            try {
                if (isPart && !(await savePersonaDescriptions())) { return; }
                // The voices of saved descriptions need no LLM, so they cost nothing on a remote one.
                if (stage !== 'voices' && !(await confirmIfRemote(t('core.remote.task.persona-generation', 'this persona generation'), true))) { return; }
                const advanced = isPart || !!(advancedToggle && advancedToggle.checked);
                const batchSize = Math.max(1, Math.min(parseInt(batchInput?.value || '40', 10) || 40, 200));
                const contextLines = getPersonaContextLines();
                const newOnly = voicesScopeIsNew();
                const isVoiceKept = stage === 'personas' || stage === 'descriptions';
                if (!newOnly && !(await (isVoiceKept ? confirmDescriptionLoss(stage) : keepCurrentVoicesIfAsked()))) { return; }
                if (isPart) { setPersonaPartsStatus(''); }
                statusSpan.innerHTML = `<i class="fas fa-spinner fa-spin me-1"></i>${escapeHtml(isPart ? t('voices.persona-parts.starting', 'Starting "{part}"...', {part: getPersonaPartName(stage)}) : advanced ? t('voice.persona.starting-advanced', 'Starting advanced...') : t('voice.persona.starting', 'Starting...'))}`;
                if (cancelButton) {
                    cancelButton.style.display = '';
                }
                await API.post('/api/generate_personas', { advanced, batch_size: batchSize, context_lines: contextLines, new_only: newOnly, ...(isPart ? { stage } : {}) });
                started = true;
                pollPersonaStatus();
            } catch (e) {
                showActionError(t('voice.persona.start-failed', 'Failed to start persona generation'), e, t('voice.persona.start-failed-recovery', 'Check the persona task status before starting again. For an LLM refusal, use Setup → Test Connection and review the selected model.'));
                // This stays beside the buttons after the toast is gone, because it can name the part to run first.
                if (isPart) { setPersonaPartsStatus(describeApiError(e)); }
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
            const isPart = status => !!status.stage && status.stage !== 'all';
            let isFirstTick = true;
            _startPolling('persona', () => API.get('/api/status/persona', {timeoutMs: 10000}), {
                intervalMs: 1500,
                doneCheck: status => !status.running,
                onTick: status => {
                    const advanced = !!(document.getElementById('advanced-persona-toggle')?.checked);
                    renderManualRequest(status, 'persona');
                    if (isFirstTick && isPart(status)) { openPersonaParts(); }
                    isFirstTick = false;
                    statusSpan.innerText = status.ownership_unconfirmed ? getTaskOwnershipMessage(status)
                        : status.running && isPart(status) ? t('voices.persona-parts.running', 'Running "{part}"...', {part: getPersonaPartName(status.stage)})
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
                    const partText = isPart(status) ? onPersonaPartDone(status, failed) : '';
                    const recoveryPanel = document.getElementById('persona-recovery-panel');
                    const recoveryStatus = document.getElementById('persona-recovery-status');
                    // Manual recovery pastes one persona of a full run. A failed part says what is missing.
                    if (failed && !partText) {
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
                    if (partText) { await loadPersonaSteps(); }
                    showToast(partText && refreshed ? partText : failed && !partText ? t('voices.persona.stopped-toast', 'Persona generation stopped; manual recovery is available.')
                        : refreshed ? t('voices.persona.ended-refreshed', 'Persona task ended. Voices refreshed.') : t('voices.persona.ended-refresh-needed', 'Persona task ended; the Voices refresh needs attention.'), failed || !refreshed ? 'warning' : 'success');
                    statusSpan.innerText = '';
                    if (cancelButton) {
                        cancelButton.style.display = 'none';
                    }
                }
            });
        }

