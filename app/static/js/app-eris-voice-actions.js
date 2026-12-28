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
            const request = {bookToken: token};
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
            try {
                await saving;
                return;
            } catch (e) {
                if (!isLatest()) { return; }
                showActionError(t('voice.narrator.failed', 'Narrator strategy failed'), e, t('voice.narrator.failed-recovery', 'Reload Voices to check the saved narrator strategy before changing it again.'));
            } finally {
                if (window._narratorStrategySave === saving) { window._narratorStrategySave = null; }
            }
            // A refresh deferred the saved selection to this request. Read
            // it after releasing the slot, without flushing unsaved edits.
            if (request.refreshSkipped && isLatest() && !voiceSaveQueue.isDirty() && !window._voiceCollectError) {
                try {
                    await refreshVoiceMetadata({refreshNarrator: true});
                } catch (error) {
                    console.debug('Could not refresh the saved narrator strategy', error);
                }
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

