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
                window._voiceStateSuggestions = window._voiceStateSuggestions || Object.create(null);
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
                    window._voiceStateSuggestions = window._voiceStateSuggestions || Object.create(null);
                    window._voiceStateSuggestions[speaker] = {
                        timeline_revision: e.data.timeline_revision,
                        damaged: true,
                    };
                    message = t('voice.states.load-damaged-clearable', 'Saved voice changes for {speaker} are damaged. Clear them to reset voice changes (a backup copy is saved first), or restore voice_config.json.', {speaker});
                } else if (isDamaged && (e.messageValues?.character ?? speaker) === speaker) {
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
            const data = window._voiceStateSuggestions?.[speaker];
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

