        // --- Series Cast: reuse character voices across books ---
        window._voiceLibrary = { casts: [], shared: [], current_characters: [] };
        window._lineCounts = Object.create(null);
        window._selectedCast = window._selectedCast || '';
        // An element of the last view that a reload may replace: the member list, or a review or form whose own save worked.
        window._castReplaceableView = null;
        let castBulkScripts = [];   // saved-script list for the "apply to multiple books" picker
        let castStatusRevision = 0;
        let castMemberRemovalFailure = null;

        function setCastStatus(html, isError, keepCurrent = false) {
            castStatusRevision += 1;
            const el = document.getElementById('cast-status');
            // A new match or save clears an old error, which must not stand above the new view (#4719). A result stays.
            window._castStatusHasError = !!isError || (keepCurrent && window._castStatusHasError);
            if (el) { el.innerHTML = (keepCurrent && el.innerHTML ? el.innerHTML + ' ' : '') + (isError ? `<i class="fas fa-times text-danger me-1"></i>${html}` : html); }
        }

        function getCastDoneHtml(text) {
            return `<i class="fas fa-check text-success me-1"></i>${escapeHtml(text)}`;
        }

        // What to add to the result of a change that worked if only the reload after it failed (#4675, #4701).
        function getCastReloadError(error) {
            return [t('voice.reload_failed', 'Voice reload failed'), error, t('safety.voice.reload_recovery', 'Check the current book and saved voices before retrying. Review any unsaved edits shown in Voices.')];
        }

        function getCastReloadNote(error) {
            return getCastApplyWarningsHtml({warnings: [getActionErrorMessage(...getCastReloadError(error))]});
        }

        async function loadCastLibrary({deletedCast} = {}) {
            if (deletedCast) {
                // The delete is confirmed. Paint it before any read can fail or be superseded.
                window._voiceLibrary.casts = window._voiceLibrary.casts.filter(item => item.name !== deletedCast);
                renderCastLibrary({deleting: true});
            }
            const request = (window._castLibraryRequest || 0) + 1;
            window._castLibraryRequest = request;
            const book = currentBookFilename;
            const epoch = window._bookSelectionEpoch;
            const isCurrent = () => request === window._castLibraryRequest && book === currentBookFilename && epoch === window._bookSelectionEpoch;
            let lib;
            try { lib = await API.get('/api/voice_library'); }
            catch (error) { if (!deletedCast && !isCurrent()) { return; } throw error; }
            if (!isCurrent()) { return; }
            window._voiceLibrary = lib;
            window._lineCounts = Object.create(null);
            (lib.current_characters || []).forEach(c => { window._lineCounts[c.name] = c.line_count; });
            renderCastLibrary();
        }

        function renderCastLibrary({deleting = false} = {}) {
            // Populate the cast selector, preserving the current selection if still valid
            const sel = document.getElementById('cast-select');
            const castNames = (window._voiceLibrary.casts || []).map(c => c.name);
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
            document.getElementById('btn-cast-delete').disabled = deleting || !hasCast;
            // Any view that the user opened since stays, unless what it was built from changed (#4675).
            const voicesChanged = updateCastPanelVoices();
            if (window._castReplaceableView?.isConnected) {
                renderCastMembers();
            } else if (window._castPanelBasis !== getCastPanelBasis() || (voicesChanged && document.querySelector('.cast-apply-target'))) {
                if (isCastMatchOpen()) { renderStaleCastApply(); } else { renderCastMembers(); }
            }
        }

        // Tells if closing the panel loses a match that loads or a review of one (#4719). A review whose own save runs gets a toast instead (#4656).
        function isCastMatchOpen() {
            const context = window._castApplyContext;
            if (context?.view?.isConnected) { return context !== castApplyPending; }
            return !!document.querySelector?.('[data-cast-bulk-match]') && !castApplyBulkPending?.isConnected;
        }

        // The voices that a review of the selected cast offers. Only a review depends on them, and only on their keys and names.
        function getCastPanelVoices() {
            const cast = window._voiceLibrary.casts?.find(item => item.name === window._selectedCast);
            return JSON.stringify([window._voiceLibrary.shared, cast?.members].map(members => (members || []).map(member => [member.key, member.name])));
        }

        function updateCastPanelVoices() {
            const signature = getCastPanelVoices();
            if (signature === window._castPanelVoices?.signature) { return false; }
            // Each observed change invalidates pending matches, even if a later reload restores the same voices.
            window._castPanelVoices = {signature};
            return true;
        }

        // The cast, book and characters that the views in the cast panel are built from.
        function getCastPanelBasis() {
            return JSON.stringify([window._selectedCast, currentBookFilename, window._bookSelectionEpoch, window._voiceLibrary.current_characters]);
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
            if (window._castApplyContext) { window._castApplyContext.view = null; }
            window._castPanelBasis = getCastPanelBasis();
            updateCastPanelVoices();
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
            window._castReplaceableView = panel.firstElementChild;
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
                let note = '';
                try { await loadCastLibrary(); } catch (e) { note = getCastReloadNote(e); }
                setCastStatus(`<i class="fas fa-check text-success me-1"></i>${escapeHtml(t('voice.cast.created', 'Created cast "{name}"', {name}))}${note}`);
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
                    if (window._selectedCast === cast) {
                        window._selectedCast = '';
                        window._castApplyContext = null;
                    }
                    let note = '';
                    try { await loadCastLibrary({deletedCast: cast}); } catch (e) { note = getCastReloadNote(e); }
                    setCastStatus('<i class="fas fa-check text-success me-1"></i>' + escapeHtml(t('voice.cast.deleted', 'Cast deleted')) + note);
                });
                if (!window._selectedCast) {
                    // No replacement cast cleared the suggestions. The confirmation helper also restored the button.
                    clearVoiceSuggestions();
                    button.disabled = true;
                }
            } catch (e) { setCastStatus(escapeHtml(getActionErrorMessage(t('voice.cast.delete_failed', 'Cast deletion failed'), e, t('safety.voice.cast_delete_recovery', 'Refresh the cast library and check whether the cast was deleted before deleting again.'))), true); }
        }

        async function deleteCastMember(cast, key, button = null) {
            const startedAt = castStatusRevision;
            try {
                await applyConfirmedVoiceRemoval(button, formatUiSafetyText('safety.voice.cast_member_remove', 'Remove "{member}" from cast "{cast}"?', {member: key, cast}), async () => {
                    const prior = castMemberRemovalFailure;
                    if (prior?.cast === cast && prior.key === key && prior.revision === startedAt && castStatusRevision === startedAt) {
                        setCastStatus('');
                    }
                    await API.del(`/api/voice_library/casts/${encodeURIComponent(cast)}/members/${encodeURIComponent(key)}`);
                    // The new list shows the removal. Without that list, the status must tell it.
                    try { await loadCastLibrary(); } catch (e) {
                        const removed = t('speaker_review.source.missing', '{label}: {reason}', {label: key, reason: t('audio.m4b.cover.removed', 'Removed')});
                        setCastStatus(getCastDoneHtml(removed) + getCastReloadNote(e), false, true);
                    }
                });
            } catch (e) {
                setCastStatus(escapeHtml(getActionErrorMessage(t('voice.cast.member_remove_failed', 'Cast member removal failed'), e, t('safety.voice.cast_member_recovery', 'Refresh the selected cast and check whether the member was removed before trying again.'))), true);
                castMemberRemovalFailure = {cast, key, revision: castStatusRevision};
            }
        }

        // Save current-book characters into the selected cast
        function openCastSave() {
            if (!window._selectedCast) { return; }
            window._castApplyContext = null;
            const panel = document.getElementById('cast-panel');
            const chars = window._voiceLibrary.current_characters || [];
            if (!chars.length) {
                panel.innerHTML = '<div class="alert alert-warning small mb-0">' + escapeHtml(t('voice.cast.no-characters', 'No characters in the current book. Generate a script first.')) + '</div>';
                window._castReplaceableView = panel.firstElementChild;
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
                        <button id="btn-cast-save-submit" class="btn btn-sm btn-success" onclick="submitCastSave()"><i class="fas fa-floppy-disk me-1"></i>${escapeHtml(t('voice.cast.save-selected', 'Save selected'))}</button>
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

        let castSavePending = false;
        async function submitCastSave() {
            if (castSavePending) { return; }
            const checks = Array.from(document.querySelectorAll('.cast-save-check:checked'));
            const characters = checks.map(cb => cb.dataset.name);
            if (!characters.length) { setCastStatus(escapeHtml(t('voice.cast.select-one', 'Select at least one character.')), true); return; }
            // Narrators marked "this cast only" are saved as a series-specific (different) narrator
            const cast_specific = Array.from(document.querySelectorAll('.cast-save-scope'))
                .filter(s => s.value === 'cast' && characters.includes(s.dataset.name))
                .map(s => s.dataset.name);
            const button = document.getElementById('btn-cast-save-submit');
            const wasDisabled = button?.disabled;
            castSavePending = true;
            try {
                if (button) { button.disabled = true; }
                if (window._castStatusHasError) { setCastStatus(''); }
                const res = await API.post('/api/voice_library/save', { cast: window._selectedCast, characters, cast_specific });
                if (button?.isConnected) { window._castReplaceableView = button; }
                let note = '';
                try { await loadCastLibrary(); } catch (e) { note = getCastReloadNote(e); }
                const nc = res.saved.cast.length, ns = res.saved.shared.length;
                const skipped = characters.length - nc - ns;
                let msg = t('voice.cast.saved', 'Saved {count} to cast', {count: nc});
                if (ns) { msg += ns === 1 ? t('voice.cast.saved-shared.one', ', {count} shared', {count: ns}) : t('voice.cast.saved-shared.many', ', {count} shared', {count: ns}); }
                if (skipped > 0) { msg = joinUiSentences([msg, t('voice.cast.saved-skipped', '({count} skipped — not configured)', {count: skipped})]); }
                // The old error is gone, so an error here is newer, such as a match that this reload closed (#4719). Tell both.
                setCastStatus(getCastDoneHtml(msg) + note, false, window._castStatusHasError);
            } catch (e) {
                setCastStatus(escapeHtml(getActionErrorMessage(t('voice.cast.save_failed', 'Saving voices to the cast failed'), e, t('safety.voice.cast_save_recovery', 'Refresh the cast library and check the saved voices before saving them again.'))), true);
            } finally {
                castSavePending = false;
                if (button) { button.disabled = wasDisabled; }
            }
        }

        // Apply sends only the key. A cast member takes precedence over a shared voice with that key.
        function _getCastMatchPool(proposals = []) {
            const voices = new Map();
            for (const member of window._voiceLibrary.shared || []) { voices.set(member.key, {...member, source: 'shared'}); }
            for (const member of getSelectedCastObj()?.members || []) { voices.set(member.key, {...member, source: 'cast'}); }
            // Another tab may have added or removed the cast voice since the last library read (#4719).
            for (const {match} of proposals) {
                if (match) { voices.set(match.key, match); }
            }
            return [...voices.values()];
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
            const isSame = (voice, match) => voice.key === match.key && voice.source === match.source;
            const optionsFor = match => '<option value="">' + escapeHtml(t('voice.cast.skip', '— skip —')) + '</option>' + pool.map(m =>
                `<option value="${escapeHtml(m.key)}" ${match && isSame(m, match) ? 'selected' : ''}>${escapeHtml(m.name)} (${m.source})</option>`).join('');
            return proposals.map(p => {
                const m = p.match;
                const fuzzy = m && !m.exact;
                const badge = _castMatchBadge(m);
                return `<tr class="${fuzzy ? 'table-warning' : ''}">
                    <td><input type="checkbox" class="cast-apply-check" aria-label="${escapeHtml(t('voice.cast.apply-aria', 'Apply cast voice to {character}', {character: p.character}))}" data-char="${escapeHtml(p.character)}" ${m ? 'checked' : ''}></td>
                    <td class="small">${escapeHtml(p.character)} <span class="text-muted">(${p.line_count})</span></td>
                    <td>${badge}</td>
                    <td><select class="form-select form-select-sm cast-apply-target" aria-label="${escapeHtml(t('voice.cast.target-aria', 'Cast voice for {character}', {character: p.character}))}" data-char="${escapeHtml(p.character)}">${optionsFor(m)}</select></td>
                </tr>`;
            }).join('');
        }

        // Apply a cast to the current book (fuzzy match + confirm)
        async function openCastApply() {
            if (!window._selectedCast) { return; }
            const context = {cast: window._selectedCast, book: currentBookFilename,
                bookToken: _voiceSaveSnapshot?.book_token};
            const voices = window._castPanelVoices;
            if (window._castStatusHasError) { setCastStatus(''); }
            window._castApplyContext = context;
            const panel = document.getElementById('cast-panel');
            panel.innerHTML = '<div class="small text-muted"><i class="fas fa-spinner fa-spin me-1"></i>' + escapeHtml(t('voice.cast.matching', 'Matching characters...')) + '</div>';
            const spinner = panel.firstElementChild;
            context.view = spinner;
            let res, error;
            try {
                res = await API.post('/api/voice_library/match', { name: context.cast });
            } catch (e) { error = e; }
            if (panel.firstElementChild !== spinner) { return; }
            if (!isCastApplyContextCurrent(context)) {
                dismissStaleCastApplyView();
                return;
            }
            if (voices !== window._castPanelVoices) { renderStaleCastApply(); return; }
            if (error) { setCastStatus(escapeHtml(getActionErrorMessage(t('voice.cast.match_failed', 'Matching cast voices failed'), error, t('safety.voice.cast_match_recovery', 'Check the selected cast and current book, then reopen Apply cast.'))), true); renderCastMembers(); return; }

            context.matchTokens = {book_token: res.book_token, ...(res.library_token && {library_token: res.library_token})};
            const pool = res.choices ?? _getCastMatchPool(res.proposals);
            const anyMatch = res.proposals.some(p => p.match);
            const rows = _renderCastMatchRows(res.proposals, pool);

            panel.innerHTML = `
                <div class="border rounded p-2">
                    <div class="small fw-bold mb-1">${escapeHtml(t('voice.cast.apply-heading', 'Apply "{cast}" to this book', {cast: context.cast}))}</div>
                    <div class="alert alert-light border py-1 px-2 small mb-2"><i class="fas fa-info-circle me-1"></i>${escapeHtml(t('safety.voice.cast_apply_note', 'Review matches before applying.'))} <span class="badge bg-warning text-dark">~score</span> ${escapeHtml(t('safety.voice.cast_apply_note2', "rows are fuzzy guesses — confirm or change the target. Applying replaces those characters' voices. Their saved candidates are kept, and the voice each one has now joins them, unless it is a preset without a persona or any typed text."))}</div>
                    <div class="mb-2">${getCastApplyWarningsHtml(res)}</div>
                    ${anyMatch ? '' : '<div class="alert alert-warning small py-1 px-2">' + escapeHtml(t('voice.cast.no-matches', 'No matches found for this cast.')) + '</div>'}
                    <div class="table-responsive" style="max-height:300px;overflow-y:auto;">
                        <table class="table table-sm table-hover mb-0">
                            <thead class="table-light"><tr><th style="width:30px;"></th><th>${escapeHtml(t('voice.cast.col-character-lines', 'Character (lines)'))}</th><th>${escapeHtml(t('voice.cast.col-match', 'Match'))}</th><th>${escapeHtml(t('voice.cast.col-use', 'Use voice'))}</th></tr></thead>
                            <tbody>${rows}</tbody>
                        </table>
                    </div>
                    <div class="d-flex flex-wrap gap-2 mt-2">
                        <button id="btn-cast-apply-submit" class="btn btn-sm btn-success" onclick="submitCastApply()"><i class="fas fa-check me-1"></i>${escapeHtml(t('voice.cast.apply-selected', 'Apply selected'))}</button>
                        <button class="btn btn-sm btn-outline-secondary" onclick="renderCastMembers()">${escapeHtml(t('voice.cast.cancel', 'Cancel'))}</button>
                        <span id="cast-apply-wait" class="small text-muted align-self-center" role="status" hidden>${escapeHtml(t('core.task.still-running', '{task} is still running.', {task: t('voices.cast.apply', 'Apply cast')}))}</span>
                    </div>
                </div>`;
            context.view = panel.firstElementChild;
            renderCastApplyState();
        }

        function isCastApplyContextCurrent(context) {
            return !!context && window._castApplyContext === context
                && context.cast === window._selectedCast && context.book === currentBookFilename
                && context.bookToken === _voiceSaveSnapshot?.book_token;
        }

        function dismissStaleCastApplyView() {
            const context = window._castApplyContext;
            if (!context?.view?.isConnected || isCastApplyContextCurrent(context)) { return; }
            renderStaleCastApply();
        }

        function renderStaleCastApply() {
            setCastStatus(escapeHtml(t('safety.voice.cast_changed_apply', 'The cast or book changed. Reopen Apply cast before submitting these matches.')), true);
            renderCastMembers();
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

        function getCastApplyWarningsHtml(answer) {
            return getCastNotes(answer).map(warning =>
                `<div class="alert alert-warning py-1 px-2 small mt-1 mb-0">${escapeHtml(warning)}</div>`).join('');
        }

        // app-casting.js has the notes of a cast in every language (#3748).
        function getCastNotes(answer) {
            return window.CastingLibrary?.getCastNotes(answer) ?? (answer.warnings || []);
        }

        // The review whose save to the open book is running, or null. Only one runs at a time.
        let castApplyPending = null;

        // A review opened during an earlier save can't apply yet: turn its button off and say why (#4591).
        function renderCastApplyState() {
            const button = document.getElementById('btn-cast-apply-submit');
            const note = document.getElementById('cast-apply-wait');
            if (button) { button.disabled = !!castApplyPending; }
            if (note) { note.hidden = !castApplyPending || castApplyPending === window._castApplyContext; }
        }

        async function submitCastApply() {
            if (castApplyPending) { return; }
            const context = window._castApplyContext;
            if (!isCastApplyContextCurrent(context)) {
                setCastStatus(escapeHtml(t('safety.voice.cast_changed_apply', 'The cast or book changed. Reopen Apply cast before submitting these matches.')), true);
                return;
            }
            const mapping = _collectCastApplyMapping();
            if (!Object.keys(mapping).length) { setCastStatus(escapeHtml(t('voice.cast.nothing-selected', 'Nothing selected to apply.')), true); return; }
            const button = document.getElementById('btn-cast-apply-submit');
            const wasDisabled = button?.disabled;
            const isBookOpen = () => context.book === currentBookFilename;
            const hasLeftReview = () => !isCastApplyContextCurrent(context) || document.getElementById('btn-cast-apply-submit') !== button;
            const getHeading = summary => {
                const heading = t('voice.cast.bulk-result-heading', '{summary} — cast "{cast}"', {summary, cast: context.cast});
                return isBookOpen() || !context.book ? heading : t('speaker_review.source.missing', '{label}: {reason}', {label: context.book, reason: heading});
            };
            let saved = false, left = false;
            castApplyPending = context;
            try {
                renderCastApplyState();
                const res = await API.post('/api/voice_library/apply', { cast: context.cast, mapping, ...context.matchTokens });
                saved = true;
                left = hasLeftReview();
                const summary = res.count === 1 ? t('voice.cast.applied.one', 'Applied {count} voice', {count: res.count}) : t('voice.cast.applied.many', 'Applied {count} voices', {count: res.count});
                if (left) {
                    // Another view has the panel now, so a toast tells how this save ended (#4656).
                    const warnings = getCastNotes(res);
                    const type = res.count && !warnings.length ? 'success' : 'warning';
                    showToast([getHeading(summary), ...warnings].join('\n'), type, undefined, type !== 'success');
                    // Refresh the cards only: loadVoices() also redraws the panel, which would remove the newer view.
                    if (isBookOpen()) { await refreshVoiceMetadata(); }
                    return;
                }
                setCastStatus(`<i class="fas fa-check text-success me-1"></i>${escapeHtml(summary)}${getCastApplyWarningsHtml(res)}`);
                window._castReplaceableView = button;
                await loadVoices();  // re-render cards with the applied configs
            } catch (e) {
                if (saved) {
                    // The save worked and was told. Only the cards are out of date.
                    if (!left && isCastApplyContextCurrent(context)) {
                        setCastStatus(getCastReloadNote(e), false, true);
                    } else if (isBookOpen()) { showActionError(...getCastReloadError(e), 'warning'); }
                    return;
                }
                const action = t('voice.cast.apply_failed', 'Applying cast voices failed');
                const recovery = t('safety.voice.cast_apply_recovery', 'Reload Voices and review the current book assignments before applying again.');
                if (hasLeftReview()) { showActionError(getHeading(action), e, recovery); return; }
                setCastStatus(escapeHtml(getActionErrorMessage(action, e, recovery)), !isLocalVoiceLoadObsolete(e));
            } finally {
                castApplyPending = null;
                renderCastApplyState();
                if (button) { button.disabled = wasDisabled; }
            }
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
            const isBulkWork = (!submit || submit === castApplyBulkPending) && document.getElementById('cast-panel')?.querySelector('[data-cast-bulk-match]');
            // A single-book review whose own save runs leaves the panel too (#4656).
            const isSingleSave = castApplyPending && castApplyPending === window._castApplyContext && document.getElementById('btn-cast-apply-submit');
            if (isBulkWork || isSingleSave) { renderCastMembers(); }
        }

        // Render a saved-scripts checkbox picker into #cast-panel
        async function openCastApplyBulk() {
            if (!window._selectedCast) { return; }
            if (window._castStatusHasError) { setCastStatus(''); }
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
            if (window._castStatusHasError) { setCastStatus(''); }
            const checkCurrentReview = () => {
                // A reply can resume before the observer callback.
                dismissClosedCastBulkWork();
                return request === window._castBulkMatchRequest && cast === window._selectedCast
                    && document.getElementById('series-cast-card')?.open && panel === document.getElementById('cast-panel')
                    && !!panel.querySelector('[data-cast-bulk-match]');
            };
            panel.innerHTML = '<div data-cast-bulk-match class="small text-muted"><i class="fas fa-spinner fa-spin me-1"></i>' + escapeHtml(t('voice.cast.matching', 'Matching characters...')) + '</div>';
            const voices = window._castPanelVoices;
            let res, error;
            try {
                res = await API.post('/api/voice_library/match_bulk', { name: cast, script_names });
            } catch (e) { error = e; }
            if (!checkCurrentReview()) { return; }
            if (voices !== window._castPanelVoices) { renderStaleCastApply(); return; }
            if (error) {
                setCastStatus(escapeHtml(getActionErrorMessage(t('voice.cast.bulk_match_failed', 'Matching cast voices to saved books failed'), error, t('safety.voice.cast_bulk_match_recovery', 'Check the selected cast and saved books, then reopen the matching step.'))), true);
                renderCastMembers();
                return;
            }

            const pool = res.choices ?? _getCastMatchPool(res.proposals);
            const anyMatch = res.proposals.some(p => p.match);
            const rows = _renderCastMatchRows(res.proposals, pool);

            panel.innerHTML = `
                <div data-cast-bulk-match class="border rounded p-2">
                    <div class="small fw-bold mb-1">${escapeHtml(res.book_count === 1 ? t('voice.cast.bulk-match-heading.one', 'Apply "{cast}" to {count} selected book', {cast, count: res.book_count}) : t('voice.cast.bulk-match-heading.many', 'Apply "{cast}" to {count} selected books', {cast, count: res.book_count}))}</div>
                    <div class="alert alert-light border py-1 px-2 small mb-2"><i class="fas fa-info-circle me-1"></i>${escapeHtml(t('safety.voice.cast_bulk_note', 'Review matches before applying.'))} <span class="badge bg-warning text-dark">~score</span> ${escapeHtml(t('safety.voice.cast_bulk_note2', "rows are fuzzy guesses — confirm or change the target. Each book only receives entries for characters that appear in it. Applying replaces those characters' voices in that book's saved config. Their saved candidates are kept, and the voice each one has now joins them, unless it is a preset without a persona or any typed text."))}</div>
                    <div class="mb-2">${getCastApplyWarningsHtml(res)}</div>
                    ${anyMatch ? '' : '<div class="alert alert-warning small py-1 px-2">' + escapeHtml(t('voice.cast.no-matches', 'No matches found for this cast.')) + '</div>'}
                    <div class="table-responsive" style="max-height:300px;overflow-y:auto;">
                        <table class="table table-sm table-hover mb-0">
                            <thead class="table-light"><tr><th style="width:30px;"></th><th>${escapeHtml(t('voice.cast.col-character-total', 'Character (total lines)'))}</th><th>${escapeHtml(t('voice.cast.col-match', 'Match'))}</th><th>${escapeHtml(t('voice.cast.col-use', 'Use voice'))}</th></tr></thead>
                            <tbody>${rows}</tbody>
                        </table>
                    </div>
                    <div class="d-flex flex-wrap gap-2 mt-2">
                        <button class="btn btn-sm btn-success" id="btn-cast-apply-bulk-submit"><i class="fas fa-check me-1"></i>${escapeHtml(t('voice.cast.apply-selected', 'Apply selected'))}</button>
                        <button class="btn btn-sm btn-outline-secondary" onclick="renderCastMembers()">${escapeHtml(t('voice.cast.cancel', 'Cancel'))}</button>
                        <span id="cast-bulk-apply-wait" class="small text-muted align-self-center" role="status" hidden>${escapeHtml(t('core.task.still-running', '{task} is still running.', {task: t('voices.cast.apply-bulk', 'Apply to multiple books')}))}</span>
                    </div>
                </div>`;
            // The match skips a book that it can't read. Such a book stays out, even if it can be read again by now (#4227).
            const matched = script_names.filter(name => Object.hasOwn(res.book_tokens, name));
            document.getElementById('btn-cast-apply-bulk-submit').onclick = () => submitCastApplyBulk(matched, cast, checkCurrentReview, res);
            renderCastBulkApplyState();
        }

        // The Apply button whose save is running, or null. Only one bulk save runs at a time.
        let castApplyBulkPending = null;

        // A review opened during an earlier save can't apply yet: turn its button off and say why (#4226).
        function renderCastBulkApplyState() {
            const button = document.getElementById('btn-cast-apply-bulk-submit');
            const note = document.getElementById('cast-bulk-apply-wait');
            if (button) { button.disabled = !!castApplyBulkPending; }
            if (note) { note.hidden = !castApplyBulkPending || castApplyBulkPending === button; }
        }

        async function submitCastApplyBulk(script_names, cast, checkCurrentReview, match = {}) {
            if (castApplyBulkPending || !checkCurrentReview()) { return; }
            const mapping = _collectCastApplyMapping();
            if (!Object.keys(mapping).length) { setCastStatus(escapeHtml(t('voice.cast.nothing-selected', 'Nothing selected to apply.')), true); return; }
            const panel = document.getElementById('cast-panel');
            castApplyBulkPending = document.getElementById('btn-cast-apply-bulk-submit');
            renderCastBulkApplyState();
            const getHeading = summary => t('voice.cast.bulk-result-heading', '{summary} — cast "{cast}"', {summary, cast});
            const getRowError = row => row.message_key
                ? describeApiError({message: row.error, messageKey: row.message_key, messageValues: row.message_values})
                : row.error;
            try {
                const res = await API.post('/api/voice_library/apply_bulk', { cast, mapping, script_names: [...script_names], book_tokens: match.book_tokens });  // these also cover the library (#4744)
                const successful = res.results.filter(row => !row.error);
                const failed = res.results.length - successful.length;
                const failedText = failed ? t('voice.cast.bulk-summary-failed', '; {count} failed', {count: failed}) : '';
                const summary = successful.length
                    ? (successful.length === 1 ? t('voice.cast.bulk-summary-applied.one', 'Applied to {count} book{failed}', {count: successful.length, failed: failedText}) : t('voice.cast.bulk-summary-applied.many', 'Applied to {count} books{failed}', {count: successful.length, failed: failedText}))
                    : t('voice.cast.bulk-summary-none', 'No books updated{failed}', {failed: failedText});
                const isError = failed > 0 || successful.length === 0;
                if (!checkCurrentReview()) {
                    // Another view has the panel now, so a toast tells how this save ended (#4593).
                    const details = res.results.flatMap(r => [r.error && getRowError(r), ...getCastNotes(r)].filter(Boolean)
                        .map(reason => t('speaker_review.source.missing', '{label}: {reason}', {label: r.name, reason})));
                    const type = isError ? 'error' : details.length ? 'warning' : 'success';
                    showToast([getHeading(summary), ...details].join('\n'), type, undefined, type !== 'success');
                    return;
                }
                const total = successful.reduce((sum, r) => sum + r.count, 0);
                const rows = res.results.map(r => `
                    <li class="list-group-item d-flex justify-content-between align-items-center py-1 px-2 small">
                        <div>${escapeHtml(r.name)}${getCastApplyWarningsHtml(r)}</div>
                        <span class="${r.error ? 'text-danger' : 'text-muted'}">${r.error ? escapeHtml(getRowError(r)) : escapeHtml(t('voice.cast.bulk-row-applied', '{count} applied', {count: r.count}))}</span>
                    </li>`).join('');
                panel.innerHTML = `
                    <div class="border rounded p-2">
                        <div class="small fw-bold mb-1">${escapeHtml(getHeading(summary))}</div>
                        <div class="alert alert-light border py-1 px-2 small mb-2"><i class="fas fa-info-circle me-1"></i>${escapeHtml(total === 1 ? t('voice.cast.bulk-total.one', '{count} voice applied in total, across the selected saved books. Your currently loaded book\'s voice settings and audio are unchanged. To use a saved book\'s updated voices, load it from Saved Scripts; loading replaces the current script and chunks.', {count: total}) : t('voice.cast.bulk-total.many', '{count} voices applied in total, across the selected saved books. Your currently loaded book\'s voice settings and audio are unchanged. To use a saved book\'s updated voices, load it from Saved Scripts; loading replaces the current script and chunks.', {count: total}))}</div>
                        <ul class="list-group list-group-flush border rounded mb-2">${rows || '<li class="list-group-item small text-muted py-2 px-2">' + escapeHtml(t('voice.cast.bulk-no-books', 'No books updated.')) + '</li>'}</ul>
                        <div class="mb-2">${getCastApplyWarningsHtml(match)}</div>
                        <button class="btn btn-sm btn-outline-secondary" onclick="renderCastMembers()">${escapeHtml(t('voice.cast.done', 'Done'))}</button>
                    </div>`;
                setCastStatus(`${isError ? '' : '<i class="fas fa-check text-success me-1"></i>'}${escapeHtml(summary)}`, isError);
            } catch (e) {
                const action = t('voice.cast.bulk_failed', 'Applying cast to saved books failed');
                const recovery = t('safety.voice.cast_bulk_recovery', 'Review the selected saved books and their voice assignments before applying again; some books may already have been updated.');
                if (!checkCurrentReview()) { showActionError(getHeading(action), e, recovery); return; }
                setCastStatus(escapeHtml(getActionErrorMessage(action, e, recovery)), true);
            } finally {
                castApplyBulkPending = null;
                renderCastBulkApplyState();
            }
        }

