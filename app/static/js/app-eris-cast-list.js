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
        let castListRefreshAfterMutation = false;
        let castListEditorSha256 = null;
        let castListConflictSha256 = null;
        let castListOpenRequested = false;
        let castListForceReloadSnapshot = null;
        let castListRequestBook = null;

        function applyCastListMutationState(pending, message = '') {
            castListMutationPending = pending;
            const fields = document.getElementById('cast-list-fields');
            if (fields) { fields.disabled = pending; fields.ariaBusy = String(pending); }
            const status = document.getElementById('cast-list-editor-status');
            if (status) { status.textContent = message; }
            if (!pending && castListRefreshAfterMutation) {
                castListRefreshAfterMutation = false;
                refreshCastListAfterRoster();
            }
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
            castListRefreshAfterMutation = false;
            castListEditorSha256 = null;
            castListConflictSha256 = null;
            castListOpenRequested = false;
            castListForceReloadSnapshot = null;
            document.getElementById('cast-list-panel').innerHTML = '';
        }

        function isCastListEditorOpen() {
            return castListEditorSnapshot !== null && document.getElementById('cast-list-panel').style.display !== 'none';
        }

        function hasUnsavedCastListEdits() {
            return isCastListEditorOpen() && getCastListEditorSnapshot() !== castListEditorSnapshot;
        }

        function refreshCastListAfterRoster() {
            if (castListMutationPending) {
                // Read the saved cast after both the roster and cast writes finish.
                castListRefreshAfterMutation = true;
                return;
            }
            if (castListForceReloadSnapshot !== null) {
                if (castListForceReloadSnapshot === getCastListEditorSnapshot()) {
                    void readCastList(true, { force: true });
                    return;
                }
                castListForceReloadSnapshot = null;
                castListOpenRequested = false;
            }
            void loadCastList((isCastListEditorOpen() || castListOpenRequested) && !hasUnsavedCastListEdits());
        }

        async function ensureCastListEditsDiscardable() {
            if (typeof globalThis.ensureCharacterRosterEditsDiscardable === 'function' && !await globalThis.ensureCharacterRosterEditsDiscardable()) { return false; }
            if (castListMutationPending) {
                showToast(t('script.cast_list.pending-switch', 'Wait for the cast-list request to finish before switching books.'), 'warning');
                return false;
            }
            return ensureCastListDraftDiscardable();
        }

        async function ensureCastListDraftDiscardable(changedNotice = null) {
            if (!hasUnsavedCastListEdits()) { return true; }
            const snapshot = getCastListEditorSnapshot();
            const book = currentBookFilename;
            if (!await showConfirm(formatUiSafetyText('safety.script.cast_list.discard', 'Discard unsaved cast-list changes?'), {title: t('safety.script.cast_list.discard.title', 'Discard cast edits?'), actionLabel: t('safety.script.cast_list.discard.action', 'Discard edits'), danger: true})) { return false; }
            if (book !== currentBookFilename || snapshot !== getCastListEditorSnapshot()) {
                showToast(changedNotice || t('safety.script.cast_list.book_changed', 'The book or cast edits changed. Review them before switching books.'), 'warning');
                return false;
            }
            return true;
        }

        async function buildCastList() {
            const source = getLoadedScriptSourceFilename();
            if (!source) { showToast(t('script.cast_list.no-book', 'Select or upload a book before building its cast list.'), 'warning'); return; }
            if (!(await confirmIfRemote(t('core.remote.task.cast-list', 'this cast list (the complete book; incremental mode uses sequential requests with the accumulated roster and aliases)')))) { return; }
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

        /** An older version built this cast (#3778), or it has names that an older version misread (#4705). */
        function renderOldCastNotice(fromOlderReading) {
            const notice = document.querySelector('#cast-list-older-version');
            if (notice) { notice.hidden = !(notice.dataset.olderBuilder || fromOlderReading); }
        }

        let castListRebuildPending = false;

        // Only a click on the notice starts this (#3778). The server keeps the saved list until the new one is complete.
        async function rebuildCastList() {
            if (castListRebuildPending) { return; }
            const source = getLoadedScriptSourceFilename();
            if (!source) { showToast(t('script.cast_list.no-book', 'Select or upload a book before building its cast list.'), 'warning'); return; }
            const isBlocked = () => {
                if (document.querySelector('#btn-build-cast-list').disabled) {
                    showToast(t('script.cast_list.rebuild-running', 'A cast list is already being built. Wait until it is done, or press Cancel.'), 'warning');
                    return true;
                }
                if (castListMutationPending || hasUnsavedCastListEdits()) {
                    showToast(t('safety.script.cast_list.edits-kept', 'Your cast-list edits are still here. Save them before refreshing the editor.'), 'warning');
                    return true;
                }
                return false;
            };
            if (isBlocked()) { return; }
            castListRebuildPending = true;      // Two quick clicks would ask twice and build twice.
            try {
                if (!await showConfirm(formatUiSafetyText('safety.script.cast_list.rebuild', 'Rebuild this book’s cast list? The new list replaces the saved one, with all changes you made by hand. When you next generate the script, speaker names can change and finished lines can become pending. If the rebuild stops or fails, you keep the saved list.'), {title: t('safety.script.cast_list.rebuild.title', 'Rebuild cast list?'), actionLabel: t('safety.script.cast_list.rebuild.action', 'Rebuild'), danger: true})) { return; }
                if (source !== getLoadedScriptSourceFilename()) {
                    showToast(t('safety.script.cast_list.book_changed_build', 'The loaded book changed. Review it before building its cast list.'), 'warning');
                    return;
                }
                if (isBlocked()) { return; }
                await buildCastList();
            } finally {
                castListRebuildPending = false;
            }
        }

        function renderCastListStatus(result) {
            const status = document.getElementById('cast-list-status');
            const warnings = getCastIdentityCollisionWarnings(result && result.identity_collisions)
                .map(warning => `<div class="alert alert-warning py-1 px-2 small mt-1 mb-0">${escapeHtml(warning)}</div>`)
                .join('');
            if (result && result.cast) {
                const message = result.edited
                    ? t('script.cast_list.status-edited', "Generate will use this book's cast list ({count} people, edited).", {count: result.count})
                    : t('script.cast_list.status', "Generate will use this book's cast list ({count} people).", {count: result.count});
                status.innerHTML = `<span class="text-success"><i class="fas fa-check me-1"></i>${escapeHtml(message)}</span>
                    <div class="alert alert-info py-1 px-2 small mt-1 mb-0" id="cast-list-older-version"${result.built_by_older_version ? ' data-older-builder="true"' : ' hidden'}>${escapeHtml(t('script.cast_list.older-version', 'An older version of the app built this cast list. Newer versions fix mistakes, such as two characters in one row, misspelled names, mis-decoded names, or missing earlier-voice offers on older whole-book casts. You can keep this list or rebuild it.'))}
                        <button class="btn btn-sm btn-primary ms-1" type="button" onclick="rebuildCastList()"><i class="fas fa-redo me-1"></i>${escapeHtml(t('script.cast_list.rebuild', 'Rebuild cast list'))}</button></div>${warnings}`;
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
            const aliases = (entry.aliases || [])
                .map(alias => {
                    const text = String(alias ?? '').trim();
                    return (text.includes(',') || text.includes('"'))
                        ? '"' + text.replaceAll('"', '""') + '"'
                        : text;
                })
                .filter(Boolean)
                .join(', ');
            return `
                <div class="input-group input-group-sm mb-1 cast-list-row">
                    <input type="text" class="form-control cast-list-name" aria-label="${escapeHtml(t('script.cast_list.name-aria', 'Cast name'))}" placeholder="${escapeHtml(t('script.cast_list.name-placeholder', 'NAME or THE DESCRIPTION'))}" value="${escapeHtml(entry.name || '')}">
                    <input type="text" class="form-control cast-list-aliases" aria-label="${escapeHtml(t('script.cast_list.aliases-aria', 'Aliases for {name}', {name: entry.name || t('script.cast_list.new-member', 'new cast member')}))}" placeholder="${escapeHtml(t('script.cast_list.aliases-placeholder', 'other names, comma-separated; quote commas ("Smith, Jr.")'))}" value="${escapeHtml(aliases)}">
                    <button class="btn btn-outline-danger" type="button" aria-label="${escapeHtml(t('script.cast_list.remove-aria', 'Remove {name} from cast', {name: entry.name || t('script.cast_list.new-member-short', 'new member')}))}" onclick="this.closest('.cast-list-row').remove()"><i class="fas fa-times"></i></button>
                </div>`;
        }

        // The page passes null once its settings load. The user can click Edit before that: keep the click, and repeat it
        // if the book changed.
        async function loadCastList(show) {
            if (show === null && castListRequestBook === currentBookFilename) { return; }
            await readCastList(show ?? castListOpenRequested);
        }

        async function readCastList(show, { force = false } = {}) {
            const status = document.getElementById('cast-list-status');
            status.removeAttribute('data-i18n');
            const panel = document.getElementById('cast-list-panel');
            const editorSnapshot = getCastListEditorSnapshot();
            const hasDraft = !force && show && castListEditorSnapshot !== null && panel.style.display !== 'none'
                && editorSnapshot !== castListEditorSnapshot;
            if (show && (castListMutationPending || (hasDraft && castListLoaded))) {
                showToast(t('safety.script.cast_list.edits-kept', 'Your cast-list edits are still here. Save them before refreshing the editor.'), 'warning');
                return;
            }
            // After a failed read, Load can confirm the saved cast without replacing the draft.
            const refreshEditor = show && !hasDraft;
            if (refreshEditor) {
                castListOpenRequested = true;
                if (force) {
                    castListForceReloadSnapshot = editorSnapshot;
                }
            }
            const book = currentBookFilename;
            const request = ++castListRequest;
            castListRequestBook = book;
            castListLoaded = false;
            let result;
            try {
                result = await API.get('/api/cast_list');
            } catch (e) {
                if (request !== castListRequest || book !== currentBookFilename) { return; }
                if (refreshEditor) {
                    castListOpenRequested = false;
                    castListForceReloadSnapshot = null;
                }
                if (!book && !window._selectedUploadIdentity && editorSnapshot === '[]'
                        && e.status === 400 && e.messageKey === 'error.generation.no_input') {
                    setUiMessage(status, 'script.cast_list.empty', 'No book selected. Choose a source above to begin.');
                    return;
                }
                status.textContent = getActionErrorMessage(
                    t('script.cast_list.refresh-unconfirmed', 'Cast-list refresh was not confirmed'), e,
                    t('script.cast_list.refresh-recovery', 'Existing editor rows were kept. Retry loading this book’s cast list before relying on it for generation.'));
                if (show) { showActionError(t('script.cast_list.refresh-unconfirmed', 'Cast-list refresh was not confirmed'), e, t('script.cast_list.refresh-recovery-toast', 'Existing editor rows were kept. Retry loading the current book’s cast list.')); }
                return;
            }
            if (request !== castListRequest || book !== currentBookFilename) { return; }
            castListLoaded = true;
            renderCastListStatus(result);
            // The last check was about the list from before. A new language must not draw its notice again.
            if (typeof scriptIngestFacts !== 'undefined' && scriptIngestFacts) { scriptIngestFacts.cast.from_older_reading = false; }
            if (typeof refreshScriptIngestFacts === 'function' && currentTabName === 'script') { void refreshScriptIngestFacts(); }
            if (!refreshEditor) {
                return;
            }
            if (castListMutationPending || editorSnapshot !== getCastListEditorSnapshot()) {
                castListOpenRequested = false;
                castListForceReloadSnapshot = null;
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
                    <div id="cast-list-conflict" class="alert alert-warning py-2 px-2 small mt-2 mb-0" style="display:none;" role="alert">
                        <div>${escapeHtml(t('script.cast_list.conflict-body', 'The saved cast list changed since you loaded this editor. Reload the latest saved list, or overwrite it with your edits.'))}</div>
                        <div class="d-flex gap-2 mt-1">
                            <button id="btn-cast-list-conflict-reload" class="btn btn-sm btn-primary" type="button" onclick="reloadConflictingCastList()">${escapeHtml(t('script.cast_list.conflict-reload', 'Reload latest cast list'))}</button>
                            <button id="btn-cast-list-conflict-overwrite" class="btn btn-sm btn-outline-danger" type="button" onclick="overwriteConflictingCastList()">${escapeHtml(t('script.cast_list.conflict-overwrite', 'Overwrite saved cast list'))}</button>
                        </div>
                    </div>
                    <div id="cast-list-editor-status" class="small mt-1" role="status"></div>
                </fieldset>`;
            castListEditorSnapshot = getCastListEditorSnapshot();
            castListEditorSha256 = (result && typeof result.cast_sha256 === 'string')
                ? result.cast_sha256
                : (result && result.cast === null ? '' : null);
            castListConflictSha256 = null;
            castListOpenRequested = false;
            castListForceReloadSnapshot = null;
        }

        window.addCastListRow = () => {
            const rows = document.getElementById('cast-list-rows');
            const placeholder = rows.querySelector('.text-muted');
            if (placeholder) { placeholder.remove(); }
            rows.insertAdjacentHTML('beforeend', getCastListRowHtml({ name: '', aliases: [] }));
        };

        async function saveCastList() {
            return _saveCastList({ overwrite: false });
        }

        function parseCastListAliases(raw) {
            const text = String(raw || '');
            const aliases = [];
            let i = 0;
            while (i < text.length) {
                while (i < text.length && /\s/.test(text[i])) { i++; }
                if (i >= text.length) { break; }
                if (text[i] === ',') { i++; continue; }
                let alias = null;
                if (text[i] === '"') {
                    let j = i + 1;
                    let value = '';
                    let closed = false;
                    while (j < text.length) {
                        if (text[j] === '"') {
                            if (text[j + 1] === '"') {
                                value += '"';
                                j += 2;
                                continue;
                            }
                            closed = true;
                            j++;
                            break;
                        }
                        value += text[j];
                        j++;
                    }
                    if (closed) {
                        let k = j;
                        while (k < text.length && /\s/.test(text[k])) { k++; }
                        if (k === text.length || text[k] === ',') {
                            alias = value.trim();
                            i = k === text.length ? k : k + 1;
                        }
                    }
                }
                if (alias === null) {
                    const nextComma = text.indexOf(',', i);
                    if (nextComma === -1) {
                        alias = text.slice(i).trim();
                        i = text.length;
                    } else {
                        alias = text.slice(i, nextComma).trim();
                        i = nextComma + 1;
                    }
                }
                if (alias) { aliases.push(alias); }
            }
            return aliases;
        }

        function renderCastListConflictBanner(visible) {
            const banner = document.getElementById('cast-list-conflict');
            if (banner) { banner.style.display = visible ? 'block' : 'none'; }
        }

        window.reloadConflictingCastList = async () => {
            if (castListMutationPending || !await ensureCastListDraftDiscardable(
                t('safety.script.cast_list.reload.book_changed', 'The book or cast edits changed. Review them before reloading the cast list.')
            )) { return; }
            await readCastList(true, { force: true });
        };

        window.overwriteConflictingCastList = async () => {
            if (castListMutationPending) { return; }
            const book = currentBookFilename;
            const snapshot = getCastListEditorSnapshot();
            if (!await showConfirm(
                formatUiSafetyText('safety.script.cast_list.overwrite', 'Overwrite the newer saved cast list with your editor rows? Changes saved since you opened this editor, such as an approved character roster or edits in another tab, will be replaced.'),
                {
                    title: t('safety.script.cast_list.overwrite.title', 'Overwrite saved cast list?'),
                    actionLabel: t('safety.script.cast_list.overwrite.action', 'Overwrite cast list'),
                    danger: true,
                }
            )) { return; }
            if (book !== currentBookFilename || snapshot !== getCastListEditorSnapshot()) {
                showToast(t('safety.script.cast_list.overwrite.book_changed', 'The book or cast edits changed. Review them before overwriting the cast list.'), 'warning');
                return;
            }
            await _saveCastList({ overwrite: true });
        };

        async function _saveCastList({ overwrite = false } = {}) {
            if (castListMutationPending) { return; }
            if (!castListLoaded) {
                showToast(t('script.cast_list.reload-first', 'Reload the cast list before saving.'), 'error');
                return;
            }
            const cast = [];
            for (const row of document.querySelectorAll('#cast-list-rows .cast-list-row')) {
                const name = row.querySelector('.cast-list-name').value.trim();
                const aliases = parseCastListAliases(row.querySelector('.cast-list-aliases').value);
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
            const payload = { cast };
            // Without a digest from the server, an overwrite keeps the editor's own check.
            const expectedSha256 = (overwrite ? castListConflictSha256 : null) ?? castListEditorSha256;
            if (expectedSha256 !== null) { payload.expected_cast_sha256 = expectedSha256; }
            const book = currentBookFilename;
            const savedSnapshot = getCastListEditorSnapshot();
            try {
                applyCastListMutationState(true, t('script.cast_list.saving', 'Saving cast list…'));
                const res = await API.post('/api/cast_list', payload);
                if (book !== currentBookFilename) { return; }
                castListEditorSnapshot = savedSnapshot;
                if (res && typeof res.cast_sha256 === 'string') {
                    castListEditorSha256 = res.cast_sha256;
                }
                castListConflictSha256 = null;
                renderCastListConflictBanner(false);
                renderCastListStatus({ cast, count: res.count, edited: true,
                    identity_collisions: res.identity_collisions, built_by_older_version: res.built_by_older_version });
                if (typeof refreshScriptIngestFacts === 'function') {
                    dropScriptIngestCheck();        // It read the names from before the save.
                    void refreshScriptIngestFacts();
                }
                showToast(t('script.cast_list.saved', 'Saved {count} people. Generate will use them.', {count: res.count}), 'success');
            } catch (e) {
                if (book === currentBookFilename && e && e.status === 409 && /^error\.cast_list\.save_conflict$/.test(e.messageKey)) {
                    castListConflictSha256 = (e.data && typeof e.data.cast_sha256 === 'string')
                        ? e.data.cast_sha256
                        : (e.data && e.data.cast_sha256 === null ? '' : null);
                    renderCastListConflictBanner(true);
                    showToast(t('script.cast_list.conflict-toast', 'The saved cast list changed. Choose Reload or Overwrite in the cast editor.'), 'warning');
                } else {
                    showActionError(t('script.cast_list.save-unconfirmed', 'Cast-list save was not confirmed'), e, t('script.cast_list.save-recovery', 'Keep your edited rows and check the saved cast list before saving again.'));
                }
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
                castListEditorSnapshot = null;
                castListEditorSha256 = null;
                castListConflictSha256 = null;
                castListRefreshAfterMutation = false;
                castListOpenRequested = false;
                castListForceReloadSnapshot = null;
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
                        <button id="btn-save-character-aliases" class="btn btn-sm btn-success" type="button" onclick="saveCharacterAliases()"><i class="fas fa-save me-1"></i>${t('script.aliases.save', 'Save aliases')}</button>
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

        let characterAliasSavePending = false;
        async function saveCharacterAliases() {
            if (characterAliasSavePending) { return; }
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
            const button = document.getElementById('btn-save-character-aliases');
            const wasDisabled = button?.disabled;
            characterAliasSavePending = true;
            try {
                if (button) { button.disabled = true; }
                const res = await API.post('/api/character_aliases', map);
                showToast(res.count === 1
                    ? t('script.aliases.saved.one', 'Saved {count} alias. Run Review to apply.', {count: res.count})
                    : t('script.aliases.saved.many', 'Saved {count} aliases. Run Review to apply.', {count: res.count}), 'success');
            } catch (e) {
                showActionError(t('script.aliases.save-unconfirmed', 'Alias save was not confirmed'), e, t('script.aliases.save-recovery', 'Keep your edited rows and check the saved aliases before saving again.'));
            } finally {
                characterAliasSavePending = false;
                if (button) { button.disabled = wasDisabled; }
            }
        }

