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

