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
            const warningsEl = document.getElementById('script-batch-upload-warnings');
            if (warningsEl) {
                warningsEl.style.display = (isBatch && warningsEl.textContent) ? '' : 'none';
            }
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
            const batchWarningsEl = document.getElementById('script-batch-upload-warnings');
            if (batchWarningsEl) {
                batchWarningsEl.style.display = 'none';
                batchWarningsEl.textContent = '';
            }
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
            const uploadWarningsEl = document.getElementById('script-batch-upload-warnings');
            if (uploadWarningsEl) {
                uploadWarningsEl.style.display = 'none';
                uploadWarningsEl.textContent = '';
            }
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
                const uploadWarnings = [];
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
                    if (res && (res.readaloud_warning || res.control_character_warning || res.html_reader_warning)) {
                        const text = typeof getReadaloudWarning === 'function'
                            ? getReadaloudWarning(res)
                            : (res.readaloud_warning || '');
                        if (text) {
                            uploadWarnings.push({ index, name: item.file.name, text });
                        }
                    }
                    // Use stored_filename if provided (handles epub→txt), otherwise fall back
                    return {
                        filename: res.stored_filename || res.filename,
                        first_person_narrator: firstPersonNarrator,
                    };
                }));
                if (!ensureCurrentQueue()) { return; }
                uploadWarnings.sort((a, b) => a.index - b.index);
                const uploadWarningBlock = uploadWarnings.length
                    ? t('script.batch.upload-warnings-heading', 'Upload warnings:') + '\n'
                        + uploadWarnings.map((entry) => entry.name + ': ' + entry.text).join('\n')
                    : '';
                if (uploadWarningsEl && uploadWarningBlock) {
                    uploadWarningsEl.textContent = uploadWarningBlock;
                    uploadWarningsEl.style.display = '';
                }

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
                const oldCasts = preflight.books.filter(book => book.cast_from_older_reading).map(book => '\n' + book.filename + ': '
                    + t('script.cast_list.older-version', 'An older version of the app built this cast list. Newer versions fix mistakes, such as two characters in one row, misspelled names, mis-decoded names, or missing earlier-voice offers on older whole-book casts. You can keep this list or rebuild it.')).join('');
                const preflightHeading = preflight.book_count === 1
                    ? t('script.batch.preflight-heading.one', 'Batch preflight ({count} book):', {count: preflight.book_count})
                    : t('script.batch.preflight-heading.many', 'Batch preflight ({count} books):', {count: preflight.book_count});
                const approved = await showConfirm(
                    preflightHeading + '\n' +
                    t('script.batch.preflight-concurrency', 'Concurrency: {workers} (LM Studio loaded for {loaded})', {workers: preflight.workers, loaded: preflight.loaded_parallel}) + '\n' +
                    t('script.batch.preflight-context', 'Context per worker: {tokens} tokens', {tokens: preflight.per_slot_context.toLocaleString()}) + '\n' +
                    t('script.batch.preflight-largest', 'Largest predicted request: {tokens} tokens', {tokens: preflight.worst_request_tokens.toLocaleString()}) + '\n' +
                    t('script.batch.preflight-scripts', 'Writing systems detected: {systems}', {systems: scripts.join(', ') || t('script.batch.preflight-none', 'none')}) + fallback + (uploadWarningBlock && '\n\n' + uploadWarningBlock) + (oldCasts && '\n' + oldCasts) + '\n\n' +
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
