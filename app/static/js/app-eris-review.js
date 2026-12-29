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

        async function startReview(startOver = false, contextual = false) {
            // Both modes start the same task. The poller owns the buttons after startup.
            if (startReview.pending || document.getElementById('btn-review-script').disabled
                || document.getElementById('btn-review-script-contextual').disabled) { return; }
            startReview.pending = true;
            let started = false;
            try {
                _disableReviewButtons(true);
                const restart = startOver ? await confirmReviewRestart() : {};
                if (!restart) { return; }
                const task = contextual ? t('core.remote.task.contextual-review', 'this contextual review')
                    : t('core.remote.task.review', 'this review');
                if (!(await confirmIfRemote(task, true))) { return; }
                const options = {dedupe_speakers: _isReviewDedupeChecked(), force_review: _isReviewForceChecked(), ...restart};
                if (contextual) {
                    const field = document.getElementById('review-context-window');
                    options.context_mode = getReviewContextMode();
                    options.window_size = applyReviewContextWindow(field, 1, getReviewContextValue(options.context_mode));
                }
                _showReviewControls(true);
                const result = await API.post(contextual ? '/api/review_script_contextual' : '/api/review_script', options);
                const estimateEl = contextual && document.getElementById('review-context-estimate');
                if (estimateEl) {
                    estimateEl.innerText = result.estimated_calls
                        ? t('script.review.estimate', 'Estimated LLM calls: ~{calls} for {entries} entries with batches of {size}.', {calls: result.estimated_calls, entries: result.total_entries, size: result.batch_size})
                        : t('script.review.contextual-started', 'Contextual review started.');
                }
                pollScriptLogs('review', _onReviewDone);
                started = true;
            } catch (e) {
                _onReviewDone({status: 'failed', logs: [describeApiError(e)]});
                if (contextual) {
                    showActionError(t('script.review.contextual-failed', 'Failed to start contextual review'), e, t('script.review.contextual-recovery', 'Check the review task state, context window and Test Connection in Setup before starting another review.'));
                } else {
                    showActionError(t('script.review.start-failed', 'Failed to start review'), e, t('script.review.start-recovery', 'Check the current review task state and Test Connection in Setup before starting another review.'));
                }
            } finally {
                startReview.pending = false;
                if (!started) { _disableReviewButtons(false); }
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
            return startReview(startOver, true);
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
            if (startBatchReview.pending) { return; }
            const names = Array.from(document.querySelectorAll('.review-batch-check:checked')).map(cb => cb.dataset.name);
            if (!names.length) { showToast(t('script.review.batch.select-one', 'Select at least one script to review.'), 'warning'); return; }
            const startBtn = document.getElementById('btn-review-batch-start');
            const wasDisabled = startBtn.disabled;
            const pauseBtn = document.getElementById('btn-pause-batch-review');
            const cancelBtn = document.getElementById('btn-cancel-batch-review');
            const statusMsg = document.getElementById('review-batch-status-msg');
            let started = false;
            startBatchReview.pending = true;
            try {
                startBtn.disabled = true;
                syncReviewRestartButtons();
                let restart;
                try {
                    restart = startOver ? await confirmReviewRestart() : {};
                    if (!restart || !(await confirmIfRemote(t('core.remote.task.batch-review', 'this batch review')))) { return; }
                } catch (error) {
                    showActionError(t('script.review.start-failed', 'Failed to start review'), error,
                        t('script.review.start-recovery', 'Check the current review task state and Test Connection in Setup before starting another review.'));
                    return;
                }
                reviewBatchSelected = names;
                const contextWindow = applyReviewContextWindow(document.getElementById('review-batch-context-window'), 0, 0, 'entries');
                pauseBtn.style.display = 'inline-block';
                cancelBtn.style.display = 'inline-block';
                _resetPauseBtn('btn-pause-batch-review');
                statusMsg.style.display = '';
                statusMsg.innerHTML = `<span class="text-info"><i class="fas fa-spinner fa-spin me-1"></i>${t('script.review.batch.starting', 'Starting batch review…')}</span>`;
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
                started = true;
            } catch (e) {
                refreshReviewRestart();
                pauseBtn.style.display = 'none';
                cancelBtn.style.display = 'none';
                statusMsg.innerHTML = `<span class="text-danger">${escapeHtml(getActionErrorMessage(t('script.review.batch.start-unconfirmed', 'Batch review start was not confirmed'), e, t('script.review.batch.start-recovery', 'Check the batch review task state, selected books and Test Connection in Setup before starting again.')))}</span>`;
            } finally {
                startBatchReview.pending = false;
                // Once started, the poller's onDone owns both start buttons.
                if (!started) {
                    startBtn.disabled = wasDisabled;
                    syncReviewRestartButtons();
                }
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

