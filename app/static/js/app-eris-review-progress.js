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

