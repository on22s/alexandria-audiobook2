        // --- Editor Tab: text integrity (issue #522 s7.4/7.5) ---
        let editorIntegrityView = 0;
        let editorIntegrityPending = null;
        let editorIntegrityChecked = null;
        let textDiffRequest = 0;

        function invalidateEditorIntegrity(message = 'Source check pending') {
            editorIntegrityView++;
            const badge = document.getElementById('editor-integrity-badge');
            if (badge) {
                if (message === 'Save edits before checking source') {
                    setUiMessage(badge, 'editor.integrity.save-first', 'Save edits before checking source');
                } else if (message === 'Edits awaiting save') {
                    setUiMessage(badge, 'editor.integrity.unsaved', 'Edits awaiting save');
                } else {
                    setUiMessage(badge, 'editor.integrity.pending', 'Source check pending');
                }
                badge.className = 'badge bg-secondary';
            }
        }

        function showFailedEditorIntegrity(badge) {
            const failed = getFailedChunkEdits();
            const first = failed[0];
            editorIntegrityView++;
            if (failed.length === 1) {
                setUiMessage(badge, 'editor.integrity.save-failed-one', 'Line {line} failed to save — {reason}',
                    () => ({line: first.line, reason: first.reason}));
            } else {
                setUiMessage(badge, 'editor.integrity.save-failed', '{count} line edits failed to save — {reason}',
                    () => ({count: failed.length, reason: first.reason}));
            }
            badge.className = 'badge bg-danger';
        }

        async function refreshEditorIntegrity({unchangedBatch = false, force = false} = {}) {
            const badge = document.getElementById('editor-integrity-badge');
            if (!badge) { return; }
            if (typeof getEditorFailedEditsSummary === 'function' && getEditorFailedEditsSummary()) {
                showFailedEditorIntegrity(badge);
                return;
            }
            if (isEditorEditPending()) {
                invalidateEditorIntegrity('Save edits before checking source');
                return;
            }
            // A changed or terminal batch must retire any older request, without
            // flashing the pending badge for audio-only changes.
            if (unchangedBatch && editorIntegrityChecked === editorIntegrityView) { return; }
            if (!force && editorIntegrityPending === editorIntegrityView) { return; }
            const view = ++editorIntegrityView;
            editorIntegrityPending = view;
            const edits = chunkEditsRevision;
            try {
                const report = await API.get('/api/editor/integrity', {timeoutMs: 10000});
                if (view !== editorIntegrityView || edits !== chunkEditsRevision) { return; }
                if (report.status === 'verified') {
                    setUiMessage(badge, 'editor.integrity.verified', 'Saved text matches source');
                    badge.className = 'badge bg-success';
                } else if (report.status === 'differences' && Array.isArray(report.hunks)) {
                    if (pluralForm(report.hunks.length) === 'one') {
                        setUiMessage(badge, 'editor.integrity.differences-one', '{count} word difference', {count: report.hunks.length});
                    } else {
                        setUiMessage(badge, 'editor.integrity.differences', '{count} word differences', {count: report.hunks.length});
                    }
                    badge.className = 'badge bg-warning text-dark';
                } else {
                    setUiMessage(badge, 'editor.integrity.unavailable', 'Source comparison unavailable');
                    badge.className = 'badge bg-secondary';
                    if (report.status !== 'unavailable') { return; }
                }
                editorIntegrityChecked = view;
            } catch (e) {
                if (view === editorIntegrityView) {
                    setUiMessage(badge, 'editor.integrity.unavailable', 'Source comparison unavailable');
                    badge.className = 'badge bg-secondary';
                }
            } finally {
                if (editorIntegrityPending === view) { editorIntegrityPending = null; }
            }
        }

        async function refreshRuntimeEstimate() {
            const label = document.getElementById('editor-runtime-estimate');
            if (!label) { return; }
            try {
                const estimate = await API.get('/api/audio/estimate');
                renderRuntimeEstimate(label, estimate);
            } catch (e) {
                label.removeAttribute('data-i18n');
                label.textContent = '';
            }
        }

        function formatRuntimeEstimate(estimate) {
            const node = document.createElement('span');
            renderRuntimeEstimate(node, estimate);
            return node.textContent;
        }

        function renderRuntimeEstimate(node, estimate) {
            if (estimate.basis === 'fallback') {
                setUiMessage(node, 'editor.estimate.rough', '≈ {total} (rough: fewer than 3 chunks rendered)', () => ({total: formatRuntimeDuration(estimate.total_seconds)}));
                return;
            }
            const sizeMb = Math.round(estimate.mp3_bytes / (1024 * 1024));
            const values = () => ({total: formatRuntimeDuration(estimate.total_seconds), range: `${formatRuntimeDuration(estimate.low_seconds)} – ${formatRuntimeDuration(estimate.high_seconds)}`, size: sizeMb, count: estimate.samples});
            if (pluralForm(estimate.samples) === 'one') {
                setUiMessage(node, 'editor.estimate.sample-one', '≈ {total} ({range}) · ≈ {size} MB MP3 · from {count} rendered chunk', values);
            } else {
                setUiMessage(node, 'editor.estimate.samples', '≈ {total} ({range}) · ≈ {size} MB MP3 · from {count} rendered chunks', values);
            }
        }

        function formatRuntimeDuration(seconds) {
            const totalMinutes = Math.max(0, Math.round((Number(seconds) || 0) / 60));
            const hours = Math.floor(totalMinutes / 60);
            const minutes = totalMinutes % 60;
            return t('editor.estimate.duration', '{hours} h {minutes} m', {hours, minutes});
        }

        async function ensureMergeIntegrityApproval(actionLabel) {
            await ensureEditorRenderSnapshot();
            const report = await API.get('/api/editor/integrity');
            if (!report || !['verified', 'differences', 'unavailable'].includes(report.status)
                    || typeof report.snapshot !== 'string' || !/^[0-9a-f]{64}$/.test(report.snapshot)
                    || !Array.isArray(report.hunks)) {
                throw new Error('Source comparison is unavailable; refresh and try again.');
            }
            renderTextDiff(report);
            const message = report.status === 'verified'
                ? (actionLabel || 'Merge all valid audio chunks into final audiobook?')
                : report.status === 'differences'
                    ? `${report.hunks.length} word differences are shown in Text integrity. Continue with this exact text? Cancel to fix them first.`
                    : `Source comparison unavailable: ${report.reason || 'No original source is on record.'} Continue without a verified source match?`;
            if (!await showConfirm(message, {title: 'Continue with this source text?', actionLabel: actionLabel ? `Continue: ${actionLabel}` : 'Continue with text', danger: false})) { return null; }
            return report.snapshot;
        }

        // R2: the read-along Result tab reuses this exact integrity flow
        // (same snapshot semantics, appropriate action wording).
        window.ensureReadalongIntegrityApproval = (actionLabel) => ensureMergeIntegrityApproval(actionLabel);

        async function openTextDiff() {
            const panel = document.getElementById('text-diff-panel');
            const summary = document.getElementById('text-diff-summary');
            if (!panel) {
                return;
            }
            const request = ++textDiffRequest;
            const book = currentBookFilename;
            const edits = chunkEditsRevision;
            const isCurrent = () => request === textDiffRequest
                && book === currentBookFilename && edits === chunkEditsRevision;
            if (panel.style.display !== 'none') {
                panel.style.display = 'none';
                return;
            }
            summary.textContent = t('editor.integrity.comparing', 'Comparing…');
            try {
                const diff = await API.get('/api/editor/integrity');
                if (!isCurrent()) { return; }
                renderTextDiff(diff);
            } catch (e) {
                if (!isCurrent()) { return; }
                summary.textContent = '';
                showActionError(t('editor.integrity.failed', 'Text integrity unavailable'), e, t('editor.integrity.failed-recovery', 'Refresh the Editor and run Text integrity again. A failed check does not establish that the source matches.'), "error");
            }
        }

        function renderTextDiff(diff) {
            const panel = document.getElementById('text-diff-panel');
            const summary = document.getElementById('text-diff-summary');
            if (diff.status === 'unavailable') {
                summary.textContent = t('editor.integrity.unavailable', 'Source comparison unavailable');
                panel.style.display = '';
                panel.textContent = diff.reason || t('editor.integrity.no-source', 'No original source is on record.');
                textDiffRequest++;
                return;
            }
            const totals = diff.totals || {};
            const hunks = diff.hunks || [];
            const diffValues = {script: totals.script_words, source: totals.source_words, deleted: totals.deleted,
                inserted: totals.inserted, replaced: totals.replaced, count: hunks.length};
            summary.textContent = pluralForm(hunks.length) === 'one'
                ? t('editor.integrity.summary-one', '{script} script words vs {source} source · {deleted} dropped, {inserted} added, {replaced} changed · {count} place', diffValues)
                : t('editor.integrity.summary', '{script} script words vs {source} source · {deleted} dropped, {inserted} added, {replaced} changed · {count} places', diffValues);
            const kindClass = { delete: 'table-danger', insert: 'table-success', replace: 'table-warning' };
            const preparationNote = typeof diff.preparation_note === 'string' && diff.preparation_note
                ? `<div class="small text-muted mt-2" data-preparation-note>${escapeHtml(diff.preparation_note)}</div>`
                : '';
            const rows = hunks.map(h => `
                <tr class="${kindClass[h.kind] || ''}">
                    <td class="text-nowrap small">${escapeHtml(h.kind)}<br><span class="text-muted">${escapeHtml(t('editor.integrity.chunk', 'chunk {number}', {number: String(h.chunk)}))}</span></td>
                    <td class="small"><span class="text-muted">${escapeHtml(h.source_before)}</span> <strong>${escapeHtml(h.source_words) || '∅'}</strong> <span class="text-muted">${escapeHtml(h.source_after)}</span></td>
                    <td class="small"><strong>${escapeHtml(h.script_words) || '∅'}</strong></td>
                    <td class="text-nowrap">${h.entry_index != null ? `<button class="btn btn-sm btn-link p-0" onclick="scrollToChunkRow(${Number(h.entry_index)})">${escapeHtml(t('editor.integrity.entry', 'entry {number}', {number: Number(h.entry_index) + 1}))}</button>` : ''}</td>
                </tr>`).join('');
            panel.style.display = '';
            panel.innerHTML = `
                <div class="card-body p-2">
                    ${hunks.length ? `
                    <div class="table-responsive" style="max-height: 40vh; overflow-y: auto;">
                        <table class="table table-sm mb-0">
                            <thead><tr><th>${escapeHtml(t('editor.integrity.col-kind', 'Kind'))}</th><th>${escapeHtml(t('editor.integrity.col-source', 'Source'))}</th><th>${escapeHtml(t('editor.integrity.col-script', 'Script'))}</th><th></th></tr></thead>
                            <tbody>${rows}</tbody>
                        </table>
                    </div>` : `<div class="small text-success mb-0">${escapeHtml(t('editor.integrity.all-present', 'Every source word is in the script, in order.'))}</div>`}
                    ${preparationNote}
                </div>`;
            textDiffRequest++;
        }

        function scrollToChunkRow(id) {
            const tr = document.querySelector(`tr[data-id="${id}"]`);
            if (!tr) {
                showToast(t('editor.integrity.entry-missing', 'Entry {number} is not in the table yet.', {number: id + 1}), 'warning');
                return;
            }
            if (tr.style.display === 'none') {
                const filter = document.getElementById('chk-drift-only');
                if (filter?.checked) {
                    filter.checked = false;
                    applyDriftFilter();
                    showToast(t('editor.integrity.entry-showing-all', 'Showing all chunks to reveal entry {number}.', {number: id + 1}), 'info');
                }
                if (tr.style.display === 'none') {
                    showToast(t('editor.integrity.entry-hidden', 'Entry {number} is hidden. Show all chunks, then try its link again.', {number: id + 1}), 'warning');
                    return;
                }
            }
            scrollEditorChunkRowIntoView(tr);
            tr.classList.add('table-info');
            setTimeout(() => { tr.classList.remove('table-info'); }, 2000);
        }

