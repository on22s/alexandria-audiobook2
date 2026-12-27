        // --- Editor Tab ---
        function scrollEditorChunkRowIntoView(row) {
            // While a long smooth jump crosses unmeasured batches, their
            // heights can change enough to leave the target off screen.
            row.scrollIntoView({behavior: 'instant', block: 'center'});
        }

        let isPlayingSequence = false;
        let playbackSequenceEpoch = 0;
        let sequencePauseTimer = null;
        const SEQUENCE_READY_TIMEOUT_MS = 10000;
        // Keep one entry per recorded line in sequence order. Only nearby or
        // requested lines need the browser's native media controls.
        window._chunkPlayerObserver = typeof IntersectionObserver === 'undefined' ? null : createChunkPlayerObserver();

        function createChunkPlayerObserver() {
            // Replacing native controls during a fast scroll forces a style pass
            // on every frame. Keep only the last transition for each player.
            const pending = new Map();
            let timer;
            return new IntersectionObserver(entries => {
                for (const {target, isIntersecting} of entries) {
                    if ((isIntersecting && target.tagName === 'BUTTON')
                            || (!isIntersecting && target.tagName === 'AUDIO')) {
                        pending.set(target, isIntersecting);
                    } else {
                        pending.delete(target);
                    }
                }
                clearTimeout(timer);
                if (pending.size) { timer = setTimeout(updatePlayers, 120); }
            }, {rootMargin: '400px 0px'});

            function updatePlayers() {
                for (const [target, isIntersecting] of pending) {
                    if (!target.isConnected) { window._chunkPlayerObserver.unobserve(target); continue; }
                    if (document.activeElement === target) { continue; }
                    if (isIntersecting) {
                        ensureChunkAudio(target);
                    } else if (target.preload === 'none' && target.paused && !target.readyState) {
                        // Scrolling past a line must not accumulate unused players.
                        const button = target._chunkPlayButton;
                        button.dataset.src = target.getAttribute('src');
                        // The detached button missed any language changes.
                        applyUiCatalog(button);
                        window._chunkPlayerObserver.unobserve(target);
                        target.replaceWith(button);
                        window._chunkPlayerObserver.observe(button);
                    }
                }
                pending.clear();
            }
        }

        function getChunkPlayerMarkup(id, src) {
            return `<button type="button" class="chunk-audio btn btn-sm btn-outline-secondary" data-help-key="playEditorReviewLine" data-id="${id}" data-src="${escapeHtml(src)}" style="width: 200px; height: 30px;" onclick="if (selectEditorReviewLineById(${id}, false)) { playEditorReviewLine(); }">${uiMessageMarkup('editor.inspector.play-line', 'Play line')}</button>`;
        }

        function getChunkPlayerSource(player) {
            return player?.dataset?.src || player?.getAttribute?.('src');
        }

        function ensureChunkAudio(player) {
            if (!player?.dataset?.src) { return player; }
            const audio = document.createElement('audio');
            audio.className = 'chunk-audio';
            audio.dataset.id = player.dataset.id;
            audio.controls = true;
            audio.preload = 'none';
            audio.src = player.dataset.src;
            audio.style.cssText = player.style.cssText;
            audio.setAttribute('onplay', `stopOthers(${player.dataset.id})`);
            audio._chunkPlayButton = player;
            const focused = document.activeElement === player;
            window._chunkPlayerObserver?.unobserve(player);
            player.replaceWith(audio);
            window._chunkPlayerObserver?.observe(audio);
            if (focused) { audio.focus({preventScroll: true}); }
            return audio;
        }

        let isRenderingAll = false;
        let chunkSnapshotBookToken = null;
        let cachedChunks = []; // Cache to track changes
        let chunkSnapshotRevision = null;
        let chunkSnapshotBook = null;
        let loadChunksTimer = null; // Pending standalone editor poll
        let chunkRefreshPromise = null;
        let chunkRefreshAgain = false;
        let chunkRefreshForced = false;

        function buildSpeakerSelect(chunk) {
            const roster = ensureVoiceRosterCache();
            const current = (chunk.speaker || '').trim();
            const label = current && !roster.editorSet.has(current) ? t('core.editor.speaker-custom', '{name} (custom)', {name: current}) : current;
            const option = `<option value="${escapeHtml(current)}" selected>${escapeHtml(label || t('core.editor.no-speaker-selected', '-- No speaker selected --'))}</option>`;
            return `<label class="visually-hidden" for="chunk-speaker-${chunk.id}">${escapeHtml(t('core.editor.speaker-line', 'Speaker for line {line}', {line: chunk.id + 1}))}</label><select id="chunk-speaker-${chunk.id}" class="form-select form-select-sm" data-voice-roster="speaker" data-roster-book="${escapeHtml(roster.book)}" onchange="updateChunk(${chunk.id}, 'speaker', this.value)">${option}</select>${buildHtmlChoice(chunk)}`;
        }

        function buildHtmlChoice(chunk) {
            if (chunk.html_choices?.length) {
                return chunk.html_choices.map(choice => {
                    const source = t('core.editor.html-source', 'Source entry {entry}', {entry: choice.source_index + 1});
                    return `<div class="small chunk-html-choice"><strong>${escapeHtml(source)}</strong> ${escapeHtml(getHtmlReading(choice))}</div>`;
                }).join('');
            }
            const choice = chunk.html_choice;
            if (!choice) { return ''; }
            const pick = getHtmlReading(choice);
            const speaker = choice.role === 'system' ? 'SYSTEM' : choice.speaker || '';
            const story = choice.role === 'system'
                ? t('core.editor.html-system', 'Story text (System)')
                : t('core.editor.html-speech', 'Story text (choose speaker)');
            return `<div class="small chunk-html-choice">
                <strong>${escapeHtml(t('core.editor.html-question', 'HTML or story text?'))}</strong> ${escapeHtml(pick)}
                <button type="button" class="btn btn-sm btn-outline-secondary" data-speaker="NARRATOR" onclick="onHtmlChoice(this)">${escapeHtml(t('core.editor.html-narrate', 'HTML (Narrator)'))}</button>
                <button type="button" class="btn btn-sm btn-outline-secondary" data-speaker="${escapeHtml(speaker)}" onclick="onHtmlChoice(this)">${escapeHtml(story)}</button>
            </div>`;
        }

        function getHtmlReading(choice) {
            const isStory = choice.model === 'story';
            let pick;
            if (choice.origin === 'model') {
                pick = isStory ? t('core.editor.html-picked-story', 'Model chose story text.')
                    : t('core.editor.html-picked-markup', 'Model chose HTML.');
            } else if (choice.origin === 'paste') {
                pick = isStory ? t('core.editor.html-paste-story', 'Pasted reply chose story text.')
                    : t('core.editor.html-paste-markup', 'Pasted reply chose HTML.');
            } else if (choice.origin === 'marks') {
                pick = isStory ? t('core.editor.html-marks-story', 'Quote marks indicate story text.')
                    : t('core.editor.html-marks-markup', 'Quote marks indicate HTML.');
            } else {
                pick = isStory ? t('core.editor.html-saved-story', 'Saved as story text.')
                    : t('core.editor.html-saved-markup', 'Saved as HTML.');
            }
            return pick;
        }

        function onHtmlChoice(button) {
            const row = button.closest('.chunk-row');
            if (!row) { return; }
            const select = row.querySelector('select');
            if (!row.isConnected || !ensureVoiceRosterOptions(select)) { return; }
            const speaker = button.dataset.speaker;
            if (!speaker) {
                select.focus();
                select.showPicker?.();
                return;
            }
            if (!Array.from(select.options).some(option => option.value === speaker)) {
                select.add(new Option(speaker, speaker));
            }
            select.value = speaker;
            select.dispatchEvent(new Event('change', {bubbles: true}));
        }

        // Check if any audio is currently playing
        function isAudioPlaying() {
            const audios = document.querySelectorAll('audio');
            for (const audio of audios) {
                if (!audio.paused && !audio.ended) { return true; }
            }
            return false;
        }

        // Update only changed rows instead of full redraw
        // --- Voice drift: a rendered chunk that doesn't sound like its speaker's reference ---
        function _driftKey(drift) {
            return drift ? `${drift.score}|${drift.flagged}|${drift.error || ''}` : '';
        }

        function _driftBadge(chunk) {
            const d = chunk.drift;
            if (!d || !d.flagged || chunk.status !== 'done' || !chunk.audio_path) { return ''; }
            const title = `Voice drift: similarity ${d.score} to ${d.reference} (threshold ${d.threshold}). Regenerate with Gen.`;
            return ` <span class="badge bg-warning text-dark drift-badge" title="${escapeHtml(title)}"><i class="fas fa-fingerprint me-1"></i>drift ${d.score}</span>`;
        }

        function applyDriftFilter() {
            const only = document.getElementById('chk-drift-only');
            const flaggedOnly = !!(only && only.checked);
            // A filtered batch can be empty and must not reserve its old height.
            document.getElementById('chunks-table-body')?.classList.toggle('drift-only', flaggedOnly);
            document.querySelectorAll('#chunks-table-body tr[data-id]').forEach(tr => {
                applyRowDriftFilter(tr, flaggedOnly);
            });
        }

        function applyRowDriftFilter(tr, flaggedOnly = document.getElementById('chk-drift-only')?.checked) {
            tr.style.display = flaggedOnly && !tr.querySelector('.drift-badge') ? 'none' : '';
        }

        async function runDriftCheck(indices) {
            const btn = document.getElementById('btn-drift-check');
            if (btn && btn.disabled) { return; }
            if (btn) { btn.disabled = true; }
            try {
                const res = await API.post('/api/chunks/drift_check', indices ? { indices } : {});
                if (!res.measured) {
                    if (btn) { btn.disabled = false; }
                    showToast(t('editor.drift.not-measured', 'Voice check not measured: no speechbrain interpreter configured (Voice Lab → rocm_python).'), 'warning');
                    return;
                }
                _startPolling('logs:drift_check', () => API.get('/api/status/drift_check', {timeoutMs: 10000}), {
                    doneCheck: s => !s.running,
                    onTick: () => {},
                    onDone: async (s) => {
                        if (btn) { btn.disabled = false; }
                        await loadChunks(true);
                        const last = (s.logs || []).slice(-1)[0] || '';
                        showToast(last.startsWith('NOT MEASURED') ? last : t('editor.drift.result', 'Voice check: {result}', {result: last}), /\b0 flagged\b/.test(last) ? 'success' : 'warning');
                    },
                });
            } catch (e) {
                if (btn) { btn.disabled = false; }
                showActionError(t('editor.drift.failed', 'Voice check failed'), e, t('editor.drift.failed-recovery', 'Check the Voice Lab interpreter and speechbrain setup, then check the voice-check task status before starting again.'), "error");
            }
        }

        function updateChunkRow(chunk, row) {
            const tr = row || document.querySelector(`tr[data-id="${chunk.id}"]`);
            if (!tr) { return false; }
            renderChunkDeliveryNote(tr, chunk);

            const statusColor = chunk.status === 'done' ? 'success' :
                              chunk.status === 'generating' ? 'warning' :
                              chunk.status === 'error' ? 'danger' : 'secondary';
            if (typeof getChunkRowState === 'function') { tr.dataset.renderState = getChunkRowState(chunk); }

            // Update status badge. Keep the locale selector class and the
            // data-status it repaints from; otherwise a save freezes the badge
            // in the language that happened to be active at save time.
            const badge = tr.querySelector('.badge');
            if (badge) {
                const statusLabel = typeof chunkStatusLabel === 'function' ? chunkStatusLabel(chunk.status) : chunk.status;
                badge.className = `badge bg-${statusColor} chunk-status-label`;
                badge.setAttribute?.('data-status', chunk.status);
                badge.innerText = statusLabel;
                const oldDrift = tr.querySelector('.drift-badge');
                if (oldDrift) { oldDrift.remove(); }
                badge.insertAdjacentHTML('afterend', _driftBadge(chunk));
                tr.classList.toggle('drift-flagged', !!_driftBadge(chunk));
            }
            applyRowDriftFilter(tr);

            // Update action area (button/progress)
            const actionContainer = tr.querySelector('.chunk-actions');
            if (actionContainer) {
                const button = actionContainer.querySelector('button');
                const existingBtn = button?.dataset?.src ? null : button;
                const existingProgress = actionContainer.querySelector('.tp');

                if (chunk.status === 'generating') {
                    if (existingBtn && !existingProgress) {
                        // Per-line bars are indeterminate by design: one line has
                        // no fraction to report (dither, the audio texture).
                        const progressBar = document.createElement('div');
                        progressBar.className = 'tp tp-dither tp-sm tp-indeterminate';
                        progressBar.style.width = '100px';
                        progressBar.innerHTML = `<span class="tp-label" role="status" aria-label="${escapeHtml(t('core.editor.generating-aria', 'Generating audio'))}">${escapeHtml(t('core.editor.generating', 'Generating…'))}</span>`;
                        actionContainer.replaceChild(progressBar, existingBtn);
                    }
                } else {
                    if (existingProgress && !existingBtn) {
                        const btn = document.createElement('button');
                        btn.className = 'btn btn-sm btn-primary';
                        btn.onclick = () => generateChunk(chunk.id);
                        btn.innerHTML = `<i class="fas fa-play"></i> ${escapeHtml(t('core.editor.generate-short', 'Gen'))}`;
                        actionContainer.replaceChild(btn, existingProgress);
                    }
                    const action = actionContainer.querySelector('button');
                    if (action) {
                        action.innerHTML = `<i class="fas fa-play"></i> ${escapeHtml(chunk.status === 'error'
                            ? t('core.editor.retry-line', 'Retry') : t('core.editor.generate-short', 'Gen'))}`;
                        action.classList?.toggle('btn-outline-danger', chunk.status === 'error');
                        action.classList?.toggle('btn-primary', chunk.status !== 'error');
                    }
                }

                // The player is owned by the audio identity, not by the row
                // status. A pause-only save leaves that identity untouched and
                // must not interrupt playback; 'generating' with valid audio
                // keeps the old take listenable. Only a cleared path removes it.
                const existingAudio = actionContainer.querySelector('.chunk-audio');
                if (chunk.audio_path) {
                    const path = encodeURI(`/${chunk.audio_path}`);
                    const currentSrc = getChunkPlayerSource(existingAudio);
                    // Legacy rows have no revision. Keep their original cache
                    // buster while the audio path remains the same.
                    const newSrc = !chunk.audio_revision && currentSrc?.startsWith(`${path}?t=`)
                        ? currentSrc : `${path}?t=${encodeURIComponent(chunk.audio_revision || Date.now())}`;
                    if (existingAudio?.dataset?.src) {
                        existingAudio.dataset.src = newSrc;
                    } else if (existingAudio) {
                        if (currentSrc !== newSrc) {
                            existingAudio.src = newSrc;
                            existingAudio.load?.();
                        }
                    } else {
                        const existingNoAudio = actionContainer.querySelector('.text-muted');
                        const audioHtml = getChunkPlayerMarkup(chunk.id, newSrc);
                        if (existingNoAudio) { existingNoAudio.outerHTML = audioHtml; }
                        else if (typeof actionContainer.insertAdjacentHTML === 'function') { actionContainer.insertAdjacentHTML('beforeend', audioHtml); }
                        window._chunkPlayerObserver?.observe(actionContainer.querySelector('.chunk-audio'));
                    }
                } else {
                    // A semantic edit can downgrade a previously rendered row to
                    // pending with no audio. Stop and remove the stale player so
                    // neither the table nor the inspector can play the old take.
                    if (existingAudio) {
                        window._chunkPlayerObserver?.unobserve(existingAudio);
                        try { existingAudio.pause?.(); existingAudio.removeAttribute?.('src'); existingAudio.load?.(); } catch (error) {}
                        try { existingAudio.remove?.(); } catch (error) {}
                    }
                    if (!actionContainer.querySelector('.text-muted')) {
                        const noAudio = typeof document.createElement === 'function' ? document.createElement('span') : null;
                        if (noAudio) {
                            noAudio.className = 'text-muted small';
                            if (typeof setUiMessage === 'function' && typeof noAudio.setAttribute === 'function') {
                                setUiMessage(noAudio, 'core.editor.no-audio', 'No audio');
                            } else {
                                noAudio.textContent = t('core.editor.no-audio', 'No audio');
                            }
                            if (typeof actionContainer.appendChild === 'function') { actionContainer.appendChild(noAudio); }
                            else if (typeof actionContainer.insertAdjacentHTML === 'function') { actionContainer.insertAdjacentHTML('beforeend', `<span class="text-muted small">${uiMessageMarkup('core.editor.no-audio', 'No audio')}</span>`); }
                        } else if (typeof actionContainer.insertAdjacentHTML === 'function') {
                            actionContainer.insertAdjacentHTML('beforeend', `<span class="text-muted small">${uiMessageMarkup('core.editor.no-audio', 'No audio')}</span>`);
                        }
                    }
                }
            }
            return true;
        }

        function renderChunkDeliveryNote(row, chunk) {
            const note = row.querySelector('.chunk-delivery-note');
            if (!note) { return; }
            const cloneMode = typeof getTtsExternalCloneDeliveryMode === 'function' ? getTtsExternalCloneDeliveryMode() : 'local';
            const show = chunk?.clone_ignores_delivery === true && cloneMode !== 'supported' && row.dataset.uid === chunk.uid
                && row.dataset.bookToken === chunkSnapshotBookToken
                && row.querySelector('select').value === (chunk.speaker || '').trim();
            if (row.dataset) { row.dataset.cloneIgnoresDelivery = chunk?.clone_ignores_delivery === true ? 'true' : 'false'; }
            if (show !== note.hasChildNodes()) {
                const markup = typeof getCloneDeliveryNoteMarkup === 'function'
                    ? getCloneDeliveryNoteMarkup()
                    : uiMessageMarkup('voice.card.clone-delivery-note', 'Clone voices ignore per-line delivery instructions.');
                note.innerHTML = show ? markup : '';
                const field = row.querySelector('.chunk-instruct');
                const descriptions = new Set((field.getAttribute('aria-describedby') || '').split(/\s+/).filter(Boolean));
                if (show) { descriptions.add(note.id); }
                else { descriptions.delete(note.id); }
                if (descriptions.size) { field.setAttribute('aria-describedby', [...descriptions].join(' ')); }
                else { field.removeAttribute('aria-describedby'); }
                field.disabled = show && cloneMode === 'unsupported';
            }
        }

        function ensureChunkRefresh(forceFullRedraw = false, {timeoutMs = 10000} = {}) {
            chunkRefreshForced = chunkRefreshForced || forceFullRedraw;
            if (chunkRefreshPromise) {
                chunkRefreshAgain = true;
                return chunkRefreshPromise;
            }
            chunkRefreshPromise = (async () => {
                try {
                    let chunks;
                    do {
                        chunkRefreshAgain = false;
                        const forced = chunkRefreshForced;
                        chunkRefreshForced = false;
                        chunks = await refreshChunkSnapshot(forced, {timeoutMs});
                        if (chunks !== cachedChunks) {
                            // A confirmed write overtook this read. All waiting callers
                            // share the next request, even when the Editor is idle.
                            chunkRefreshAgain = true;
                            chunkRefreshForced = chunkRefreshForced || forced;
                        }
                    } while (chunkRefreshAgain);
                    // Batch rendering and speech rechecks also install snapshots
                    // directly, without going through loadChunks.
                    if (chunkSnapshotBook === currentBookFilename) { void window.refreshEditorIntegrity?.(); }
                    return chunks;
                } finally { chunkRefreshPromise = null; }
            })();
            return chunkRefreshPromise;
        }

        let deliveryReviewView = 0;
        let deliveryRetryClaim = null;
        let deliveryRetryPending = false;

        function renderDeliveryReview(info) {
            const panel = document.getElementById('delivery-review-panel');
            if (!panel) { return; }
            if (!info || !Number.isInteger(info.count) || !Array.isArray(info.rows)) {
                panel.style.display = '';
                panel.textContent = t('editor.delivery.unavailable', 'Delivery review is unavailable; refresh before relying on its warnings.');
                return;
            }
            panel.style.display = info.count || deliveryRetryClaim ? '' : 'none';
            const rows = info.rows.map(row => `<li><strong>${escapeHtml(t('editor.delivery.row', 'Entry {entry} · {speaker}', {entry: String(row.entry), speaker: row.speaker}))}</strong>: ${escapeHtml(row.text)}<br><small>${escapeHtml(row.instruct)}</small></li>`).join('');
            const heading = pluralForm(info.count) === 'one'
                ? t('editor.delivery.heading-one', 'Needs delivery review: {count} entry', {count: info.count})
                : t('editor.delivery.heading', 'Needs delivery review: {count} entries', {count: info.count});
            panel.innerHTML = `<strong>${escapeHtml(heading)}</strong>
                <p class="small mb-2">${escapeHtml(t('editor.delivery.explanation', 'Step 3 exhausted its retries for these entries and used generic delivery instructions. Text and speakers were retained.'))}</p>
                <div style="max-height:16rem;overflow:auto"><ol>${rows}</ol></div>
                ${info.retry_refusal ? `<p class="small">${escapeHtml(info.retry_refusal)}</p>` : ''}
                <button class="btn btn-sm btn-outline-warning" onclick="retryDeliveryInstructions()" ${!info.retry_available || deliveryRetryPending || deliveryRetryClaim ? 'disabled' : ''}>${escapeHtml(t('editor.delivery.retry-only', 'Retry delivery only'))}</button>
                ${deliveryRetryClaim ? `<button class="btn btn-sm btn-outline-danger ms-2" onclick="cancelDeliveryInstructions()">${escapeHtml(t('editor.delivery.cancel-retry', 'Cancel delivery retry'))}</button>` : ''}`;
        }

        async function refreshDeliveryReview() {
            const view = ++deliveryReviewView;
            try {
                const info = await API.get('/api/annotated_script/delivery_review');
                if (view !== deliveryReviewView) { return null; }
                renderDeliveryReview(info);
                return info;
            } catch (e) {
                if (view === deliveryReviewView) { renderDeliveryReview(null); }
                return null;
            }
        }

        window.retryDeliveryInstructions = async () => {
            if (deliveryRetryPending || deliveryRetryClaim) { return; }
            deliveryRetryPending = true;
            try {
                await ensureEditorRenderSnapshot();
                const info = await refreshDeliveryReview();
                if (!info || !info.count || !info.retry_available) { return; }
                if (!await confirmIfRemote(t('core.remote.task.delivery-retry', 'this delivery-only retry'), true)) { return; }
                const started = await API.post('/api/annotated_script/delivery_review/retry', {snapshot: info.snapshot});
                deliveryRetryClaim = started.claim_id;
                renderDeliveryReview(info);
                const claim = deliveryRetryClaim;
                _startPolling('delivery_retry', () => API.get('/api/annotated_script/delivery_review/status/' + encodeURIComponent(claim), {timeoutMs: 10000}), {
                    intervalMs: 1500,
                    doneCheck: status => !status.running,
                    onDone: async () => {
                        if (deliveryRetryClaim !== claim) { return; }
                        deliveryRetryClaim = null;
                        await loadChunks(true);
                        await refreshDeliveryReview();
                        showToast(t('editor.delivery.no-longer-running', 'Delivery retry is no longer running. Review the refreshed flagged entries before generating audio.'), 'info');
                    },
                });
            } catch (e) {
                showActionError(t('editor.delivery.retry-failed', 'Delivery retry failed'), e, t('editor.delivery.retry-failed-recovery', 'Check the delivery retry status and refreshed flagged entries before retrying. For an LLM refusal, use Setup → Test Connection.'), "warning");
            } finally {
                deliveryRetryPending = false;
                await refreshDeliveryReview();
            }
        };

        window.cancelDeliveryInstructions = async () => {
            if (!deliveryRetryClaim) { return; }
            const claim = deliveryRetryClaim;
            try {
                await API.post('/api/annotated_script/delivery_review/cancel', {claim_id: claim});
                showToast(t('editor.delivery.cancel-queued', 'Cancellation queued; the provider call must return before ownership is released.'), 'info');
            } catch (e) {
                showActionError(t('editor.delivery.cancel-failed', 'Delivery cancellation failed'), e, t('editor.delivery.cancel-failed-recovery', 'Check delivery retry status before cancelling again; the provider call may still be running.'), "warning");
            }
        };

        function chunkStatusLabel(status) {
            return {
                done: t('core.editor.status.done', 'done'), generating: t('core.editor.status.generating', 'generating'),
                error: t('core.editor.status.error', 'error'), pending: t('core.editor.status.pending', 'pending'),
                skipped: t('core.editor.status.skipped', 'skipped'),
            }[status] || status;
        }

        // The Script tab's ingest controls sit in three different blocks; these
        // buttons only move focus to each one, in the order the work happens.
        function focusScriptIngestStep(step) {
            const targets = { upload: '#file-upload', existing: '#existing-upload-select', generate: '#btn-gen-script', analyze: '#btn-build-cast-list' };
            const selector = targets[step];
            const node = selector ? document.querySelector(selector) : null;
            if (!node) { return; }
            if (typeof revealWorkflowTarget === 'function') { revealWorkflowTarget(node); return; }
            node.scrollIntoView({ block: 'center', behavior: 'smooth' });
            node.focus({ preventScroll: true });
        }

        function scheduleGenerationChunkPoll(book, selectionEpoch, delay = 2000) {
            const isCurrent = () => !isRenderingAll && book === currentBookFilename
                && selectionEpoch === window._bookSelectionEpoch;
            if (!isCurrent()) { return; }
            clearTimeout(loadChunksTimer?.id);
            const id = setTimeout(() => {
                loadChunksTimer = null;
                if (isCurrent()) { return loadChunks(false, {generationPoll: true}); }
            }, delay);
            loadChunksTimer = {id, isCurrent};
        }

        async function loadChunks(forceFullRedraw = false, {generationPoll = false} = {}) {
            const book = currentBookFilename;
            const selectionEpoch = window._bookSelectionEpoch;
            let retryGenerationPoll = generationPoll;
            if (!generationPoll) {
                invalidateEditorIntegrity();
                window.markEditorReviewStale?.();
            }
            ++deliveryReviewView;
            try {
                const status = document.getElementById('chunk-load-status');
                if (status && (forceFullRedraw || !cachedChunks.length || chunkSnapshotBook !== currentBookFilename)) {
                    status.innerHTML = uiMessageMarkup('core.editor.loading', 'Loading chunks...');
                }
                if (window._voiceRosterStartupPending) { await window._voiceRosterStartupPending; }
                // This refresh clears the timer. Carry its retry through a failed read.
                retryGenerationPoll ||= loadChunksTimer?.isCurrent();
                const chunks = await ensureChunkRefresh(forceFullRedraw);
                if (status) { status.innerHTML = ''; }
                void refreshRuntimeEstimate();
                if (generationPoll) { window.refreshEditorReview?.({background: true}); }
                else { window.refreshEditorReview?.(); }
                await refreshDeliveryReview();
                return chunks;
            } catch (e) {
                console.error("Error loading chunks:", e);
                invalidateEditorIntegrity();
                window.markEditorReviewStale?.();
                // A first load that fails would otherwise leave the loading row
                // in place, so the table reads "Loading chunks..." forever while
                // the only explanation sits in the status line above it.
                const table = document.getElementById('chunks-table-body');
                const placeholder = table?.rows?.[1];
                const refused = e.status === 409 || e.status === 400 || e.status === 422;
                if (retryGenerationPoll && !refused && !loadChunksTimer) {
                    scheduleGenerationChunkPoll(book, selectionEpoch);
                }
                const message = refused
                    ? t('core.editor.prerequisite-refused', 'Editor is unavailable for the selected source. {reason} Open Script to review the source and publish its script before editing.', {reason: describeApiError(e)})
                    : t('core.editor.load-failed', 'Could not load editor chunks. Displayed rows may be out of date. Check that Alexandria is running, then retry.');
                if (placeholder && placeholder.children.length === 1) {
                    placeholder.children[0].textContent = message;
                }
                const status = document.getElementById('chunk-load-status');
                if (status) {
                    status.innerHTML = `<div class="alert alert-warning mb-2">${escapeHtml(message)}</div> `
                        + (refused
                            ? `<button type="button" class="btn btn-sm btn-outline-secondary" data-help-key="openScriptWorkspace" onclick="activateTab('script')">${escapeHtml(t('home.workspace.open-script', 'Open Script'))}</button>`
                            : `<button type="button" class="btn btn-sm btn-outline-secondary" onclick="loadChunks(true)">${escapeHtml(t('core.editor.retry', 'Retry chunks'))}</button>`)
                        + ` <a href="/api/logs/diagnostics?download=true" class="btn btn-sm btn-outline-secondary" download>${escapeHtml(t('setup.tts.failure-log-download', 'Download failure log'))}</a>`
                        + `<p class="small text-muted mt-2">${escapeHtml(t('diagnostics.failure-log.privacy', 'The failure log is separate from the support report and may contain private paths and error details. Review and redact before sharing.'))}</p>`;
                }
            }
        }

        function isOnlyDeliveryNoteChange(previous, chunk) {
            const fields = new Set([...Object.keys(previous), ...Object.keys(chunk)]);
            fields.delete('clone_ignores_delivery');
            for (const field of fields) {
                if (previous[field] !== chunk[field]
                        && JSON.stringify(previous[field]) !== JSON.stringify(chunk[field])) {
                    return false;
                }
            }
            return true;
        }

        function getChunkAudioIdentity(chunk) {
            const revision = chunk.audio_revision || null;
            return JSON.stringify([chunk.audio_path, revision,
                ...(revision ? [] : [chunk.text, chunk.instruct, chunk.speaker])]);
        }

        // --- Textured progress bars (#2042) ---
        // The ONE renderer for every progress bar in the app (Rule 15). `el` is
        // the `.tp` track; its `.tp-fill` child carries the fraction and the
        // `.tp-lead`/`.tp-lead2` siblings are the texture's fill-edge
        // transition. Every colour lives in index.html's component CSS, so a
        // theme switch recolours a bar with no re-render.
        //
        // `fraction` is 0-1 (values outside that range are clamped) and `null`
        // means the task has not reported one yet: indeterminate, so no fill,
        // no aria-valuenow, and a slowly sliding track texture.
        //
        // Texture per bar, one texture for one meaning:
        //   ticks    - Script Review, script generation, casting review
        //   dither   - rendering audio (whole book and the per-line bars)
        //   halftone - LoRA training and the Voice Lab pipeline
        //   hatch    - dataset builder and dataset preparer
        //
        // `task` is the translated task name; passing it builds the spoken
        // value here so no caller re-derives it.
        function renderTexturedProgress(el, { fraction = null, label = '', valueText = null, task = '', state = null } = {}) {
            if (!el) { return; }
            const indeterminate = fraction === null || fraction === undefined
                || !Number.isFinite(Number(fraction));
            const percentage = indeterminate
                ? 0 : Math.round(Math.min(1, Math.max(0, Number(fraction))) * 100);
            // Slice harnesses hand this function a bare element stub, so every
            // child is optional: without them the element itself is painted.
            const fill = el.querySelector?.('.tp-fill') || el;
            const wrap = el.closest?.('.tp-wrap') || null;
            const labelEl = wrap ? wrap.querySelector('.tp-label') : null;
            const valueEl = wrap ? wrap.querySelector('.tp-value') : null;
            // The bar's accessible NAME belongs to the markup: an aria-label, or
            // an aria-labelledby pointing at the head-row label's id. This
            // renderer never touches either attribute and never rewrites that
            // id, so the name survives every render -- but for a labelledby bar
            // the label's TEXT is the name, so an empty `label` must not blank
            // it, or the bar would end up nameless.
            const namedByLabel = !!labelEl && !!labelEl.id
                && (el.getAttribute?.('aria-labelledby') || '')
                    .split(/\s+/).includes(labelEl.id);
            if (el.classList) {
                if (indeterminate) { el.classList.add?.('tp-indeterminate'); }
                else { el.classList.remove?.('tp-indeterminate'); }
            }
            const resolvedState = state || (indeterminate ? 'indeterminate' : percentage >= 100 ? 'done' : 'running');
            const quartile = indeterminate ? '0' : percentage >= 75 ? '3' : percentage >= 50 ? '2' : percentage >= 25 ? '1' : '0';
            if (el.dataset) {
                el.dataset.tpState = resolvedState;
                el.dataset.tpQ = quartile;
            }
            fill.style.width = indeterminate ? '' : `${percentage}%`;
            if (labelEl) {
                if (label || !namedByLabel) { labelEl.textContent = label; }
            } else if (fill === el || !fill.querySelector?.('.tp-layer')) {
                fill.innerText = label;
            }
            if (valueEl) { valueEl.textContent = indeterminate ? '' : `${percentage}%`; }
            el.ariaValueMin = '0';
            el.ariaValueMax = '100';
            // Both forms: the IDL property reflects to the attribute in a
            // browser, and slice harnesses read one or the other off a stub.
            if (indeterminate) {
                el.removeAttribute?.('aria-valuenow');
                el.ariaValueNow = null;
            } else {
                el.setAttribute?.('aria-valuenow', String(percentage));
                el.ariaValueNow = String(percentage);
            }
            if (valueText === null) {
                valueText = !task ? label
                    : indeterminate
                        ? t('core.progress.indeterminate', '{task}: progress is not reported yet', {task})
                        : t('core.progress.value', '{task}: {percentage}%', {task, percentage});
            }
            el.ariaValueText = valueText;
            el.ariaBusy = indeterminate ? 'true' : 'false';
        }
        window.renderTexturedProgress = renderTexturedProgress;
        // --- End textured progress bars ---

        async function refreshChunkSnapshot(forceFullRedraw = false, {timeoutMs = null} = {}) {
            const refreshBook = currentBookFilename;
            const selectionEpoch = window._bookSelectionEpoch;
            const tokenAtRead = chunkSnapshotBookToken;
            const isCurrentBook = token => token === chunkSnapshotBookToken
                && refreshBook === currentBookFilename && selectionEpoch === window._bookSelectionEpoch;
            // Reads are serialized. An accepted row edit replaces this array even
            // when the opaque server revision stays unchanged after normalization.
            const rowsAtRead = cachedChunks;
            const castAtRead = window._editorVoiceChangeEpoch;
            const isCurrentRead = () => rowsAtRead === cachedChunks && castAtRead === window._editorVoiceChangeEpoch;
            // Cancel any pending poll so re-entrant calls don't stack up
            if (loadChunksTimer) {
                clearTimeout(loadChunksTimer.id);
                loadChunksTimer = null;
            }

            const table = document.getElementById('chunks-table-body');

            // Show loading only if empty
            if (!table.rows[1]?.dataset.uid) {
                table.replaceChildren(table.tHead);
                table.insertAdjacentHTML('beforeend', `<tbody><tr><td colspan="6" class="text-center">${escapeHtml(t('core.editor.loading', 'Loading chunks...'))}</td></tr></tbody>`);
                forceFullRedraw = true;
            }

            const query = !forceFullRedraw && chunkSnapshotRevision
                ? `?revision=${encodeURIComponent(chunkSnapshotRevision)}` : '';
            let snapshot;
            try { snapshot = await API.get('/api/chunks/status' + query, timeoutMs !== null ? {timeoutMs} : undefined); }
            catch (error) {
                if (!isCurrentBook(tokenAtRead)) { return cachedChunks; }
                if (!isCurrentRead()) { return null; }
                throw error;
            }
            if (!isCurrentBook(tokenAtRead)) { return cachedChunks; }
            if (!isCurrentRead()) { return null; }
            if (!snapshot || typeof snapshot.revision !== 'string' || typeof snapshot.full !== 'boolean'
                    || !Array.isArray(snapshot.chunks) || !Array.isArray(snapshot.changed_ids)
                    || !Number.isInteger(snapshot.total) || snapshot.total < 0) {
                chunkSnapshotRevision = null;
                throw new Error(t('core.editor.snapshot-unavailable', 'Editor snapshot is unavailable.'));
            }
            if (chunkSnapshotBookToken !== snapshot.book_token) { window.resetExportQualityView?.(); window.resetAbsPreview?.(); }
            chunkSnapshotBookToken = snapshot.book_token;
            let chunks;
            if (snapshot.full) {
                chunks = snapshot.chunks;
            } else {
                const changed = new Map(snapshot.chunks.map(chunk => [chunk.id, chunk]));
                const previous = new Map(cachedChunks.map(chunk => [chunk.id, chunk]));
                if (snapshot.total !== cachedChunks.length || changed.size !== snapshot.chunks.length
                        || snapshot.chunks.some(chunk => !previous.has(chunk.id) || previous.get(chunk.id).uid !== chunk.uid)) {
                    chunkSnapshotRevision = null;
                    throw new Error(t('core.editor.snapshot-changed', 'Editor snapshot changed; refresh required.'));
                }
                chunks = cachedChunks.map(chunk => changed.get(chunk.id) || chunk);
            }
            if (chunks.length !== snapshot.total) {
                chunkSnapshotRevision = null;
                throw new Error(t('core.editor.snapshot-incomplete', 'Editor snapshot is incomplete.'));
            }
            const sameBook = chunkSnapshotBook === refreshBook && tokenAtRead === snapshot.book_token;
            // The source badge compares text. Render and speech status change
            // the row revision used by the audio review.
            if (tokenAtRead && (!sameBook || snapshot.revision !== chunkSnapshotRevision)) {
                if (!sameBook || chunks.length !== cachedChunks.length
                        || chunks.some((chunk, index) => chunk.text !== cachedChunks[index].text)) {
                    invalidateEditorIntegrity();
                }
                window.markEditorReviewStale?.();
            }
            const hadGeneratingChunk = sameBook && cachedChunks.some(c => c.status === 'generating');
            const completed = chunks.filter(c => c.status === 'done').length;
            window.renderPendingCount?.(chunks);
            const total = chunks.length;
            const percentage = total > 0 ? Math.round((completed / total) * 100) : 0;
            renderTexturedProgress(document.getElementById('full-progress-bar'), {
                fraction: total > 0 ? completed / total : 0,
                label: t('core.editor.render-progress-label', 'Rendered {completed} of {total} lines', {completed, total}),
                valueText: t('core.editor.render-progress-value', 'Rendered {completed} of {total} lines ({percentage}%)', {completed, total, percentage}),
                state: total > 0 && completed === total ? 'done' : 'running',
            });
            if (chunks.length === 0) {
                window._chunkPlayerObserver?.disconnect();
                table.replaceChildren(table.tHead);
                table.insertAdjacentHTML('beforeend', `<tbody><tr><td colspan="6" class="text-center">${escapeHtml(t('core.editor.no-chunks', 'No chunks found. Please generate script first.'))}</td></tr></tbody>`);
                cacheChunkSnapshot(chunks, refreshBook, snapshot);
                window.renderEditorQualityInbox?.();
                return chunks;
            }

            const playing = sameBook && !forceFullRedraw && (isPlayingSequence || isAudioPlaying());
            // The native rows collection spans all batches, after the header.
            const mounted = Array.from(table.rows).slice(1);
            const sameRows = !forceFullRedraw &&
                                cachedChunks.length === chunks.length &&
                                mounted.length === chunks.length &&
                                chunks.every((chunk, i) => cachedChunks[i].id === chunk.id
                                    && cachedChunks[i].uid === chunk.uid
                                    && mounted[i].dataset.id === String(chunk.id)
                                    && mounted[i].dataset.uid === chunk.uid
                                    && mounted[i].dataset.bookToken === snapshot.book_token);
            // An ACK clears the delta revision. A full reply containing only new
            // delivery notes can still patch the mounted rows and retain focus.
            const notesOnlyFull = sameRows && snapshot.full && !playing
                && chunks.some((chunk, i) => cachedChunks[i].clone_ignores_delivery !== chunk.clone_ignores_delivery)
                && chunks.every((chunk, i) => isOnlyDeliveryNoteChange(cachedChunks[i], chunk));

            if (playing || notesOnlyFull || (sameRows && !snapshot.full)) {
                const changed = new Set(snapshot.changed_ids);
                const byId = sameRows ? null : new Map(mounted.map(row => [row.dataset.id, row]));
                chunks.forEach((chunk, i) => {
                    if (!snapshot.full && !changed.has(chunk.id)) { return; }
                    const row = byId ? byId.get(String(chunk.id)) : mounted[i];
                    if (!row || row.dataset.uid !== chunk.uid || row.dataset.bookToken !== snapshot.book_token) { return; }
                    const cached = cachedChunks[i];
                    const markerChanged = cached?.clone_ignores_delivery !== chunk.clone_ignores_delivery;
                    if (sameRows && markerChanged && (notesOnlyFull || isOnlyDeliveryNoteChange(cached, chunk))) {
                        renderChunkDeliveryNote(row, chunk);
                    } else if (playing || markerChanged || cached.status !== chunk.status
                            || getChunkAudioIdentity(cached) !== getChunkAudioIdentity(chunk)
                            || _driftKey(cached.drift) !== _driftKey(chunk.drift)) {
                        updateChunkRow(chunk, row);
                    }
                });
                cacheChunkSnapshot(chunks, refreshBook, snapshot);
            } else {
                const renderBatchSize = 20;
                const yieldRender = async () => {
                    if (globalThis.scheduler?.yield) { await globalThis.scheduler.yield(); }
                    else { await new Promise(resolve => setTimeout(resolve, 0)); }
                };
                const activeField = document.activeElement;
                table.setAttribute('aria-busy', 'true');
                table.inert = true;
                try {
                    const editorFields = [
                        ['.chunk-text', 'text'], ['.chunk-instruct', 'instruct'],
                        ['.chunk-pause-after', 'pause_after'], ['select', 'speaker']
                    ];
                    const drafts = new Map();
                    if (sameBook) {
                        const previous = new Map(cachedChunks.map(chunk => [String(chunk.id), chunk]));
                        const previousRows = Array.from(table.querySelectorAll?.('.chunk-row') || []);
                        for (const [rowIndex, row] of previousRows.entries()) {
                            if (rowIndex && rowIndex % renderBatchSize === 0) {
                                await yieldRender();
                                if (!isCurrentBook(snapshot.book_token)) { return cachedChunks; }
                                if (!isCurrentRead()) { return null; }
                            }
                            const chunk = previous.get(row.dataset.id);
                            if (!chunk?.uid || row.dataset.bookToken !== snapshot.book_token) { continue; }
                            const controls = editorFields.map(([selector, key]) => {
                                const field = row.querySelector(selector);
                                if (!field) { return null; }
                                return {selector, value: field.value,
                                    dirty: getEditorFieldValue(key, field.value, String(chunk[key] ?? '')) !== String(chunk[key] ?? ''),
                                    focused: field === activeField,
                                    selectionStart: field.selectionStart, selectionEnd: field.selectionEnd,
                                    selectionDirection: field.selectionDirection};
                            }).filter(control => control && (control.dirty || control.focused));
                            const expanded = row.classList.contains('expanded');
                            if (expanded || controls.length) { drafts.set(chunk.uid, {expanded, controls}); }
                        }
                    }
                    // Keep an unchanged audition when rebuilding the surrounding rows.
                    const playingAudio = Array.from(document.querySelectorAll('#chunks-table-body audio.chunk-audio'))
                        .find(audio => !audio.paused && !audio.ended);
                    const playingChunk = playingAudio
                        ? cachedChunks.find(chunk => String(chunk.id) === playingAudio.dataset.id) : null;
                    const retainedChunk = sameBook && playingChunk?.uid && chunks.find(chunk => chunk.uid === playingChunk.uid
                        && chunk.audio_path && getChunkAudioIdentity(chunk) === getChunkAudioIdentity(playingChunk));
                    const playbackTime = playingAudio?.currentTime;
                    // Full redraw needed
                    const renderChunk = chunk => {
                        const statusColor = chunk.status === 'done' ? 'success' :
                                          chunk.status === 'generating' ? 'warning' :
                                          chunk.status === 'error' ? 'danger' : 'secondary';
                        const cloneDeliveryMode = typeof getTtsExternalCloneDeliveryMode === 'function' ? getTtsExternalCloneDeliveryMode() : 'local';
                        const cloneDeliveryInert = chunk.clone_ignores_delivery === true && cloneDeliveryMode !== 'supported';
                        const cloneDeliveryExternalOff = cloneDeliveryInert && cloneDeliveryMode === 'unsupported';
                        const cloneDeliveryNoteHtml = cloneDeliveryInert
                            ? (typeof getCloneDeliveryNoteMarkup === 'function' ? getCloneDeliveryNoteMarkup() : uiMessageMarkup('voice.card.clone-delivery-note', 'Clone voices ignore per-line delivery instructions.'))
                            : '';
                        const cloneDeliveryAttrs = (cloneDeliveryInert ? ` aria-describedby="chunk-delivery-note-${chunk.id}"` : '')
                            + (cloneDeliveryExternalOff ? ' disabled' : '');

                        const audioPlayer = chunk.audio_path ?
                            getChunkPlayerMarkup(chunk.id, `${encodeURI(`/${chunk.audio_path}`)}?t=${encodeURIComponent(chunk.audio_revision || Date.now())}`) :
                            `<span class="text-muted small">${uiMessageMarkup('core.editor.no-audio', 'No audio')}</span>`;

                        const actionArea = chunk.status === 'generating' ?
                            `<div class="tp tp-dither tp-sm tp-indeterminate" style="width: 100px;"><span class="tp-label" role="status" aria-label="${escapeHtml(t('core.editor.generating-aria', 'Generating audio'))}">${escapeHtml(t('core.editor.generating', 'Generating…'))}</span></div>` :
                            `<button class="btn btn-sm ${chunk.status === 'error' ? 'btn-outline-danger' : 'btn-primary'}" onclick="generateChunk(${chunk.id})"><i class="fas fa-play"></i> ${chunk.status === 'error' ? uiMessageMarkup('core.editor.retry-line', 'Retry') : uiMessageMarkup('core.editor.generate-short', 'Gen')}</button>`;

                        return `
                            <tr data-id="${chunk.id}" data-uid="${escapeHtml(chunk.uid)}" data-book-token="${escapeHtml(snapshot.book_token)}" data-render-state="${window.getChunkRowState?.(chunk) || 'pending'}" data-clone-ignores-delivery="${chunk.clone_ignores_delivery === true ? 'true' : 'false'}" class="chunk-row">
                                <td class="text-center align-middle" style="white-space:nowrap;">
                                    <button type="button" class="chunk-action-btn" onclick="selectEditorReviewLineById(${chunk.id})" aria-label="${escapeHtml(t('core.editor.inspect-line', 'Inspect line {line}', {line: chunk.id + 1}))}"><i class="fas fa-magnifying-glass"></i></button><button class="chunk-action-btn chunk-toggle-btn" onclick="toggleChunkExpand(this)" aria-label="${escapeHtml(t('core.editor.expand', 'Expand/collapse'))}"><i class="fas fa-chevron-down"></i></button><button class="chunk-action-btn" onclick="insertChunkAfter(${chunk.id})" aria-label="${escapeHtml(t('core.editor.insert-line', 'Insert line below'))}"><i class="fas fa-plus"></i></button><button class="chunk-action-btn" onclick="deleteChunk(${chunk.id})" aria-label="${escapeHtml(t('core.editor.delete-line', 'Delete line'))}"><i class="fas fa-trash" style="color:#dc3545;"></i></button><button class="chunk-action-btn" onclick="voiceChangesHere(${chunk.id})" aria-label="${escapeHtml(t('core.editor.voice-change', 'Voice changes here: from this line on, this character sounds different (time skip, older)'))}"><i class="fas fa-user-clock"></i></button>${document.getElementById('reproducible-takes')?.checked === true ? `<button class="chunk-action-btn" onclick="differentTake(${chunk.id})" aria-label="${escapeHtml(t('core.editor.different-take', 'Different take: render this line again with a new seed'))}"><i class="fas fa-dice"></i></button>` : ''}
                                </td>
                                <td>${buildSpeakerSelect(chunk)}</td>
                                <td><label class="visually-hidden" for="chunk-text-${chunk.id}">${escapeHtml(t('core.editor.text-line', 'Text for line {line}', {line: chunk.id + 1}))}</label><textarea id="chunk-text-${chunk.id}" class="form-control form-control-sm chunk-text" rows="2" onchange="updateChunk(${chunk.id}, 'text', this.value)">${escapeHtml(chunk.text)}</textarea></td>
                                <td>
                                    <label class="visually-hidden" for="chunk-instruct-${chunk.id}">${escapeHtml(t('core.editor.delivery-line', 'Delivery instruction for line {line}', {line: chunk.id + 1}))}</label><textarea id="chunk-instruct-${chunk.id}" class="form-control form-control-sm chunk-instruct" rows="2"${cloneDeliveryAttrs} onchange="updateChunk(${chunk.id}, 'instruct', this.value)" title="${escapeHtml(t('core.editor.delivery-title', 'Delivery instruction (3-8 words)'))}">${escapeHtml(chunk.instruct || '')}</textarea>
                                    <small class="chunk-delivery-note text-muted" id="chunk-delivery-note-${chunk.id}">${cloneDeliveryNoteHtml}</small>
                                    <div class="chunk-pause-row d-none mt-1 align-items-center gap-1">
                                        <small class="text-muted text-nowrap">${escapeHtml(t('core.editor.pause-after', 'Pause after (ms):'))}</small>
                                        <label class="visually-hidden" for="chunk-pause-after-${chunk.id}">${escapeHtml(t('core.editor.pause-line', 'Pause after line {line} (milliseconds)', {line: chunk.id + 1}))}</label>
                                        <input id="chunk-pause-after-${chunk.id}" type="number" class="form-control form-control-sm chunk-pause-after" style="width:80px;" value="${chunk.pause_after ?? ''}" placeholder="${escapeHtml(t('core.editor.pause-default', 'default'))}" min="0"${typeof maxPauseMs !== 'undefined' && maxPauseMs != null ? ` max="${maxPauseMs}"` : ''} step="50" onchange="updateChunk(${chunk.id}, 'pause_after', this.value === '' ? null : parseInt(this.value))">
                                        <button type="button" class="btn btn-outline-secondary btn-sm" onclick="suggestChunkGap(${chunk.id}, this)" title="${escapeHtml(t('core.editor.suggest-gap-title', 'Opt-in gap suggestion; uses the exact NARRATOR speaker label. Explicit pauses are not replaced.'))}">${escapeHtml(t('core.editor.suggest-gap', 'Suggest gap'))}</button>
                                    </div>
                                </td>
                                <td data-phone-label="${escapeHtml(t('editor.table.status', 'Status'))}"><span class="badge bg-${statusColor} chunk-status-label" data-status="${escapeHtml(chunk.status)}">${escapeHtml(chunkStatusLabel(chunk.status))}</span>${_driftBadge(chunk)}</td>
                                <td data-phone-label="${escapeHtml(t('editor.table.audio-actions', 'Audio / Actions'))}">
                                    <div class="chunk-actions d-flex align-items-center gap-2">
                                        ${actionArea}
                                        ${audioPlayer}
                                    </div>
                                </td>
                            </tr>
                        `;
                    };
                    if (!isCurrentBook(snapshot.book_token)) { return cachedChunks; }
                    if (!isCurrentRead()) { return null; }
                    // Preserve mounted rows, drafts and edit ownership while a replacement
                    // yields. Publish the prepared rows only if the read is still current.
                    const stageReplacement = mounted.some(row => row.dataset?.uid) && chunks.length > renderBatchSize;
                    const fragment = stageReplacement ? document.createDocumentFragment() : null;
                    const range = stageReplacement ? document.createRange() : null;
                    // A save can fail while the detached rows yield. Paint newly
                    // published rows from the failures that still belong to them.
                    const syncPublishedFailures = (start, end) => {
                        if (typeof failedChunkEdits === 'undefined' || !failedChunkEdits.size) { return; }
                        for (let i = start; i < end; i++) {
                            const row = table.rows[i + 1];
                            const key = chunkEditKey(row.dataset.uid, row.dataset.bookToken);
                            if (failedChunkEdits.has(key)) { syncChunkRowFailureMarker(row, key); }
                        }
                    };
                    if (range) { range.selectNodeContents(table); }
                    else {
                        window._chunkPlayerObserver?.disconnect();
                        table.replaceChildren(table.tHead);
                    }
                    for (let offset = 0; offset < chunks.length; offset += renderBatchSize) {
                        // One row group per yield lets the browser skip distant
                        // batches without tracking thousands of layout boundaries.
                        const batch = chunks.slice(offset, offset + renderBatchSize);
                        const html = `<tbody class="chunk-batch" style="--lines:${batch.length}">${batch.map(renderChunk).join('')}</tbody>`;
                        if (fragment) { fragment.append(range.createContextualFragment(html)); }
                        else {
                            table.insertAdjacentHTML('beforeend', html);
                            syncPublishedFailures(offset, Math.min(offset + renderBatchSize, chunks.length));
                        }
                        if (offset + renderBatchSize < chunks.length) {
                            await yieldRender();
                            if (!isCurrentBook(snapshot.book_token)) { return cachedChunks; }
                            if (!isCurrentRead()) { return null; }
                        }
                    }
                    if (fragment) {
                        window._chunkPlayerObserver?.disconnect();
                        table.replaceChildren(table.tHead, fragment);
                        syncPublishedFailures(0, chunks.length);
                    }
                    cacheChunkSnapshot(chunks, refreshBook, snapshot);
                    table.inert = false;
                    for (const chunk of chunks) {
                        const draft = drafts.get(chunk.uid);
                        const row = draft && table.querySelector(`tr[data-id="${chunk.id}"]`);
                        if (!row) { continue; }
                        for (const saved of draft.controls) {
                            const field = row.querySelector(saved.selector);
                            if (!field) { continue; }
                            if (saved.dirty) {
                                if (saved.selector === 'select' && !Array.from(field.options).some(option => option.value === saved.value)) {
                                    const option = document.createElement('option');
                                    option.value = saved.value;
                                    option.textContent = t('core.editor.speaker-custom', '{name} (custom)', {name: saved.value});
                                    field.appendChild(option);
                                }
                                field.value = saved.value;
                                if (saved.selector === 'select') { renderChunkDeliveryNote(row, chunk); }
                            }
                            if (saved.focused) {
                                field.focus({preventScroll: true});
                                if (typeof saved.selectionStart === 'number' && field.setSelectionRange) {
                                    field.setSelectionRange(saved.selectionStart, saved.selectionEnd, saved.selectionDirection);
                                }
                            }
                        }
                        if (draft.expanded) { window.toggleChunkExpand(row.querySelector('.chunk-toggle-btn')); }
                    }
                    if (retainedChunk) {
                        const replacement = table.querySelector(`.chunk-audio[data-id="${retainedChunk.id}"]`);
                        if (replacement) {
                            playingAudio.dataset.id = String(retainedChunk.id);
                            playingAudio.setAttribute('onplay', `stopOthers(${retainedChunk.id})`);
                            playingAudio.addEventListener('loadedmetadata', () => {
                                if (refreshBook !== currentBookFilename || !playingAudio.isConnected) { return; }
                                playingAudio.currentTime = playbackTime;
                                void playingAudio.play().then(() => {
                                    if (refreshBook !== currentBookFilename || !playingAudio.isConnected) { playingAudio.pause(); }
                                }).catch(() => {
                                    showToast(t('editor.playback.resume-failed', 'The editor refreshed, but playback could not resume. Press Play on the chunk to continue listening.'), 'warning');
                                });
                            }, {once: true});
                            replacement.replaceWith(playingAudio);
                            playingAudio.load();
                        }
                    }
                    if (document.getElementById('chk-drift-only')?.checked) { applyDriftFilter(); }
                    if (window._chunkPlayerObserver) {
                        table.querySelectorAll('button.chunk-audio').forEach(button => window._chunkPlayerObserver.observe(button));
                    }
                } finally {
                    table.inert = false;
                    if (sameBook && document.activeElement === document.body && activeField?.isConnected
                            && isCurrentBook(snapshot.book_token) && table.contains(activeField)) {
                        activeField.focus({preventScroll: true});
                    }
                    table.setAttribute('aria-busy', 'false');
                }
            }

            window.renderEditorQualityInbox?.();

            // If any chunk is generating, poll (without full redraw). Once a
            // single-chunk render finishes, reload the saved-server clone
            // delivery state because the request may have observed a schema change.
            const pendingDelivery = window._pendingSingleChunkDeliveryRefresh;
            const pendingMatchesBook = !!(pendingDelivery
                && pendingDelivery.book === refreshBook
                && pendingDelivery.token === snapshot.book_token);
            const hasGeneratingChunk = chunks.some(c => c.status === 'generating');
            if (!isRenderingAll && hasGeneratingChunk) {
                scheduleGenerationChunkPoll(refreshBook, selectionEpoch);
            } else if (!isRenderingAll && (hadGeneratingChunk || pendingMatchesBook)) {
                finishRenderDeliveryRefresh();
            }

            return chunks;
        }

        function finishRenderDeliveryRefresh() {
            window._pendingSingleChunkDeliveryRefresh = null;
            window.refreshTtsExternalCloneDeliveryState?.();
        }

        function cacheChunkSnapshot(chunks, book, snapshot) {
            cachedChunks = chunks;
            chunkSnapshotBook = book;
            chunkSnapshotRevision = snapshot.revision;
            // Only a complete snapshot proves that a refused edit's UID is
            // gone. An index may now belong to a different line.
            if (snapshot.full && typeof failedChunkEdits !== 'undefined' && failedChunkEdits.size) {
                const presentUids = new Set(chunks.map(chunk => chunk.uid));
                for (const key of failedChunkEdits.keys()) {
                    const {bookToken, uid} = readChunkEditKey(key);
                    if (bookToken === snapshot.book_token && uid && !presentUids.has(uid)) {
                        failedChunkEdits.delete(key);
                    }
                }
            }
        }

        window.toggleChunkExpand = (btn) => {
            const row = btn.closest('tr');
            const expanding = !row.classList.contains('expanded');
            row.classList.toggle('expanded');

            row.querySelectorAll('.chunk-text, .chunk-instruct').forEach(ta => {
                if (expanding) {
                    // Auto-size to content
                    ta.style.height = 'auto';
                    ta.style.height = ta.scrollHeight + 'px';
                    ta.style.overflow = 'visible';
                } else {
                    // Collapse back to 2 rows
                    ta.style.height = '';
                    ta.style.overflow = '';
                }
            });

            // Show/hide pause_after control
            row.querySelectorAll('.chunk-pause-row').forEach(el => {
                if (expanding) {
                    el.classList.remove('d-none');
                    el.classList.add('d-flex');
                } else {
                    el.classList.remove('d-flex');
                    el.classList.add('d-none');
                }
            });
        };

        function captureChunkMutation(id) {
            const book = currentBookFilename;
            const token = chunkSnapshotBookToken;
            const uid = cachedChunks.find(chunk => chunk.id === id)?.uid;
            if (document.getElementById('chunks-table-body')?.getAttribute?.('aria-busy') === 'true') {
                throw new Error(t('editor.loading-wait', 'Wait for the Editor to finish loading before changing a line.'));
            }
            if (!token || !uid || chunkSnapshotBook !== book) {
                throw new Error('Reload the Editor before changing this row.');
            }
            return {
                query: new URLSearchParams({expected_book_token: token, expected_uid: uid}).toString(),
                uid, bookToken: token,
                isCurrent: () => book === currentBookFilename && token === chunkSnapshotBookToken
            };
        }

        window.clearSynthesisRecoveryWindows = async () => {
            const book = currentBookFilename;
            const token = chunkSnapshotBookToken;
            try {
                if (!token || chunkSnapshotBook !== book) {
                    throw new Error(t('editor.recovery.open-editor-first', 'Open Editor to load the current book before clearing recovery windows.'));
                }
                await API.post('/api/tts/recovery/clear', {expected_book_token: token});
                if (book === currentBookFilename && token === chunkSnapshotBookToken) {
                    showToast(t('editor.recovery.cleared', 'Retained recovery windows cleared. Saved takes were kept.'), 'success');
                }
            } catch (error) {
                showToast(describeApiError(error), 'error');
            }
        };

        window.differentTake = async (id) => {
            try {
                const context = captureChunkMutation(id);
                const row = cachedChunks.find(chunk => chunk.id === id);
                if (!row) { return; }
                await API.post(`/api/chunks/${id}?${context.query}`, {take: (row.take || 0) + 1});
                if (!context.isCurrent()) { return; }
                await loadChunks();
                await window.generateChunk(id);
            } catch (e) {
                showActionError(t('editor.take.change-failed', 'Failed to change take'), e, t('editor.take.change-failed-recovery', 'Refresh the Editor and check whether the take changed before retrying.'), "error");
            }
        };

        window.insertChunkAfter = async (id) => {
            try {
                const context = captureChunkMutation(id);
                await API.post(`/api/chunks/${id}/insert?${context.query}`, {});
                if (!context.isCurrent()) { return; }
                await loadChunks(true);
            } catch (e) {
                showActionError(t('editor.line.insert-failed', 'Failed to insert line'), e, t('editor.line.insert-failed-recovery', 'Refresh the Editor and check whether the new line exists before inserting again.'), "error");
            }
        };

        let _lastDeleted = null;
        const _deletedChunks = [];
        function renderDeleteUndo() {
            const button = document.getElementById('editor-undo-delete');
            const deleted = _deletedChunks.at(-1);
            _lastDeleted = deleted || null;
            if (!button) { return; }
            button.hidden = !deleted;
            if (deleted) {
                const count = _deletedChunks.length;
                if (pluralForm(count) === 'one') {
                    setUiMessage(button, 'editor.delete.undo-count-one', 'Undo last deletion ({count} deletion available)', {count});
                } else {
                    setUiMessage(button, 'editor.delete.undo-count-many', 'Undo last deletion ({count} deletions available)', {count});
                }
            }
        }
        let _undoToastSequence = 0;
        let _deleteChunkQueue = Promise.resolve();

        window.deleteChunk = async (id) => {
            try {
                const context = captureChunkMutation(id);
                const uid = cachedChunks.find(chunk => chunk.id === id).uid;
                const previous = _deleteChunkQueue;
                let release;
                _deleteChunkQueue = new Promise(resolve => { release = resolve; });
                try {
                    await previous;
                    if (!context.isCurrent()) { return; }
                    const currentId = cachedChunks.find(chunk => chunk.uid === uid)?.id;
                    const request = captureChunkMutation(currentId);
                    const res = await fetch(`/api/chunks/${currentId}?${request.query}`, { method: 'DELETE' });
                    await API._handleError(res);
                    const data = await res.json();
                    if (!context.isCurrent()) { return; }

                    // Store for undo
                    const toastId = 'toast-undo-' + Date.now() + '-' + (++_undoToastSequence);
                    _deletedChunks.push({ chunk: data.deleted, at_index: currentId, undo_token: data.undo_token, toastId, book: currentBookFilename, bookToken: chunkSnapshotBookToken });
                    if (_deletedChunks.length > 128) { _deletedChunks.shift(); }
                    renderDeleteUndo();

                    // Show toast with undo action
                    const container = document.getElementById('toast-container');
                    const wrapper = document.createElement('div');
                    wrapper.innerHTML = `
                        <div id="${toastId}" class="toast align-items-center text-white bg-warning border-0" role="alert">
                            <div class="d-flex">
                                <div class="toast-body text-dark"><span class="deleted-line-summary"></span>
                                    <a href="#" class="ms-2 fw-bold text-dark">${escapeHtml(t('editor.delete.undo', 'Undo'))}</a>
                                </div>
                                <button type="button" class="btn-close me-2 m-auto" data-bs-dismiss="toast" aria-label="${escapeHtml(t('core.toast.dismiss', 'Dismiss notification'))}"></button>
                            </div>
                        </div>`;
                    const el = wrapper.firstElementChild;
                    setUiMessage(el.querySelector('.deleted-line-summary'), 'editor.delete.summary', 'Line deleted ({speaker}: "{text}...")', {speaker: data.deleted.speaker, text: (data.deleted.text || '').substring(0, 40)});
                    setUiMessage(el.querySelector('a'), 'editor.delete.undo', 'Undo');
                    el.querySelector('a').addEventListener('click', (event) => {
                        event.preventDefault();
                        undoDeleteChunk(toastId);
                    });
                    container.appendChild(el);
                    const toast = new bootstrap.Toast(el, { delay: 8000 });
                    toast.show();
                    el.addEventListener('hidden.bs.toast', () => { el.remove(); });

                    await loadChunks(true);
                } finally {
                    release();
                }
            } catch (e) {
                showActionError(t('editor.line.delete-failed', 'Failed to delete line'), e, t('editor.line.delete-failed-recovery', 'Refresh the Editor and check whether the line was removed before deleting again. Use Undo if the completed deletion is still offered.'), "error");
            }
        };

        window.undoDeleteChunk = async (toastId = _lastDeleted?.toastId) => {
            if (!_lastDeleted || _lastDeleted.toastId !== toastId) {
                showToast(t('editor.delete.nothing', 'Nothing to undo'), 'warning');
                return;
            }

            const deleted = _lastDeleted;
            if (deleted.book !== currentBookFilename || deleted.bookToken !== chunkSnapshotBookToken) {
                _deletedChunks.length = 0;
                renderDeleteUndo();
                showToast(t('editor.delete.stale', 'Undo is unavailable because the book changed. Refresh the Editor.'), 'warning');
                return;
            }
            _deletedChunks.pop();
            _lastDeleted = null;
            const button = document.getElementById('editor-undo-delete');
            if (button) { button.disabled = true; }
            try {
                await API.post('/api/chunks/restore', {
                    chunk: deleted.chunk,
                    at_index: deleted.at_index,
                    undo_token: deleted.undo_token
                });

                // Dismiss the toast
                const el = document.getElementById(toastId);
                if (el) {
                    const toast = bootstrap.Toast.getInstance(el);
                    if (toast) { toast.hide(); }
                }

                showToast(t('editor.delete.restored', 'Line restored'), 'success');
                await loadChunks(true);
            } catch (e) {
                showActionError(t('editor.delete.undo-failed', 'Undo failed'), e, t('editor.delete.undo-failed-recovery', 'Refresh the Editor and check whether the deleted line was restored before using Undo again.'), "error");
            } finally {
                if (button) { button.disabled = false; }
                renderDeleteUndo();
            }
        };

        window.stopOthers = (id) => {
            if (isPlayingSequence) { return; } // Sequence player handles its own logic
            document.querySelectorAll('audio').forEach(audio => {
                if (audio.dataset.id != id) {
                    audio.pause();
                }
            });
        };

        window.playSequence = async () => {
            const sequenceEpoch = ++playbackSequenceEpoch;
            isPlayingSequence = true;
            clearTimeout(sequencePauseTimer);
            sequencePauseTimer = null;
            const isCurrentSequence = () => isPlayingSequence && sequenceEpoch === playbackSequenceEpoch;
            const btn = document.getElementById('btn-play-seq');
            btn.innerHTML = `<i class="fas fa-stop me-1"></i>${escapeHtml(t('editor.sequence.stop', 'Stop'))}`;
            btn.onclick = stopSequence;
            btn.classList.replace('btn-primary', 'btn-danger');

            let currentIndex = 0;
            let skippedCount = 0;
            let pausePlan = new Map();
            let trimPlan = new Map();
            let playableIds = null;
            let lastPlayedId = null;
            let lastPlayedEndedAt = null;
            let skippedSinceLastPlayed = false;
            try {
                const plan = await API.get('/api/chunks/playback_plan');
                if (!isCurrentSequence()) { return; }
                pausePlan = new Map(((plan && plan.pauses) || []).map(
                    row => [Number(row.chunk_id), Number(row.pause_ms)]));
                const trims = plan && Array.isArray(plan.trims) ? plan.trims : null;
                trimPlan = new Map((trims || []).filter(row => row
                    && Number.isFinite(Number(row.chunk_id))
                    && Number.isFinite(Number(row.start_ms))
                    && Number.isFinite(Number(row.end_ms))
                    && Number(row.end_ms) > Number(row.start_ms)).map(row => [Number(row.chunk_id), {
                    start_ms: Number(row.start_ms),
                    end_ms: Number(row.end_ms)}]));
                // An explicit empty trim list means nothing decodable is
                // playable. Only an older payload without trims falls open.
                playableIds = trims ? new Set(trimPlan.keys()) : null;
            } catch (error) {
                if (!isCurrentSequence()) { return; }
                console.error('Playback timing plan failed:', error);
                showActionError(t('editor.playback.timing-failed', 'Could not load playback timing'), error, t('editor.playback.timing-failed-recovery', 'Check the reported error and your connection, then try playing the sequence again.'), 'warning');
                stopSequence();
                return;
            }

            const getAudioId = (audio) => {
                const direct = audio.dataset && audio.dataset.id;
                if (direct !== undefined && direct !== null && direct !== '') {
                    return Number(direct);
                }
                const row = audio.closest('tr');
                return row && row.dataset ? Number(row.dataset.id) : NaN;
            };
            const getTrim = (chunkId) => trimPlan.get(chunkId) || null;
            const isPlayable = (audio) => {
                if (!getChunkPlayerSource(audio)) { return false; }
                const chunkId = getAudioId(audio);
                return playableIds === null || playableIds.has(chunkId);
            };
            const fetchGap = async (fromId, toId) => {
                if (!Number.isFinite(fromId) || !Number.isFinite(toId)) { return 0; }
                try {
                    const response = await API.get(
                        `/api/chunks/playback_gap?from_id=${fromId}&to_id=${toId}`);
                    const pause = Number(response && response.pause_ms);
                    return Number.isFinite(pause) && pause > 0 ? pause : 0;
                } catch (error) {
                    console.error('Playback gap lookup failed:', error);
                    return 0;
                }
            };
            const schedule = (delay, callback) => {
                if (delay > 0) {
                    sequencePauseTimer = setTimeout(() => {
                        sequencePauseTimer = null;
                        if (isCurrentSequence()) { callback(); }
                    }, delay);
                } else {
                    callback();
                }
            };
            const scheduleGap = (delay, callback) => {
                // The gap starts when the previous chunk ended, not when this
                // one became ready or when a failed play attempt returned.
                const elapsed = lastPlayedEndedAt === null
                    ? 0 : Math.max(0, Date.now() - lastPlayedEndedAt);
                const remaining = Number.isFinite(Number(delay))
                    ? Math.max(0, Number(delay) - elapsed) : 0;
                schedule(remaining, callback);
            };
            const finish = () => {
                stopSequence();
                if (skippedCount > 0) {
                    showToast(t('editor.sequence.finished', 'Play Sequence finished - {count} chunk(s) skipped due to playback errors', {count: skippedCount}), 'warning');
                }
            };
            const startAudio = (audio, chunkId) => {
                if (typeof audio._clearSequenceAttempt === 'function') {
                    audio._clearSequenceAttempt();
                }
                const trim = getTrim(chunkId);
                const startMs = trim && Number.isFinite(trim.start_ms) ? trim.start_ms : 0;
                // Always reset, including a zero trim start: a word-timing
                // seek or an inline preview may have left this element
                // mid-clip.
                try { audio.currentTime = startMs / 1000; } catch (error) {}
                let advanced = false;
                let trimTimer = null;
                const clearAttempt = () => {
                    if (trimTimer !== null) {
                        clearTimeout(trimTimer);
                        trimTimer = null;
                    }
                    audio.onended = null;
                    audio.onerror = null;
                    audio.ontimeupdate = null;
                    if (audio._clearSequenceAttempt === clearAttempt) {
                        delete audio._clearSequenceAttempt;
                    }
                };
                audio._clearSequenceAttempt = clearAttempt;
                const advanceOnce = (isSkip) => {
                    if (advanced || !isCurrentSequence()) { return; }
                    advanced = true;
                    clearAttempt();
                    if (isSkip) {
                        skippedCount++;
                        skippedSinceLastPlayed = true;
                    } else {
                        lastPlayedId = chunkId;
                        lastPlayedEndedAt = Date.now();
                        skippedSinceLastPlayed = false;
                    }
                    currentIndex++;
                    playNext();
                };
                if (trim && Number.isFinite(trim.end_ms)) {
                    const stopAtTrimEnd = () => {
                        if (!advanced && isCurrentSequence()
                                && audio.currentTime * 1000 >= trim.end_ms - 15) {
                            try { audio.pause(); } catch (error) {}
                            advanceOnce(false);
                        }
                    };
                    audio.ontimeupdate = stopAtTrimEnd;
                    // timeupdate is only ~4 Hz; schedule the canonical end too
                    // so the kept tail is not left audible.
                    const remaining = trim.end_ms - startMs;
                    if (remaining > 0) {
                        trimTimer = setTimeout(() => {
                            trimTimer = null;
                            if (!advanced && isCurrentSequence() && !audio.paused) {
                                stopAtTrimEnd();
                            }
                        }, remaining + 10);
                    }
                }
                audio.onended = () => advanceOnce(false);
                audio.onerror = () => {
                    console.error('Audio error, skipping');
                    advanceOnce(true);
                };
                const playPromise = audio.play();
                if (playPromise !== undefined) {
                    playPromise.catch(e => {
                        console.error('Play failed (empty or skipped):', e);
                        advanceOnce(true);
                    });
                }
            };
            const playNext = () => {
                if (!isCurrentSequence()) { return; }
                const audios = Array.from(document.querySelectorAll('.chunk-audio'));
                while (currentIndex < audios.length && !isPlayable(audios[currentIndex])) {
                    if (getChunkPlayerSource(audios[currentIndex])) {
                        skippedCount++;
                        skippedSinceLastPlayed = true;
                    }
                    currentIndex++;
                }
                if (currentIndex >= audios.length) { finish(); return; }
                const audio = ensureChunkAudio(audios[currentIndex]);
                const chunkId = getAudioId(audio);
                const tr = audio.closest('tr');
                document.querySelectorAll('tr').forEach(r => r.classList.remove('table-primary'));
                tr.classList.add('table-primary');
                scrollEditorChunkRowIntoView(tr);

                const ready = () => {
                    if (!isCurrentSequence()) { return; }
                    const apply = () => {
                        if (isCurrentSequence()) { startAudio(audio, chunkId); }
                    };
                    if (lastPlayedId === null) { apply(); return; }
                    if (!skippedSinceLastPlayed) {
                        scheduleGap(Number(pausePlan.get(lastPlayedId)) || 0, apply);
                        return;
                    }
                    fetchGap(lastPlayedId, chunkId).then(delay => {
                        if (isCurrentSequence()) { scheduleGap(delay, apply); }
                    });
                };
                if (typeof audio.addEventListener === 'function'
                        && audio.readyState !== undefined && audio.readyState < 3) {
                    let readyTimer = null;
                    let settled = false;
                    function clearReady() {
                        audio.removeEventListener('canplay', onReady);
                        audio.removeEventListener('error', onError);
                        if (readyTimer !== null) {
                            clearTimeout(readyTimer);
                            readyTimer = null;
                        }
                        if (audio._clearSequenceAttempt === clearReady) {
                            delete audio._clearSequenceAttempt;
                        }
                    }
                    function skipUnready() {
                        if (settled) { return; }
                        settled = true;
                        clearReady();
                        if (!isCurrentSequence()) { return; }
                        skippedCount++;
                        skippedSinceLastPlayed = true;
                        currentIndex++;
                        playNext();
                    }
                    function onReady() {
                        if (settled) { return; }
                        settled = true;
                        clearReady();
                        if (isCurrentSequence()) { ready(); }
                    }
                    function onError() {
                        skipUnready();
                    }
                    audio.addEventListener('canplay', onReady);
                    audio.addEventListener('error', onError);
                    audio._clearSequenceAttempt = clearReady;
                    readyTimer = setTimeout(skipUnready, SEQUENCE_READY_TIMEOUT_MS);
                    if (audio.preload !== 'auto' || audio.networkState === undefined || audio.networkState === 0) {
                        audio.preload = 'auto';
                        try { audio.load(); } catch (error) {}
                    }
                } else {
                    ready();
                }
            };

            playNext();
        };

        window.stopSequence = () => {
            clearTimeout(sequencePauseTimer);
            sequencePauseTimer = null;
            playbackSequenceEpoch++;
            isPlayingSequence = false;
            document.querySelectorAll('audio').forEach(a => {
                if (typeof a._clearSequenceAttempt === 'function') {
                    try { a._clearSequenceAttempt(); } catch (error) {}
                }
                delete a._clearSequenceAttempt;
                a.pause();
                a.currentTime = 0;
                a.onended = null;
                a.onerror = null;
                a.ontimeupdate = null;
            });
            document.querySelectorAll('tr').forEach(r => r.classList.remove('table-primary'));

            const btn = document.getElementById('btn-play-seq');
            if (btn) {
                btn.innerHTML = `<i class="fas fa-play me-1"></i>${escapeHtml(t('editor.toolbar.play-sequence', 'Play Sequence'))}`;
                btn.onclick = playSequence;
                btn.classList.replace('btn-danger', 'btn-primary');
            }
        };

        window.retirePlaybackSequence = () => {
            if (isPlayingSequence) { stopSequence(); }
        };

        const pendingChunkEdits = new Map();
        const failedChunkEdits = new Map();
        const queuedChunkEdits = new Map();
        let chunkEditsRevision = 0;
        let chunkEditOrder = 0;

        // A numeric row id is reused after a reorder or a book switch, and the
        // same uid can move to a different index. Work and failures are owned
        // by the stable book token + uid (with the field kept in the failure
        // map), never by the transient index.
        function chunkEditKey(uid, bookToken) {
            return JSON.stringify([bookToken, uid]);
        }

        function readChunkEditKey(key) {
            if (typeof key !== 'string') { return {bookToken: null, uid: null, id: Number(key)}; }
            try {
                const [bookToken, uid, id] = JSON.parse(key);
                return {bookToken, uid, id};
            } catch (error) {
                return {bookToken: null, uid: null, id: Number(key)};
            }
        }

        function isRelevantChunkEditKey(key, bookToken = chunkSnapshotBookToken, uids = null) {
            const owner = readChunkEditKey(key);
            return owner.bookToken === null || (owner.bookToken === bookToken && (!uids || uids.has(owner.uid)));
        }

        function getCurrentChunkEditRow(id, uid, bookToken) {
            if (bookToken !== chunkSnapshotBookToken) { return null; }
            const row = document.querySelector(`#chunks-table-body tr[data-id="${id}"]`);
            return row?.dataset.uid === uid && row?.dataset.bookToken === bookToken ? row : null;
        }

        function getFailedChunkEntries(key) {
            const entry = failedChunkEdits.get(key);
            if (!entry) { return []; }
            if (entry.failures instanceof Map) { return Array.from(entry.failures.values()); }
            return [{error: entry.error || entry, fields: entry.field ? String(entry.field).split(', ') : []}];
        }

        function isCurrentChunkEditRow(id, uid, bookToken) {
            return !!getCurrentChunkEditRow(id, uid, bookToken)
                && cachedChunks.find(chunk => chunk.id === id && chunk.uid === uid)?.uid === uid;
        }

        function getFailedChunkEdits() {
            return Array.from(failedChunkEdits.entries(), ([key, entry]) => {
                if (!isRelevantChunkEditKey(key)) { return null; }
                const {uid} = readChunkEditKey(key);
                // The line number follows the uid in the *current* snapshot,
                // not the index captured when the save was first refused.
                const current = typeof cachedChunks !== 'undefined' && Array.isArray(cachedChunks)
                    ? cachedChunks.find(chunk => chunk.uid === uid) : null;
                const failures = getFailedChunkEntries(key);
                return {
                    line: (current ? current.id : (entry?.id ?? 0)) + 1,
                    field: Array.from(new Set(failures.flatMap(failure => failure.fields || []))).join(', '),
                    reason: failures[0]?.error?.message || String(failures[0]?.error || ''),
                };
            }).filter(Boolean);
        }

        function getEditorFailedEditsSummary() {
            const failed = getFailedChunkEdits();
            if (!failed.length) { return ''; }
            const first = failed[0];
            return failed.length === 1
                ? t('editor.integrity.save-failed-one', 'Line {line} failed to save — {reason}', {line: first.line, reason: first.reason})
                : t('editor.integrity.save-failed', '{count} line edits failed to save — {reason}', {count: failed.length, reason: first.reason});
        }
        window.getEditorFailedEditsSummary = getEditorFailedEditsSummary;

        function setFailedChunkEdits(key, id, uid, bookToken, fields, error, order) {
            let entry = failedChunkEdits.get(key);
            if (!(entry?.failures instanceof Map)) {
                entry = {failures: new Map(), error, field: '', id, uid, bookToken};
                failedChunkEdits.set(key, entry);
            }
            for (const field of fields) { entry.failures.set(field, {error, fields, order}); }
            entry.error = error;
            entry.field = Array.from(entry.failures.keys()).join(', ');
        }

        function clearFailedChunkEdits(key, fields, order) {
            const entry = failedChunkEdits.get(key);
            if (!entry) { return; }
            if (!(entry.failures instanceof Map)) {
                const recorded = String(entry.field || '').split(', ').filter(Boolean);
                if (!recorded.length || recorded.some(field => fields.includes(field))) { failedChunkEdits.delete(key); }
                return;
            }
            for (const field of fields) {
                const failure = entry.failures.get(field);
                if (failure && failure.order <= order) { entry.failures.delete(field); }
            }
            if (!entry.failures.size) { failedChunkEdits.delete(key); return; }
            entry.field = Array.from(entry.failures.keys()).join(', ');
            entry.error = entry.failures.values().next().value.error;
        }

        // The red marker is derived, never set directly: an unrelated field
        // settling or a full redraw must not hide a still-outstanding failure.
        function syncChunkRowFailureMarker(row, key) {
            if (!row?.classList) { return; }
            const failed = getFailedChunkEntries(key).length > 0;
            if (typeof row.classList.toggle === 'function') { row.classList.toggle('text-danger', failed); }
            else if (failed && typeof row.classList.add === 'function') { row.classList.add('text-danger'); }
            else if (!failed && typeof row.classList.remove === 'function') { row.classList.remove('text-danger'); }
        }

        function applyChunkEdits(id, data) {
            const row = document.querySelector(`#chunks-table-body tr[data-id="${id}"]`);
            const uid = row?.dataset.uid;
            const bookToken = row?.dataset.bookToken;
            if (!uid || !bookToken) { throw new Error('Reload the Editor before saving this row.'); }
            const key = chunkEditKey(uid, bookToken);
            const query = new URLSearchParams({expected_book_token: bookToken, expected_uid: uid}).toString();
            const previous = pendingChunkEdits.get(key);
            const captured = JSON.parse(JSON.stringify(data));
            const fields = Object.keys(captured);
            if (fields.includes('speaker')) {
                renderChunkDeliveryNote(row, cachedChunks.find(chunk => chunk.uid === uid));
            }
            chunkEditsRevision++;
            const order = ++chunkEditOrder;
            let intents = queuedChunkEdits.get(key);
            if (!intents) { intents = new Map(); queuedChunkEdits.set(key, intents); }
            intents.set(order, captured);
            invalidateEditorIntegrity('Edits awaiting save');
            window.markEditorReviewStale?.();
            const request = (async () => {
                if (previous) { await previous.catch(() => {}); }
                try {
                    const rowsAtPost = cachedChunks;
                    const saved = await API.post(`/api/chunks/${id}?${query}`, captured);
                    if (!isCurrentChunkEditRow(id, uid, bookToken)) { return; }
                    const newerRows = rowsAtPost !== cachedChunks;
                    cachedChunks = cachedChunks.map(chunk => {
                        if (chunk.id !== id || chunk.uid !== uid) { return chunk; }
                        const next = {...chunk, ...captured};
                        if (fields.includes('speaker') && !(newerRows && chunk.speaker === saved?.speaker)) {
                            next.clone_ignores_delivery = saved?.clone_ignores_delivery === true;
                        }
                        if (saved && typeof saved === 'object') {
                            // Only the confirmed reply may change cached state.
                            // Queued field drafts stay in the DOM until their own
                            // POST succeeds, so a full redraw keeps showing them.
                            for (const field of [...fields, 'status', 'error', 'audio_path', 'audio_revision', 'drift']) {
                                if (Object.prototype.hasOwnProperty.call(saved, field)) { next[field] = saved[field]; }
                            }
                        }
                        return next;
                    });
                    // The server can normalize an edit without changing its revision.
                    chunkSnapshotRevision = null;
                    clearFailedChunkEdits(key, fields, order);
                    const activeRow = getCurrentChunkEditRow(id, uid, bookToken);
                    syncChunkRowFailureMarker(activeRow, key);
                    const confirmed = cachedChunks.find(chunk => chunk.id === id && chunk.uid === uid);
                    if (confirmed && activeRow && typeof updateChunkRow === 'function') { updateChunkRow(confirmed); }
                    if (fields.includes('speaker')) {
                        // A concurrent cast refresh or earlier poll can finish on either side of this ACK.
                        if (chunkRefreshPromise) { chunkRefreshAgain = true; }
                        else if (newerRows) { window.refreshEditorForVoiceChange?.(); }
                    }
                } catch (error) {
                    // A refusal belongs to the saved UID even if it moved.
                    // A different book or a removed UID has no row to mark.
                    if (bookToken !== chunkSnapshotBookToken) { return; }
                    const current = cachedChunks.find(chunk => chunk.uid === uid);
                    if (!current) { return; }
                    setFailedChunkEdits(key, current.id, uid, bookToken, fields, error, order);
                    const activeRow = getCurrentChunkEditRow(current.id, uid, bookToken);
                    syncChunkRowFailureMarker(activeRow, key);
                    throw error;
                } finally {
                    intents.delete(order);
                    if (!intents.size) { queuedChunkEdits.delete(key); }
                }
            })();
            pendingChunkEdits.set(key, request);
            request.finally(() => {
                if (pendingChunkEdits.get(key) === request) { pendingChunkEdits.delete(key); }
                window.renderEditorLineInspector?.();
                void refreshEditorIntegrity();
            }).catch(() => {});
            return request;
        }

        function isEditorEditPending() {
            const currentBook = typeof chunkSnapshotBookToken === 'undefined' ? null : chunkSnapshotBookToken;
            const inBook = key => {
                if (typeof key !== 'string') { return true; }
                try { return currentBook === null || JSON.parse(key)[0] === currentBook; }
                catch (error) { return true; }
            };
            return Array.from(pendingChunkEdits.keys()).some(inBook)
                || Array.from(failedChunkEdits.keys()).some(inBook);
        }

        async function flushChunkEdits() {
            return flushChunkEditsFor(chunkSnapshotBookToken);
        }

        async function flushChunkEditsFor(bookToken, uids = null) {
            while (true) {
                const pending = Array.from(pendingChunkEdits.entries())
                    .filter(([key]) => isRelevantChunkEditKey(key, bookToken, uids))
                    .map(([, request]) => request);
                if (!pending.length) { break; }
                await Promise.allSettled(pending);
            }
            const failure = Array.from(failedChunkEdits.entries())
                .find(([key]) => isRelevantChunkEditKey(key, bookToken, uids));
            if (failure) { throw failure[1].error; }
        }

        async function ensureEditorRenderSnapshot() {
            // Pin the book for the whole barrier. Another book can become
            // active while A's writes are still in flight; its pending save
            // must not be mistaken for A's, and its snapshot must never be
            // returned as A's.
            const bookToken = chunkSnapshotBookToken;
            const stillCurrent = () => chunkSnapshotBookToken === bookToken;
            const refuse = () => { throw new Error(t('safety.core.editor.restart-render', 'Active book changed; restart rendering for the current book.')); };
            while (true) {
                if (!stillCurrent()) { refuse(); }
                // Includes the focused textarea whose onchange has not fired yet.
                await Promise.all(Array.from(document.querySelectorAll('#chunks-table-body tr[data-id]'))
                    .filter(row => row.dataset.bookToken === bookToken)
                    .map(row => saveRowEdits(Number(row.dataset.id), true)));
                if (!stillCurrent()) { refuse(); }
                await flushChunkEditsFor(bookToken);
                if (!stillCurrent()) { refuse(); }
                const revision = chunkEditsRevision;
                const chunks = await API.get('/api/chunks');
                if (!stillCurrent()) { refuse(); }
                if (revision === chunkEditsRevision) { return chunks; }
            }
        }

        function getEditorFieldValue(field, value, saved) {
            // Textareas expose CRLF and CR as LF. An unchanged visible value
            // must retain the saved bytes, including during a render barrier.
            if ((field === 'text' || field === 'instruct') && typeof saved === 'string'
                    && value === saved.replace(/\r\n?/g, '\n')) { return saved; }
            return value;
        }

        window.suggestChunkGap = async (id, button) => {
            button.disabled = true;
            try {
                await ensureEditorRenderSnapshot();
                const target = captureChunkMutation(id);
                const url = `/api/chunks/${id}/gap_suggestion?${target.query}`;
                const suggestion = await API.get(url);
                if (!target.isCurrent()) { throw new Error(t('safety.core.editor.book-changed', 'Active book changed; request a new suggestion.')); }
                if (suggestion.pause_after === null) {
                    showToast(t('core.editor.no-gap', 'No suggested gap here. Existing explicit pauses are kept.'), 'info');
                    return;
                }
                if (!await showConfirm(formatUiSafetyText('safety.core.editor.apply-gap', 'Set pause after this line to {pause} ms? Uses NARRATOR as the narrator. Speech, delivery instructions and takes stay unchanged.', {pause: suggestion.pause_after}), {title: t('safety.core.editor.apply-gap.title', 'Apply suggested gap?'), actionLabel: t('core.editor.apply-gap', 'Apply gap')})) { return; }
                await flushChunkEditsFor(target.bookToken, new Set([target.uid]));
                if (!target.isCurrent()) { throw new Error(t('safety.core.editor.book-changed', 'Active book changed; request a new suggestion.')); }
                await API.post(url, {expected_revision: suggestion.revision});
                if (!target.isCurrent()) { return; }
                await loadChunks();
                showToast(t('core.editor.gap-saved', 'Gap saved. Re-export to update joined audio; no speech regeneration needed.'), 'success');
            } catch (error) {
                showActionError(t('core.editor.suggest-gap-action', 'Suggest gap'), error);
            } finally {
                button.disabled = false;
            }
        };

        window.updateChunk = async (id, field, value) => {
            try {
                const data = {};
                data[field] = value;
                await applyChunkEdits(id, data);
                // Don't reload entire table to preserve focus, but maybe update status badge if needed
                // For now, next loadChunks will show updated status (pending)
            } catch (e) {
                console.error("Update failed", e);
                showActionError(t('core.editor.save-line-failed', 'Could not save this line'), e,
                    t('core.editor.save-line-recovery', 'Fix the reported problem, then edit and save the line again. Reload the Editor if it keeps refusing.'));
            }
        };

        // Save all pending edits from a row before generation
        async function saveRowEdits(id, changedOnly = false) {
            const tr = document.querySelector(`tr[data-id="${id}"]`);
            if (!tr) { return; }

            const inputs = tr.querySelectorAll('input, textarea, select');
            const data = {};
            const editKey = chunkEditKey(tr.dataset.uid, tr.dataset.bookToken);
            const cached = cachedChunks.find(chunk => chunk.id === id && chunk.uid === tr.dataset.uid);

            inputs.forEach(input => {
                const changeHandler = input.getAttribute('onchange');
                if (changeHandler) {
                    // Extract field name from onchange="updateChunk(id, 'field', this.value)"
                    const match = changeHandler.match(/updateChunk\(\d+,\s*'(\w+)'/);
                    if (match) {
                        data[match[1]] = getEditorFieldValue(match[1], input.value, cached?.[match[1]]);
                    }
                }
            });

            // Coerce pause_after: empty string means clear the override
            if ('pause_after' in data) {
                data.pause_after = data.pause_after === '' ? null : parseInt(data.pause_after);
            }

            if (changedOnly && !pendingChunkEdits.has(editKey) && !failedChunkEdits.has(editKey)) {
                if (cached) {
                    for (const field of Object.keys(data)) {
                        const saved = field === 'pause_after' ? (cached[field] ?? null) : (cached[field] ?? '');
                        if (data[field] === saved) { delete data[field]; }
                    }
                }
            }

            // Save all fields at once
            if (Object.keys(data).length > 0) {
                console.log(`Saving chunk ${id} with data:`, data);
                await applyChunkEdits(id, data);
                console.log(`Chunk ${id} saved successfully`);
            }
        }

        window.generateChunk = async (id) => {
            try {
                const book = currentBookFilename;
                const selectionEpoch = window._bookSelectionEpoch;
                const context = captureChunkMutation(id);
                // First, save any pending edits in this row
                await saveRowEdits(id);
                if (!context.isCurrent()) { throw new Error(t('safety.core.editor.restart-render', 'Active book changed; restart rendering for the current book.')); }

                // Skip empty lines
                const tr = document.querySelector(`tr[data-id="${id}"]`);
                if (tr) {
                    const textArea = tr.querySelector('.chunk-text');
                    if (textArea && !textArea.value.trim()) {
                        showToast(t('core.editor.empty-line', 'Cannot generate audio for an empty line'), 'error');
                        return;
                    }
                }

                // Optimistic UI update
                if (tr) {
                    const statusBadge = tr.querySelector('.badge');
                    if (statusBadge) {
                        statusBadge.className = 'badge bg-warning chunk-status-label';
                        statusBadge.setAttribute?.('data-status', 'generating');
                        statusBadge.innerText = typeof chunkStatusLabel === 'function' ? chunkStatusLabel('generating') : t('core.editor.status.generating', 'generating');
                    }

                    // Replace button with progress bar
                    const container = tr.querySelector('.d-flex');
                    const btn = container.querySelector('button');
                    if (btn) {
                        // Same indeterminate per-line bar as updateChunkRow's.
                         const progressBar = document.createElement('div');
                         progressBar.className = 'tp tp-dither tp-sm tp-indeterminate';
                         progressBar.style.width = '100px';
                         progressBar.innerHTML = `<span class="tp-label" role="status" aria-label="${escapeHtml(t('core.editor.generating-aria', 'Generating audio'))}">${escapeHtml(t('core.editor.generating', 'Generating…'))}</span>`;
                         container.replaceChild(progressBar, btn);
                    }
                }

                await API.post(`/api/chunks/${id}/generate?${context.query}`, {});
                window._pendingSingleChunkDeliveryRefresh = {book, token: context.bookToken};

                // Start polling with incremental updates (no full redraw)
                scheduleGenerationChunkPoll(book, selectionEpoch, 1000);
            } catch (e) {
                showActionError(t('core.editor.generate-failed', 'Failed to start generation'), e, t('core.editor.generate-recovery', 'Check the audio task status and the line audio before starting again. If refused, review the selected voice and TTS configuration.'), "error");
                loadChunks(true); // Revert UI with full redraw
            }
        };

        window.cancelRender = async (skipApi = false) => {
            isRenderingAll = false;
            window._stopEditorBatchPoll?.();
            window._stopEditorBatchPoll = null;
            document.getElementById('btn-batch-fast').style.display = 'inline-block';
            document.getElementById('btn-regen-all').style.display = 'inline-block';
            document.getElementById('btn-cancel-render').style.display = 'none';
            if (!skipApi) {
                // The batch poll has ended, but its worker may still be running.
                scheduleGenerationChunkPoll(currentBookFilename, window._bookSelectionEpoch);
                await cancelTask('/api/cancel_audio', { onSuccess: async () => {
                    const byId = new Map(cachedChunks.map(chunk => [String(chunk.id), chunk]));
                    document.querySelectorAll('#chunks-table-body tr.table-info').forEach(row => {
                        const chunk = byId.get(row.dataset.id);
                        if (chunk) { updateChunkRow(chunk); }
                        row.classList.remove('table-info');
                    });
                    await loadChunks(false);
                } });
            }
        };

        window.startRender = (regenerateAll = false, repairPreview = null) => {
            const mode = document.getElementById('tts-mode').value;
            if (mode === 'external') {
                return renderAll(regenerateAll, repairPreview);
            } else {
                return renderBatchFast(regenerateAll, repairPreview);
            }
        };

        // Shared by renderAll/renderBatchFast - identical except the endpoint
        // and how each one's response describes what it started (the two
        // endpoints return different fields, so that can't be a static
        // template). See FIXED.md F-065.
        async function _runBatchRender(endpoint, regenerateAll, { label, describeStart, repairPreview = null }) {
            const batchBook = currentBookFilename;
            const batchToken = chunkSnapshotBookToken;
            let rowsMarked = false;
            let dispatched = false;
            isRenderingAll = true;
            document.getElementById('btn-batch-fast').style.display = 'none';
            document.getElementById('btn-regen-all').style.display = 'none';
            document.getElementById('btn-cancel-render').style.display = 'inline-block';

            try {
                if (!batchToken || chunkSnapshotBook !== batchBook) { throw new Error(t('core.editor.reload-before-render', 'Reload the Editor before rendering.')); }
                const chunks = await ensureEditorRenderSnapshot();
                await refreshDeliveryReview();
                // A chapter selection without regenerate renders only its pending
                // lines (#1921); repair and Regenerate All replace what they select.
                const selectRows = rows => (repairPreview ? getEditorRepairSelection(rows, repairPreview) : rows)
                    .filter(c => regenerateAll || isChunkPendingRender(c));
                let toProcess = selectRows(chunks)
                    .filter(c => c.text && c.text.trim());

                if (toProcess.length === 0) {
                    showToast(t('core.editor.no-renderable', 'No non-empty chunks to render!'), 'warning');
                    cancelRender(true);
                    return false;
                }

                if (regenerateAll) {
                    const confirmBody = repairPreview
                        ? formatUiSafetyText('safety.core.editor.regenerate-selection', 'Regenerate these {count} selected lines? Existing audio for this selection will be replaced.', {count: toProcess.length})
                        : formatUiSafetyText('safety.core.editor.regenerate-all', 'Regenerate all {count} non-empty chunks? This will replace existing audio.', {count: toProcess.length});
                    if (!await showConfirm(confirmBody, {title: repairPreview ? t('safety.core.editor.regenerate-selection.title', 'Replace selected audio?') : t('safety.core.editor.regenerate-all.title', 'Replace all rendered audio?'), actionLabel: repairPreview ? t('core.editor.regenerate-selection', 'Regenerate selection') : t('core.editor.regenerate-all', 'Regenerate all'), danger: true})) {
                        cancelRender(true);
                        return false;
                    }
                    // Re-fetch after the user confirms - showConfirm only
                    // resolves on a click, so server-side chunk state can
                    // have changed in the meantime (e.g. another tab
                    // finished a chunk). Using the pre-confirm snapshot here
                    // could send indices for chunks that already moved on.
                    const freshChunks = await ensureEditorRenderSnapshot();
                    toProcess = selectRows(freshChunks).filter(c => c.text && c.text.trim());
                }

                if (batchBook !== currentBookFilename || batchToken !== chunkSnapshotBookToken) {
                    throw new Error(t('safety.core.editor.restart-render', 'Active book changed; restart rendering for the current book.'));
                }
                rowsMarked = true;
                // Mark all chunks as generating in UI
                const indices = toProcess.map(c => c.id);
                const selectedUids = new Map(toProcess.map(chunk => [chunk.id, chunk.uid]));
                for (const id of indices) {
                    const tr = document.querySelector(`tr[data-id="${id}"]`);
                    if (tr) {
                        tr.classList.add('table-info');
                        const badge = tr.querySelector('.badge');
                        if (badge) {
                            badge.className = 'badge bg-warning chunk-status-label';
                            badge.setAttribute?.('data-status', 'generating');
                            badge.innerText = typeof chunkStatusLabel === 'function' ? chunkStatusLabel('generating') : t('core.editor.status.generating', 'generating');
                        }
                    }
                }

                const response = await API.post(endpoint, {
                    indices, expected_book_token: batchToken,
                    expected_uids: toProcess.map(chunk => chunk.uid),
                    ...(repairPreview ? {expected_repair_revision: repairPreview.repair_revision} : {})
                });
                dispatched = true;
                console.log(`${label} started: ${describeStart(response)}`);
                // Cancel can arrive before the server admits the batch.
                if (!isRenderingAll) {
                    scheduleGenerationChunkPoll(batchBook, window._bookSelectionEpoch);
                    return dispatched;
                }

                // Poll for completion via the shared engine - gets the
                // staleness guard and bounded-retry-then-toast behavior every
                // other poller in this file already has, instead of a 9th
                // bespoke setInterval loop with console-only error handling.
                let stopPoll = null;
                const ownsPoll = () => isRenderingAll && window._stopEditorBatchPoll === stopPoll;
                stopPoll = _startPolling('render_batch', async () => {
                    try {
                        const audio = await API.get('/api/status/audio', {timeoutMs: 10000});
                        if (!ownsPoll()) { return; }
                        if (typeof audio.running !== 'boolean') { throw new Error(t('core.audio.status-unavailable', 'Audio task status is unavailable.')); }
                        const chunks = await ensureChunkRefresh(false, {timeoutMs: 10000});
                        if (!ownsPoll()) { return; }
                        // Each finished row would flash the review stale, then saved.
                        if (!audio.running) { window.refreshEditorReview?.({background: true}); }
                        return { audio, chunks };
                    } catch (error) {
                        if (!ownsPoll()) { return; }
                        invalidateEditorIntegrity();
                        window.markEditorReviewStale?.();
                        throw error;
                    }
                }, {
                    intervalMs: 2000,
                    doneCheck: updated => !isRenderingAll || (!updated.audio.running && !updated.audio.ownership_unconfirmed),
                    onDone: async (updated) => {
                        if (!isRenderingAll) { return; }
                        document.querySelectorAll('tr').forEach(r => r.classList.remove('table-info'));
                        cancelRender(true);
                        finishRenderDeliveryRefresh();

                        if (batchBook !== currentBookFilename || batchToken !== chunkSnapshotBookToken) {
                            showToast(t('safety.core.editor.previous-book', 'Render finished for a previous book. Open that book to check its audio.'), 'warning');
                            return;
                        }
                        const selected = updated.chunks.filter(chunk => indices.includes(chunk.id)
                            && selectedUids.get(chunk.id) === chunk.uid);
                        const outcome = getBatchOutcome(selected, indices.length);
                        const message = outcome.complete
                            ? t('core.editor.batch.complete', 'Batch complete: {completed} succeeded, {failed} failed, {cancelled} cancelled, {unfinished} unfinished', {completed: outcome.completed, failed: outcome.failed, cancelled: outcome.cancelled, unfinished: outcome.unfinished})
                            : t('core.editor.batch.incomplete', 'Batch incomplete: {completed} succeeded, {failed} failed, {cancelled} cancelled, {unfinished} unfinished', {completed: outcome.completed, failed: outcome.failed, cancelled: outcome.cancelled, unfinished: outcome.unfinished});
                        showToast(message, outcome.complete ? 'success' : 'warning');
                        if (outcome.completed > 0) {
                            runDriftCheck(selected.filter(chunk => chunk.status === 'done').map(chunk => chunk.id));
                        }
                        if (typeof window.refreshEditorChapterMap === 'function') { window.refreshEditorChapterMap(); }
                    },
                });
                window._stopEditorBatchPoll = stopPoll;
                return dispatched;

            } catch (e) {
                console.error(`${label} error:`, e);
                showActionError(t('core.editor.batch-failed', 'Error during batch rendering'), e, t('core.editor.batch-recovery', 'Check the audio task status and refreshed chunks before starting another render; some audio may already have been generated.'), "error");
                cancelRender(true);
                if (rowsMarked) { await loadChunks(true); }
                return false;
            }
        }

        function isChunkPendingRender(chunk) {
            return chunk.status !== 'done' && !!chunk.text?.trim();
        }

        window.renderAll = (regenerateAll = false, repairPreview = null) => _runBatchRender('/api/generate_batch', regenerateAll, {
            label: 'Batch generation', repairPreview,
            describeStart: r => `${r.total_chunks} chunks with ${r.workers} workers`
        });

        window.renderBatchFast = (regenerateAll = false, repairPreview = null) => _runBatchRender('/api/generate_batch_fast', regenerateAll, {
            label: 'Fast batch', repairPreview,
            describeStart: r => `${r.total_chunks} chunks (batch_size=${r.batch_size}, seed=${r.batch_seed})`
        });

        document.getElementById('btn-merge').addEventListener('click', async () => {
             try {
                 const confirmation = await ensureMergeIntegrityApproval();
                 if (confirmation === null) { return; }
                 window.resetExportMasteringView?.(); window.resetExportQualityView?.();
                 await API.post('/api/merge', { integrity_confirmation: confirmation,
                     ...(window.getExportMasteringOptions?.() ? {mastering: window.getExportMasteringOptions()} : {}),
                     ...(window.getExportQualityOptions?.() ? {export_quality: window.getExportQualityOptions()} : {}) });
                 // Switch to Result tab and poll
                 document.querySelector('[data-tab="audio"]').click();
                 const cancelBtn = document.getElementById('btn-cancel-merge');
                 cancelBtn.style.display = '';
                 pollLogs('audio', 'audio-logs', () => { cancelBtn.style.display = 'none'; window.resetExportMasteringView?.(); window.resetExportQualityView?.(); });
             } catch (e) {
                 showActionError(t('core.audio.merge-failed', 'Merge failed'), e, t('core.audio.merge-recovery', 'Check the audio task status and Result output before merging again. Review any source-match refusal below.'), "error");
             }
        });
        document.getElementById('btn-cancel-merge').addEventListener('click', async () => {
            await cancelTask('/api/cancel_audio');
        });


