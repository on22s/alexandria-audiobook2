        // --- Polling Logic ---
        // Shared polling engine: every hand-rolled status poller in this file
        // used to implement its own setInterval/setTimeout + try/catch with a
        // different, undocumented error policy (some retried forever
        // silently, some gave up on the first error, one showed a toast and
        // gave up). This is the ONE consistent policy: retry silently up to
        // MAX_SILENT_ERRORS times, then a visible-but-non-blocking warning
        // toast (polling keeps going either way - nothing here needs "give
        // up forever", since every poller's done-condition is server-driven).
        // Also generalizes pollLogs's stale-response generation-counter guard
        // to any poller. See FIXED.md F-053/058/072/073/079.
        const _pollGen = {};
        function syncScriptReservationControls(status) {
            const generate = document.getElementById('btn-gen-script');
            if (generate) { generate.disabled = !!(status.running || status.ownership_unconfirmed || scriptBatchPoller); }
            const display = status.running && !status.worker_pending ? 'inline-block' : 'none';
            for (const id of ['btn-pause-script', 'btn-cancel-script']) {
                const button = document.getElementById(id);
                if (button) { button.style.display = display; }
            }
            syncSnapshotButton(status);
        }

        function pollConfirmedScriptSuccessor(status, previousToken) {
            const claimId = isScriptStopped(status)
                ? status.worker_claim_id || status.task_claim_id : status.task_claim_id;
            const token = window.observeScriptRecoveryRun(claimId, true);
            const successor = window.getScriptAdmissionByToken(token);
            if (!successor || successor.token === previousToken || successor.claimId !== claimId
                || !isCurrentScriptRecoveryRun(successor.token)) {
                return false;
            }
            if (successor.state === 'provisional'
                && !confirmScriptRecoveryRun(successor.token, successor.source, false, claimId)) {
                return false;
            }
            successor.observedByPoll = true;
            successor.observedStartTime = status.start_time;
            pollScriptLogs('script', null, successor.token, status);
            return true;
        }

        function _startPolling(key, fetchFn, { intervalMs = 1000, doneCheck, onTick, onDone, immediate = true, pauseWhenHidden = false, displayLabel = null, scriptRunToken = typeof window !== 'undefined' ? (window._scriptRecoveryRunToken || 0) : 0 } = {}) {
            const myGen = (_pollGen[key] = (_pollGen[key] || 0) + 1);
            _activePolls.set(key, scriptRunToken);
            const isScriptPoll = key === 'logs:script' || key === 'reattach:script';
            let consecutiveErrors = 0;
            let pendingScriptClaim = null;
            const MAX_SILENT_ERRORS = 3;
            let pending = false;
            const tick = async () => {
                if (myGen !== _pollGen[key] || pending) { return; }
                if (pauseWhenHidden && document.hidden) {
                    setTimeout(tick, intervalMs);
                    return;
                }
                pending = true;
                let repeat = false;
                try {
                    const data = await fetchFn();
                    if (myGen !== _pollGen[key]) { return; }
                    consecutiveErrors = 0;
                    let handler = 'onTick';
                    try {
                        const record = isScriptPoll && typeof window !== 'undefined'
                            ? window.getScriptAdmissionByToken?.(scriptRunToken) : null;
                        const restartBound = record?.restartClaimId && record.claimId === record.restartClaimId;
                        const liveClaim = data?.running && !data.ownership_unconfirmed && data.task_claim_id;
                        const terminalClaim = isScriptPoll && data?.worker_claim_id && isScriptStopped(data)
                            ? data.worker_claim_id : null;
                        const successorClaim = liveClaim || terminalClaim;
                        if (restartBound && record.state === 'delivered' && !isCurrentScriptRecoveryRun(scriptRunToken)) {
                            const current = window.getScriptAdmissionByToken(window._scriptRecoveryRunToken);
                            const replacement = current?.restartPredecessor === scriptRunToken;
                            if (!(current === record || (replacement && ['provisional', 'rejected'].includes(current.state)))
                                || record.epoch !== window._bookSelectionEpoch
                                || !scriptRecoverySelectionMatches(record.selection)) { return; }
                            // The stop arrived before this poll saw the successor. A pending
                            // replacement may own the claim when its ACK arrives. A verified
                            // terminal can notify now without taking over that replacement.
                            if (replacement && current.state === 'provisional') {
                                if (!data?.worker_pending && terminalClaim && terminalClaim !== record.claimId) {
                                    notifyScriptCompletion(data, terminalClaim);
                                }
                                repeat = true;
                                return;
                            }
                            const workerClaim = terminalClaim || (data?.worker_claim_id === liveClaim && liveClaim);
                            if (!data?.worker_pending && workerClaim && workerClaim !== record.claimId
                                && pollConfirmedScriptSuccessor(data, scriptRunToken)) { return; }
                            if (data?.worker_pending || data?.running || data?.ownership_unconfirmed) {
                                if (data.worker_pending) {
                                    pendingScriptClaim = data.task_claim_id;
                                    syncScriptReservationControls(data);
                                }
                                repeat = true;
                            } else if (pendingScriptClaim) {
                                syncScriptReservationControls(data);
                            }
                            return;
                        }
                        if (isScriptPoll && data?.worker_pending) {
                            if (scriptRunToken && !isCurrentScriptRecoveryRun(scriptRunToken)) { return; }
                            if (restartBound && data.task_claim_id !== record.claimId) {
                                record.restartContended = true;
                            }
                            pendingScriptClaim = data.task_claim_id;
                            syncScriptReservationControls(data);
                            repeat = true;
                            return;
                        }
                        if (pendingScriptClaim) {
                            if (scriptRunToken && !isCurrentScriptRecoveryRun(scriptRunToken)) { return; }
                            const awaitedClaim = pendingScriptClaim;
                            pendingScriptClaim = null;
                            if (data?.running && !data.ownership_unconfirmed && data.task_claim_id
                                && (!record || (record.claimId && data.task_claim_id !== record.claimId))) {
                                if (!pollConfirmedScriptSuccessor(data, scriptRunToken)) {
                                    pendingScriptClaim = awaitedClaim;
                                    repeat = true;
                                }
                                return;
                            }
                            syncScriptReservationControls(data);
                            if (isScriptStopped(data)) {
                                const endedClaim = data.worker_claim_id || data.task_claim_id;
                                if (endedClaim === awaitedClaim && record?.claimId !== endedClaim
                                    && pollConfirmedScriptSuccessor(data, scriptRunToken)) {
                                    return;
                                }
                                if (!record) { return; }
                                const startTime = restartBound ? record.restartStartTime : record.observedStartTime;
                                if (record.claimId && !isExpectedScriptStop(data, record.claimId, startTime)) {
                                    retireUnverifiedScriptStop(record);
                                    return;
                                }
                            }
                        }
                        if (record?.state === 'accepted' && record.claimId && successorClaim
                            && successorClaim !== record.claimId && isCurrentScriptRecoveryRun(record.token)) {
                            if (pollConfirmedScriptSuccessor(data, scriptRunToken)) { return; }
                            repeat = true;
                            return;
                        }
                        if (restartBound || record?.observedByPoll) {
                            if (!isCurrentScriptRecoveryRun(record.token)) { return; }
                            const startTime = restartBound ? record.restartStartTime : record.observedStartTime;
                            const stopped = isScriptStopped(data);
                            if (stopped && (record.restartInvalidated
                                    || !isExpectedScriptStop(data, record.claimId, startTime))) {
                                retireUnverifiedScriptStop(record);
                                return;
                            }
                            if (data?.task_claim_id && data.task_claim_id !== record.claimId) {
                                if (data.running && !data.ownership_unconfirmed
                                    && pollConfirmedScriptSuccessor(data, scriptRunToken)) {
                                    return;
                                }
                                repeat = true;
                                return;
                            }
                        }
                        if (record?.claimId && data?.running && data.task_claim_id === record.claimId
                            && !Number.isFinite(record.observedStartTime)) {
                            record.observedStartTime = data.start_time;
                        }
                        if (onTick) { await onTick(data); }
                        handler = 'doneCheck';
                        if (myGen !== _pollGen[key]) { return; }
                        repeat = data?.ownership_unconfirmed || !doneCheck(data);
                        if (!repeat) {
                            handler = 'onDone';
                            if (isScriptPoll) {
                                if (typeof window !== 'undefined') { window.onScriptTaskTerminal?.(data, scriptRunToken); }
                            }
                            if (onDone) { await onDone(data); }
                        }
                    } catch (e) {
                        repeat = handler !== 'onDone';
                        console.error(`Poll ${handler} error (${key}):`, e);
                    }
                } catch (e) {
                    repeat = true;
                    consecutiveErrors++;
                    console.error(`Poll error (${key}):`, e);
                    // Re-toast every MAX_SILENT_ERRORS failures, not just the
                    // first time the threshold is crossed - a permanently
                    // broken endpoint would otherwise warn once and then go
                    // silent for the rest of the failure streak.
                    if (consecutiveErrors % MAX_SILENT_ERRORS === 0) {
                        const taskKey = key.replace(/^reattach:/, '');
                        const label = displayLabel || (typeof TASK_LABELS !== 'undefined' && TASK_LABELS[taskKey] ? getTaskLabel(taskKey) : t('core.task.fallback-label', 'Task'));
                        showToast(t('core.poll.reconnect-trouble', 'Having trouble reaching Alexandria for {task} status updates. It is still retrying and has not cancelled the run from this page. Save your work, check that Alexandria is still running, then reopen the page if this continues.', {task: label}), 'warning');
                    }
                } finally {
                    pending = false;
                    if (myGen === _pollGen[key]) {
                        if (repeat) { setTimeout(tick, intervalMs); }
                        else { _activePolls.delete(key); }
                    }
                }
            };
            if (immediate) { tick(); } else { setTimeout(tick, intervalMs); }
            // Callers that need to stop a poll before its own doneCheck fires
            // (e.g. a user-initiated cancel) can call the returned function -
            // it just bumps the generation counter, which the next tick (in
            // flight or scheduled) will see and exit on.
            return () => {
                if (myGen !== _pollGen[key]) { return; }
                _activePolls.delete(key);
                _pollGen[key]++;
            };
        }

        // The workbench needs to distinguish a live poll from an old generation.
        // For Script it also needs to know which run owns the poll.
        const _activePolls = new Map();

        // A run can pause ITSELF (retries exhausted with "pause and wait for me"
        // set), so the Pause/Resume button follows the server's `paused` flag
        // rather than only its own clicks.
        const PAUSE_BUTTON_FOR_TASK = { script: 'btn-pause-script', batch_script: 'btn-pause-batch-script',
                                        review: 'btn-pause-review', batch_review: 'btn-pause-batch-review',
                                        nicknames: 'btn-pause-nick', voicelab: 'btn-vl-pause' };
        const _autoPauseNotified = {};
        function syncPauseButton(taskName, status) {
            const btn = document.getElementById(PAUSE_BUTTON_FOR_TASK[taskName] || '');
            if (!btn) { return; }
            const showsResume = btn.classList.contains('btn-outline-success');
            if (status.paused && !showsResume) {
                btn.innerHTML = `<i class="fas fa-play me-1"></i>${escapeHtml(t('core.pause.resume', 'Resume'))}`;
                btn.classList.remove('btn-outline-warning');
                btn.classList.add('btn-outline-success');
                if (!_autoPauseNotified[taskName] && status.logs?.some(l => l.includes('[AUTO-PAUSE]'))) {
                    _autoPauseNotified[taskName] = true;
                    showToast(t('core.task.paused-self', '{task} paused itself: retries ran out. Fix the provider, then press Resume.', {task: getTaskLabel(taskName)}), 'warning', 8000);
                    notifyJobDone(taskName, 'Paused: API retries ran out. Press Resume when the provider is back.', 'paused');
                }
            } else if (!status.paused && showsResume) {
                _resetPauseBtn(PAUSE_BUTTON_FOR_TASK[taskName]);
                _autoPauseNotified[taskName] = false;
            }
            if (!status.running) { _autoPauseNotified[taskName] = false; }
        }

        // What a run is waiting on, and for how long. A slow model can take
        // minutes per reply and the log window stops moving; the log's own
        // markers ("Step 2 (speakers): window 2/4", "Retrying... (attempt 3
        // of 4)") say what is in flight, and the clock since the log last
        // grew says how long. Client-side only (#588).
        // "Merging duplicate names:" is the speaker alias-merge stage's own
        // marker (core.SPEAKER_MERGE_MARKER, #2037): it runs after the last
        // review batch, so without it the row kept the finished count.
        const ACTIVITY_MARKER = /Step \d \([a-z]+\): |Retrying\.\.\.|Reviewing batch \d+\/\d+|Merging duplicate names: |Progress: \d+\/\d+/;
        const ACTIVITY_QUIET_MS = 10000;
        function getTaskOwnershipMessage(state) {
            const logs = Array.isArray(state.logs) ? state.logs.filter(line => typeof line === 'string') : [];
            const detail = logs.at(-1) || t('core.task.ownership-recovery', 'End the owned processes in Task Manager or restart the app. Locks release automatically after shutdown is confirmed.');
            return t('core.task.ownership-retained', 'Failed — still holding processes. {detail}', {detail});
        }
        function renderActivity(el, status, track) {
            if (!el) { return; }
            if (status.ownership_unconfirmed) {
                el.hidden = false;
                el.textContent = getTaskOwnershipMessage(status);
                return;
            }
            if (!status.running) { el.hidden = true; return; }
            const logs = status.logs || [];
            const now = Date.now();
            if (logs.length !== track.count) { track.count = logs.length; track.changedAt = now; }
            let marker = null, retry = null;
            for (let i = logs.length - 1; i >= 0 && !(marker && retry !== null); i--) {
                const line = logs[i];
                if (marker === null && ACTIVITY_MARKER.test(line) && !line.startsWith('Retrying')) { marker = line.trim(); }
                if (retry === null && line.startsWith('Retrying')) { retry = line.trim(); }
                if (marker !== null && line.startsWith('Step')) { break; }
            }
            const quietMs = now - (track.changedAt || now);
            const waitingForReply = !!status.manual_request;
            const paused = !!status.paused;
            const parts = [paused ? 'Paused (use Resume to continue)' : waitingForReply ? 'Waiting for your reply (manual reply panel at the top of the page)' : 'Working'];
            if (marker) { parts.push(marker); }
            if (retry && (!marker || logs.lastIndexOf(retry) > logs.lastIndexOf(marker))) { parts.push(retry); }
            if (!paused && !waitingForReply && status.eta && status.eta.eta_seconds != null) { parts.push(`about ${formatDuration(status.eta.eta_seconds)} left`); }
            if (!paused && !waitingForReply && quietMs >= ACTIVITY_QUIET_MS) { parts.push(`waiting on the model for ${formatDuration(quietMs / 1000)}`); }
            el.textContent = parts.join(' \u00b7 ');
            el.hidden = false;
        }

        // Every task that renders into the Script tab's log window gets the
        // activity line above it.
        // The Save-snapshot button follows the run, not the path that started
        // it (#612): Generate showed it, Resume failed run never did, and the
        // manual-recovery flow goes through Resume. One rule - visible while
        // the script task is running - applied on every status tick.
        function syncSnapshotButton(status) {
            const snap = document.getElementById('btn-snapshot-script');
            if (snap) { snap.style.display = status?.running && !status.ownership_unconfirmed && !status.worker_pending ? 'inline-block' : 'none'; }
        }

        function pollScriptLogs(taskName, onDone, scriptRunToken, initialStatus) {
            return pollLogs(taskName, 'script-logs', status => {
                if (taskName === 'script') {
                    syncSnapshotButton({ running: false });
                    clearScriptCancellation('script');
                }
                if (onDone) { onDone(status); }
            }, 'script-activity', scriptRunToken, initialStatus);
        }

        // Manual transport (#593): the run is waiting for the user to answer a
        // request. /api/status/<task> says which one (id + where the run is);
        // the full prompt is fetched only when the id changes.
        let _manualShown = null;
        let _manualTask = null;
        let _manualRequested = null;
        let _manualLoadWarningFor = null;
        let _manualReplyFor = null;
        let _manualReplySubmitting = null;
        let _manualReplySequence = 0;
        let _manualFeedbackToast = null;
        let _manualReplyAcknowledged = null;
        let _manualAcknowledgedText = null;
        function clearManualReplyFeedback() {
            if (_manualFeedbackToast) {
                bootstrap.Toast.getInstance(_manualFeedbackToast)?.dispose();
                _manualFeedbackToast.remove();
                _manualFeedbackToast = null;
            }
        }

        function showManualReplyToast(message, type, duration) {
            clearManualReplyFeedback();
            _manualFeedbackToast = showToast(message, type, duration);
        }

        function renderManualReplyHint(text) {
            document.getElementById('manual-llm-hint').textContent = text;
        }

        async function renderManualRequest(status, taskName) {
            const panel = document.getElementById('manual-llm-panel');
            if (!panel) { return; }
            const req = status.running ? status.manual_request : null;
            if (!req) {
                if (_manualTask !== taskName) { return; }
                _manualTask = null;
                _manualRequested = null;
                _manualShown = null;
                window._manualPending = null;
                ++_manualReplySequence;
                _manualReplySubmitting = null;
                clearManualReplyFeedback();
                renderManualReplyHint('');
                const reply = document.getElementById('manual-llm-reply');
                const retained = document.getElementById('manual-llm-retained-replies');
                panel.hidden = !reply.value.trim() && !retained.children.length;
                document.getElementById('manual-llm-submit').disabled = true;
                reply.disabled = false;
                document.getElementById('manual-llm-status').textContent = t('manual.no-longer-waiting', 'The pipeline is no longer waiting for this request. Any reply text is retained below; check the task activity before continuing.');
                return;
            }
            _manualTask = taskName;
            _manualRequested = req.id;
            if (_manualShown === req.id) { return; }
            let full;
            try { full = (await API.get('/api/manual_llm/pending')).pending; } catch (e) {
                if (_manualRequested === req.id && _manualTask === taskName && _manualLoadWarningFor !== req.id && _manualShown !== req.id) {
                    _manualLoadWarningFor = req.id;
                    document.getElementById('manual-llm-status').textContent = t('manual.load-failed', 'Could not load this model request. Automatic checks will continue; if it does not appear, check that Alexandria is still running.');
                }
                console.error('Failed to load manual model request:', e);
                return;
            }
            if (!full || full.id !== req.id || _manualRequested !== req.id ||
                _manualTask !== taskName || _manualShown === req.id) { return; }
            _manualShown = req.id;
            ++_manualReplySequence;
            _manualReplySubmitting = null;
            window._manualPending = full;
            document.getElementById('manual-llm-title').textContent = t('manual.title', 'request {sequence}', {sequence: full.sequence});
            renderManualReplyHint(full.stage_hint || '');
            document.getElementById('manual-llm-prompt').textContent = manualPromptText(full);
            const reply = document.getElementById('manual-llm-reply');
            if (reply.value.trim() && _manualReplyFor !== full.id && (_manualReplyAcknowledged !== _manualReplyFor || reply.value !== _manualAcknowledgedText)) {
                const retained = document.createElement('details');
                const title = document.createElement('summary');
                title.textContent = t('manual.retained-reply', 'Retained reply from an earlier request');
                const draft = document.createElement('textarea');
                draft.value = reply.value;
                draft.readOnly = true;
                draft.className = 'form-control form-control-sm';
                draft.setAttribute('aria-label', 'Retained earlier model reply');
                retained.append(title, draft);
                document.getElementById('manual-llm-retained-replies').appendChild(retained);
            }
            _manualReplyFor = full.id;
            _manualLoadWarningFor = null;
            reply.value = '';
            reply.disabled = false;
            document.getElementById('manual-llm-submit').disabled = false;
            panel.hidden = false;
            document.getElementById('manual-llm-status').textContent = t('manual.your-turn', 'Your turn: request {sequence}. Paste the model’s answer and submit it. Earlier unsent replies, if any, are retained below.', {sequence: full.sequence});
            const message = t('manual.needs-reply', 'The pipeline needs your reply to request {sequence}. Use the manual reply panel at the top of the page.', {sequence: full.sequence});
            showManualReplyToast(message, 'warning', 8000);
            notifyJobDone(taskName, message, 'needs your reply');
        }

        function manualPromptText(req) {
            return (req.messages || []).map(m => `${(m.role || '').toUpperCase()}:\n${m.content}`).join('\n\n');
        }

        async function copyManualPrompt() {
            const req = window._manualPending;
            if (!req) { return; }
            await copyToClipboard(manualPromptText(req), t('core.copy.subject-prompt', 'Prompt'));
        }

        async function submitManualReply() {
            const req = window._manualPending;
            const reply = document.getElementById('manual-llm-reply');
            const btn = document.getElementById('manual-llm-submit');
            if (_manualReplySubmitting) { return; }
            if (!req || req.id !== _manualRequested || _manualReplyFor !== req.id) {
                showManualReplyToast('This request is no longer waiting. Your reply is still here; check the task activity.', 'warning');
                return;
            }
            if (!reply.value.trim()) { showManualReplyToast('Paste the answer first.', 'warning'); return; }
            const submittedText = reply.value;
            const submission = ++_manualReplySequence;
            _manualReplySubmitting = req.id;
            btn.disabled = true;
            reply.disabled = true;
            try {
                await API.post('/api/manual_llm/response', { id: req.id, content: submittedText });
                if (submission !== _manualReplySequence || _manualRequested !== req.id || window._manualPending?.id !== req.id) { return; }
                _manualReplyAcknowledged = req.id;
                _manualAcknowledgedText = submittedText;
                renderManualReplyHint('');
                document.getElementById('manual-llm-status').textContent = t('manual.reply-sent-status', 'Reply to request {sequence} sent. The pipeline will validate it; wait for the next task update.', {sequence: req.sequence});
                showManualReplyToast(t('manual.reply-sent-toast', 'Reply to request {sequence} sent to the pipeline.', {sequence: req.sequence}), 'success');
            } catch (e) {
                console.error('Failed to submit manual model reply:', e);
                if (submission !== _manualReplySequence || _manualRequested !== req.id || window._manualPending?.id !== req.id) { return; }
                const message = t('manual.submit-unconfirmed', 'Could not confirm submission. Your text is still here. Check the task activity; if it is still waiting for this request, select Submit reply again.');
                document.getElementById('manual-llm-status').textContent = message;
                showManualReplyToast(message, 'error');
                btn.disabled = false;
                reply.disabled = false;
            } finally {
                if (submission === _manualReplySequence) { _manualReplySubmitting = null; }
            }
        }

        let finalAudioRequest = 0;
        async function loadFinalAudio() {
            const request = ++finalAudioRequest;
            const player = document.getElementById('audio-player-container');
            const empty = document.getElementById('audio-empty-state');
            try {
                const response = await fetch('/api/audiobook', { method: 'HEAD', cache: 'no-store' });
                if (request !== finalAudioRequest) { return; }
                if (!response.ok && response.status !== 404) {
                    throw new Error(`Audiobook check failed (${response.status})`);
                }
                player.style.display = response.ok ? 'block' : 'none';
                empty.style.display = response.ok ? 'none' : '';
                setUiMessage(empty, 'audio.final.empty-guidance', 'No final audiobook is loaded here yet. In Editor, choose Merge All to build the MP3.');
                const audio = document.getElementById('main-audio');
                const download = document.getElementById('download-link');
                if (response.ok) {
                    audio.src = `/api/audiobook?t=${Date.now()}`;
                    download.href = audio.src;
                } else {
                    audio.pause();
                    audio.removeAttribute('src');
                    download.removeAttribute('href');
                }
            } catch (error) {
                if (request !== finalAudioRequest) { return; }
                console.error('Failed to check final audiobook:', error);
                empty.style.display = '';
                setUiMessage(empty, 'audio.final.check-failed', 'Could not check the final audiobook. Check the connection and reopen Result to retry.');
            }
        }

        async function pollLogs(taskName, elementId, onDone, activityId, scriptRunToken = taskName === 'script' ? (window._scriptRecoveryRunToken || 0) : 0, initialStatus) {
            const el = document.getElementById(elementId);
            const activityEl = activityId ? document.getElementById(activityId) : null;
            const ownsScriptControls = () => !scriptRunToken || window._scriptRecoveryRunToken === scriptRunToken;
            const track = { count: -1, changedAt: Date.now() };
            const renderLogs = createTaskLogRenderer(el);
            const fetchStatus = () => {
                if (!initialStatus) {
                    return API.get(`/api/status/${taskName}`, {timeoutMs: 10000});
                }
                const status = initialStatus;
                initialStatus = null;
                return status;
            };
            _startPolling(`logs:${taskName}`, fetchStatus, {
                scriptRunToken,
                doneCheck: status => !status.running,
                onTick: status => {
                    if (!ownsScriptControls()) { return; }
                    if (taskName === 'script' && window._scriptRecoveryTerminalDelivered) { return; }
                    renderLogs(status);
                    syncPauseButton(taskName, status);
                    if (taskName === 'script') { syncSnapshotButton(status); }
                    renderActivity(activityEl, status, track);
                    if (activityId === 'script-activity') { renderScriptTabProgress(status, taskName); }
                    if (activityId) { renderManualRequest(status, taskName); }
                },
                onDone: status => {
                    if (!ownsScriptControls()) { return; }
                    if (activityEl) { activityEl.hidden = true; }
                    if (activityId === 'script-activity') { renderScriptTabProgress({ running: false }, taskName); }
                    if (activityId) { renderManualRequest({ running: false }, taskName); }
                    if (!scriptRunToken) {
                        notifyJobDone(taskName, '', 'finished', status);
                    }
                    if (['script', 'review', 'cast_list'].includes(taskName)) {
                        window.dropScriptIngestCheck?.();
                        if (currentTabName === 'script') { window.refreshScriptIngestFacts?.(); }
                    }
                    if (onDone) { onDone(status); }
                    if (taskName === 'audio' && getTaskCompletionOutcome(status) === 'finished' && status.logs.some(l => l.includes("complete"))) {
                        loadFinalAudio();
                    }
                    // Refresh editor chunks when script generation or review completes
                    if ((taskName === 'script' || taskName === 'review') && status.logs.some(l => l.includes("completed successfully"))) {
                        // Clear cached chunks table so next load shows fresh data
                        const table = document.getElementById('chunks-table-body');
                        if (table) { window._chunkPlayerObserver?.disconnect(); table.replaceChildren(table.tHead); }
                        // If editor tab is visible, refresh immediately
                        if (document.getElementById('editor-tab').style.display !== 'none') {
                            loadChunks();
                        }
                    }
                }
            });
        }

        // --- Script tab progress (#2042) ---
        // The Script tab's own bar, next to its activity row. It reads the
        // fraction the server already embeds in the status payload (`eta`, the
        // same estimate /api/status/eta serves) - no extra request, no new
        // endpoint.
        //
        // Two cases have no fraction to draw and go indeterminate:
        //   * the task has not reported one yet (eta.fraction is null);
        //   * the speaker alias-merge stage, whose fraction is 1.0 (it runs
        //     after the last review batch) but whose single model call has no
        //     known length, so core._compute_eta withholds eta_seconds too
        //     (#2037, core.SPEAKER_MERGE_MARKER).
        //
        // Which stage that is comes from the server: core._compute_eta's own
        // tail scan puts the merge line into `eta.progress`. Deciding it here
        // from `status.logs` as well would be a second implementation of the
        // same call, and the two drift (Rule 15).
        const SCRIPT_MERGE_STAGE_MARKER = 'Merging duplicate names:';
        function isSpeakerMergeStage(eta) {
            return String((eta && eta.progress) || '').includes(SCRIPT_MERGE_STAGE_MARKER);
        }

        function renderScriptTabProgress(status, taskName) {
            const wrap = document.getElementById('script-progress');
            if (!wrap) { return; }
            const running = !!(status && status.running);
            wrap.hidden = !running;
            if (!running) { return; }
            const eta = status.eta || null;
            const indeterminate = isSpeakerMergeStage(eta)
                || !eta || !Number.isFinite(eta.fraction);
            renderTexturedProgress(document.getElementById('script-progress-bar'), {
                fraction: indeterminate ? null : eta.fraction,
                label: getTaskLabel(taskName),
                task: getTaskLabel(taskName),
                state: status.paused ? 'paused' : null,
            });
        }

        // Pause decorative pixel-art and indeterminate bar animations while the tab is hidden (#3998, #4000).
        function syncPageHiddenAnimationClass() {
            const root = typeof document !== 'undefined' ? document.documentElement : null;
            if (root && root.classList) {
                root.classList.toggle('pa-hidden', Boolean(document.hidden));
            }
        }
        if (typeof document !== 'undefined' && typeof document.addEventListener === 'function') {
            syncPageHiddenAnimationClass();
            document.addEventListener('visibilitychange', syncPageHiddenAnimationClass);
        }
