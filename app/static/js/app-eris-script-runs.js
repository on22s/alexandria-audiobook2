        function scriptRecoveryContextMatches(context) {
            return (window._scriptRecoveryGeneration || 0) === context.generation
                && context.book === currentBookFilename
                && context.bookEpoch === (window._scriptRecoveryBookEpoch || 0)
                && context.selection === (window._selectedUploadIdentity || null);
        }

        function makeScriptRecoveryStatus(generation, recoverable) {
            return {generation, recoverable, book: currentBookFilename,
                bookEpoch: window._scriptRecoveryBookEpoch || 0,
                selection: window._selectedUploadIdentity || null};
        }

        function scriptRecoverySelectionMatches(selection) {
            return !!selection && selection.book === currentBookFilename
                && selection.bookEpoch === (window._scriptRecoveryBookEpoch || 0)
                && selection.selection === (window._selectedUploadIdentity || null);
        }

        function isScriptRecoveryDetailCurrent(detail, book, generation) {
            return !!detail && window._scriptRecoveryDetail === detail
                && book === currentBookFilename
                && (window._scriptRecoveryGeneration || 0) === generation
                && !window._scriptRecoveryPending
                && !window._scriptRecoveryRunActive;
        }

        function isScriptRetryBusy() {
            const settled = window._scriptRecoveryConfirmed;
            const action = window._scriptRetryAction;
            return !settled || settled.recoverable !== true
                || !!window._scriptRecoveryPending || !!window._scriptRecoveryRunActive
                || !scriptRecoverySelectionMatches(settled)
                || (!!action && action.inFlight && scriptRecoverySelectionMatches(action));
        }

        function refreshScriptRetryToolbar() {
            const disabled = isScriptRetryBusy();
            const toolbar = document.getElementById('btn-retry-script');
            if (toolbar) { toolbar.disabled = disabled; }
            const inPanel = document.getElementById('script-recovery-retry');
            if (inPanel) { inPanel.disabled = disabled; }
        }
        window.refreshScriptRetryToolbar = refreshScriptRetryToolbar;

        window._scriptAdmissionSeq = window._scriptAdmissionSeq || 0;
        window._scriptAdmissions = window._scriptAdmissions || {};
        window._scriptAdmissionsByToken = window._scriptAdmissionsByToken || {};

        function createScriptAdmission(source, claimId) {
            const id = ++window._scriptAdmissionSeq;
            // The active run can roll back to an older admission.
            const token = id;
            const record = {
                id, token, source, claimId, state: 'provisional', requestSeq: 0,
                selection: makeScriptRecoveryStatus(window._scriptRecoveryGeneration || 0, true),
                epoch: window._bookSelectionEpoch,
                effects: {log: false, notify: false, release: false, read: false}
            };
            window._scriptAdmissions[id] = record;
            window._scriptAdmissionsByToken[token] = id;
            const scope = window._scriptRestartScope;
            if (scope && !scope.record && claimId === scope.claimId) { bindScriptRestartTarget(scope, record); }
            return record;
        }
        function getScriptAdmissionByToken(token) {
            const id = window._scriptAdmissionsByToken?.[token];
            return id ? (window._scriptAdmissions[id] || null) : null;
        }
        function getScriptAdmission(idOrToken) {
            if (typeof idOrToken === 'number') {
                return window._scriptAdmissions[idOrToken]
                    || window._scriptAdmissions[window._scriptAdmissionsByToken[idOrToken]] || null;
            }
            return null;
        }
        function acknowledgeScriptAdmission(id, claimId) {
            const record = window._scriptAdmissions[id];
            if (!record || !['provisional', 'accepted'].includes(record.state)) { return null; }
            if (claimId && record.claimId && claimId !== record.claimId) { return null; }
            if (claimId) { record.claimId = claimId; }
            const scope = window._scriptRestartScope;
            if (scope && !scope.record && record.claimId === scope.claimId) { bindScriptRestartTarget(scope, record); }
            record.state = 'accepted';
            record.acceptedSeq = ++record.requestSeq;
            return record;
        }
        function acceptScriptAdmission(id, claimId) {
            const record = acknowledgeScriptAdmission(id, claimId);
            if (record) { window._scriptRecoveryAcceptedRun = record.token; }
            return record;
        }
        function fenceScriptAdmission(record, capturedSeq) {
            return !!record && record.state !== 'terminal'
                && record.requestSeq === capturedSeq
                && record.epoch === window._bookSelectionEpoch
                && scriptRecoverySelectionMatches(record.selection);
        }
        window.createScriptAdmission = createScriptAdmission;
        window.getScriptAdmission = getScriptAdmission;
        window.getScriptAdmissionByToken = getScriptAdmissionByToken;
        window._scriptNotifiedTokens = {};
        window.isScriptRunDelivered = token => {
            const record = getScriptAdmissionByToken(token || 0);
            return !!record && record.state === 'delivered';
        };
        window.markScriptNotified = token => {
            const key = token || 0;
            if (window._scriptNotifiedTokens[key]) { return false; }
            window._scriptNotifiedTokens[key] = true;
            return true;
        };
        window.acceptScriptAdmission = acceptScriptAdmission;
        window.fenceScriptAdmission = fenceScriptAdmission;

        function activateScriptRecoveryRun(record) {
            window._scriptRecoveryRunToken = record.token;
            window._scriptRecoveryRunActive = true;
            window._scriptRecoveryRunSelection = record.selection;
            window._scriptRecoveryDetail = null;
            window._scriptRecoveryTerminalToken = 0;
            window._scriptRecoveryTerminalDelivered = false;
        }
        function beginScriptRecoveryRun(source, silent, claimId) {
            const record = createScriptAdmission(source, claimId);
            const token = record.token;
            activateScriptRecoveryRun(record);
            window._scriptRuns = window._scriptRuns || {};
            window._scriptRuns[token] = {source, state: 'provisional', selection: record.selection};
            window._scriptRecoveryRunSource = source;
            if (!silent) {
                const panel = document.getElementById('script-recovery-panel');
                if (panel) { panel.style.display = 'none'; panel.innerHTML = ''; }
                const retryBtn = document.getElementById('btn-retry-script');
                if (retryBtn) { retryBtn.style.display = 'none'; }
                window.refreshScriptRetryToolbar?.();
            }
            return token;
        }
        function confirmScriptRecoveryRun(token, source, silent, claimId) {
            const record = getScriptAdmissionByToken(token);
            const acceptedNow = window._scriptRecoveryAcceptedRun || 0;
            if (!isCurrentScriptRecoveryRun(token)) {
                if (acceptedNow && acceptedNow !== token
                    && !window.isScriptRunDelivered(acceptedNow)) { return false; }
            }
            if (!record || !acceptScriptAdmission(record.id, claimId)) { return false; }
            if (!isCurrentScriptRecoveryRun(token)) { activateScriptRecoveryRun(record); }
            const cleanup = window._scriptTerminalCleanup;
            if (cleanup && cleanup.token !== token) {
                const observation = getScriptAdmissionByToken(cleanup.token);
                if (observation?.state === 'provisional') { observation.state = 'superseded'; }
                window._scriptTerminalCleanup = null;
                cleanup.onReplace?.();
            }
            window._scriptRuns[token] = {source, state: 'accepted', selection: window._scriptRecoveryRunSelection};
            window._scriptRecoveryRunSource = source;
            if (silent) { return true; }
            const genBtn = document.getElementById('btn-gen-script');
            const cancelBtn = document.getElementById('btn-cancel-script');
            const pauseBtn = document.getElementById('btn-pause-script');
            if (genBtn) { genBtn.disabled = true; }
            if (cancelBtn) { cancelBtn.style.display = 'inline-block'; }
            if (pauseBtn) { pauseBtn.style.display = 'inline-block'; }
            _resetPauseBtn('btn-pause-script');
            window.refreshScriptRetryToolbar?.();
            return true;
        }
        function cancelScriptRecoveryRun(token) {
            if ((window._scriptRecoveryRunToken || 0) !== token) { return; }
            const rejected = getScriptAdmissionByToken(token);
            if (rejected?.state === 'provisional') { rejected.state = 'rejected'; }
            const accepted = window._scriptRecoveryAcceptedRun || 0;
            const acceptedRecord = getScriptAdmissionByToken(accepted);
            const observed = getScriptAdmissionByToken(rejected?.observationToken);
            const previous = acceptedRecord?.state === 'accepted' ? acceptedRecord : observed;
            if (previous && previous.token !== token && confirmScriptRecoveryRun(previous.token, previous.source)) {
                window._scriptRecoveryRestoring = false;
                window.refreshScriptRetryToolbar?.();
                return;
            } else {
                window._scriptRecoveryRunActive = false;
                window._scriptRecoveryAcceptedRun = 0;
                if (window._scriptGenerationClaim === window._scriptRecoveryRunClaim) {
                    window._scriptGenerationClaim = Math.max(0, (window._scriptGenerationClaim || 0) - 1);
                }
            }
            window.refreshScriptRetryToolbar?.();
            window._scriptRecoveryRestoring = true;
            window._scriptRecoveryRestorationSettled = false;
            window._scriptRecoveryGeneration = (window._scriptRecoveryGeneration || 0) + 1;
            window.refreshScriptRecovery?.();
            window._scriptRecoveryRestorationGeneration = window._scriptRecoveryGeneration || 0;
            window._scriptRecoveryRestorationSelection = window._scriptRecoveryRunSelection;
        }
        function isCurrentScriptRecoveryRun(token) {
            return !!token && window._scriptRecoveryRunActive
                && (window._scriptRecoveryRunToken || 0) === token;
        }
        window.isCurrentScriptRecoveryRun = isCurrentScriptRecoveryRun;
        window.armScriptRecoveryRunForReattach = () => window._scriptRecoveryRunActive
            ? (window._scriptRecoveryRunToken || 0) : beginScriptRecoveryRun('reattach');
        window.reserveScriptRecoveryRun = (source, silent) => {
            window._scriptGenerationClaim = (window._scriptGenerationClaim || 0) + 1;
            window._scriptRecoveryRunClaim = window._scriptGenerationClaim;
            return beginScriptRecoveryRun(source, silent);
        };
        window.confirmScriptRecoveryRun = confirmScriptRecoveryRun;
        window.cancelScriptRecoveryRun = cancelScriptRecoveryRun;

        function replaceObservedScriptRun(previous, claimId) {
            if (previous.restartClaimId) { previous.restartInvalidated = true; }
            if (window._scriptQueuedRestart?.runToken === previous.token) {
                window._scriptQueuedRestart = null;
            }
            const token = beginScriptRecoveryRun('observe', false, claimId);
            confirmScriptRecoveryRun(token, 'observe');
            deliverSavedScriptStop(previous);
            return token;
        }
        window.observeScriptRecoveryRun = (claimId, confirmedLive) => {
            const accepted = window._scriptRecoveryAcceptedRun || 0;
            const record = getScriptAdmissionByToken(accepted);
            if (record?.state === 'accepted') {
                if (!claimId || !record.claimId || record.claimId === claimId) { return record.token; }
                // The server replaced the accepted job. Any late status or
                // acknowledgement for the old claim now belongs to an old run.
                record.state = scriptTerminalDeliveries[record.id] ? 'delivered' : 'superseded';
                return replaceObservedScriptRun(record, claimId);
            }
            if (!window._scriptRecoveryRunActive) { return beginScriptRecoveryRun('observe', false, claimId); }
            const pending = getScriptAdmissionByToken(window._scriptRecoveryRunToken);
            if (pending?.state !== 'provisional') { return null; }
            if (confirmedLive && pending.restartClaimId && claimId && pending.restartClaimId !== claimId) {
                return replaceObservedScriptRun(pending, claimId);
            }
            // A status request issued before Generate acknowledges may be
            // observing a different server task.
            if (!pending.observationToken) { pending.observationToken = createScriptAdmission('observe', claimId).token; }
            return pending.observationToken;
        };
        window.adoptScriptRecoveryRun = token => {
            if (window._scriptRecoveryAcceptedRun !== token || window._scriptRecoveryRunActive) { return null; }
            return beginScriptRecoveryRun('adopt');
        };

        const scriptTerminalDeliveries = {};
        const scriptNotifiedClaims = new Set();
        function notifyScriptCompletion(data, claimId, runToken) {
            if (claimId && scriptNotifiedClaims.has(claimId)) { return; }
            if (runToken && !window.markScriptNotified(runToken)) { return; }
            if (claimId) { scriptNotifiedClaims.add(claimId); }
            notifyJobDone('script', '', 'finished', data);
        }

        function deliverSavedScriptStop(record) {
            if (record.state === 'superseded' && record.restartStop && record.claimId === record.restartClaimId) {
                completeScriptAdmission(record, record.restartStop, 'start-over');
            }
        }

        function deliverScriptTaskTerminal(data, runToken, source) {
            if (typeof runToken !== 'number' || runToken <= 0) { return; }
            if (data?.running || data?.ownership_unconfirmed) { return; }
            const record = getScriptAdmissionByToken(runToken);
            if (!record || record.state !== 'accepted') { return; }
            if (!isCurrentScriptRecoveryRun(runToken)
                && (window._scriptRecoveryAcceptedRun || 0) !== runToken) { return; }
            completeScriptAdmission(record, data, source);
        }
        function completeScriptAdmission(record, data, source) {
            if (scriptTerminalDeliveries[record.id]) { return; }
            scriptTerminalDeliveries[record.id] = true;
            record.state = 'delivered';
            const runToken = record.token;
            const cleanup = window._scriptTerminalCleanup;
            try {
                if (cleanup && cleanup.token === runToken) {
                    window._scriptTerminalCleanup = null;
                    try { cleanup.fn(data, runToken, source); }
                    catch (e) { console.error('Script terminal cleanup failed', e); }
                }
            } finally {
                try {
                    if (Array.isArray(data?.logs) && data.logs.length
                        && (source === 'start-over' || source === 'queued-restart')
                        && window._scriptRecoveryRunToken === runToken
                        && record.epoch === window._bookSelectionEpoch
                        && scriptRecoverySelectionMatches(record.selection)) {
                        const renderLogs = createTaskLogRenderer(document.getElementById('script-logs'));
                        renderLogs(data);
                    }
                    finishScriptRecoveryRun(runToken);
                    if (data) {
                        const confirmedClaim = data.worker_claim_id === record.claimId ? record.claimId : null;
                        notifyScriptCompletion(data, confirmedClaim, runToken);
                    }
                }
                catch (e) { console.error('Script terminal recovery failed', e); }
            }
        }
        function retireUnverifiedScriptStop(record) {
            if (!isCurrentScriptRecoveryRun(record.token) || record.state !== 'accepted') { return; }
            // A held response can still complete this admission, but cannot restore permission to restart.
            record.restartInvalidated = true;
            record.state = scriptTerminalDeliveries[record.id] ? 'delivered' : 'superseded';
            const cleanup = window._scriptTerminalCleanup;
            if (cleanup?.token === record.token) {
                window._scriptTerminalCleanup = null;
                cleanup.onReplace?.();
            }
            finishScriptRecoveryRun(record.token);
            deliverSavedScriptStop(record);
        }
        window.onScriptTaskTerminal = deliverScriptTaskTerminal;
        window.registerScriptTerminalCleanup = (token, fn, onReplace) => {
            window._scriptTerminalCleanup = {token, fn, onReplace};
        };

        function finishScriptRecoveryRun(runToken) {
            if (!window._scriptRecoveryRunActive) { return; }
            if (typeof runToken === 'number'
                && (window._scriptRecoveryRunToken || 0) !== runToken) { return; }
            const ownsSelection = scriptRecoverySelectionMatches(window._scriptRecoveryRunSelection);
            window._scriptRecoveryTerminalToken = runToken || (window._scriptRecoveryRunToken || 0);
            window._scriptRecoveryTerminalDelivered = true;
            window._scriptRecoveryRunActive = false;
            const action = window._scriptRetryAction;
            if (action) { action.inFlight = false; }
            const cancelBtn = document.getElementById('btn-cancel-script');
            const pauseBtn = document.getElementById('btn-pause-script');
            const genBtn = document.getElementById('btn-gen-script');
            if (cancelBtn) { cancelBtn.style.display = 'none'; }
            if (pauseBtn) { pauseBtn.style.display = 'none'; }
            window.syncSnapshotButton?.({ running: false });
            if (genBtn && !scriptBatchPoller) { genBtn.disabled = false; }
            if (ownsSelection) {
                const panel = document.getElementById('script-recovery-panel');
                if (panel) { panel.style.display = 'none'; panel.innerHTML = ''; }
            }
            window._scriptRecoveryDetail = null;
            window._scriptRecoveryGeneration = (window._scriptRecoveryGeneration || 0) + 1;
            window._scriptRecoveryPending = false;
            window.refreshScriptRetryToolbar?.();
            refreshScriptRecovery();
        }

        function captureScriptRecoveryOwnership() {
            const generation = (window._scriptRecoveryGeneration || 0) + 1;
            window._scriptRecoveryGeneration = generation;
            window._scriptRecoveryPending = true;
            const context = makeScriptRecoveryStatus(generation, false);
            return {
                generation,
                current: () => scriptRecoveryContextMatches(context) && window._scriptRecoveryGeneration === generation,
                settle: () => { if (window._scriptRecoveryGeneration === generation) { window._scriptRecoveryPending = false; } }
            };
        }

        function captureScriptRetryAdmission() {
            const context = makeScriptRecoveryStatus(window._scriptRecoveryGeneration || 0, false);
            const retryGeneration = (window._scriptRetryGeneration || 0) + 1;
            let action = null;
            let statusAtClaim = null;
            let generationAtClaim = 0;
            let generationClaimAtClaim = 0;
            let submissionToken = window._scriptRecoveryRunToken || 0;
            let submitted = false;
            const current = () => scriptRecoveryContextMatches(context) && !window._scriptRecoveryPending;
            const confirmed = () => {
                const settled = window._scriptRecoveryConfirmed;
                return !!settled && settled.recoverable === true && scriptRecoverySelectionMatches(settled);
            };
            return {
                current,
                confirmed,
                claim: () => {
                    if (!current() || !confirmed() || window._scriptRecoveryRunActive
                        || window._scriptRecoveryRestoring) { return false; }
                    const restoration = window._scriptRecoveryRestorationSelection;
                    if (restoration && !scriptRecoverySelectionMatches(restoration)) { return false; }
                    const active = window._scriptRetryAction;
                    if (active && active.inFlight && scriptRecoverySelectionMatches(active)) { return false; }
                    statusAtClaim = window._scriptRecoveryConfirmed;
                    generationAtClaim = window._scriptRecoveryGeneration || 0;
                    generationClaimAtClaim = window._scriptGenerationClaim || 0;
                    action = makeScriptRecoveryStatus(context.generation, true);
                    action.inFlight = true;
                    window._scriptRetryAction = action;
                    window._scriptRetryGeneration = retryGeneration;
                    window.refreshScriptRetryToolbar?.();
                    return true;
                },
                isLatestRetry: () => (window._scriptRetryGeneration || 0) === retryGeneration,
                selectionCurrent: () => !!action && scriptRecoverySelectionMatches(action),
                statusSuperseded: () => !!statusAtClaim && window._scriptRecoveryConfirmed !== statusAtClaim,
                readSuperseded: () => (window._scriptRecoveryGeneration || 0) !== generationAtClaim,
                claimCurrent: () => (window._scriptGenerationClaim || 0) === generationClaimAtClaim,
                submissionToken: () => submissionToken,
                restored: () => !!window._scriptRecoveryRestorationSettled
                    && (window._scriptRecoveryRestorationGeneration || 0) > generationAtClaim
                    && (window._scriptRecoveryRestorationGeneration || 0) === (window._scriptRecoveryGeneration || 0),
                reclaim: () => !!action && window._scriptRetryAction === action && action.inFlight
                    && scriptRecoverySelectionMatches(action) && !window._scriptRecoveryRunActive
                    && (window._scriptGenerationClaim || 0) === generationClaimAtClaim,
                markSubmitted: () => { submitted = true; },
                wasSubmitted: () => submitted,
                release: () => {
                    if (action) { action.inFlight = false; }
                    window.refreshScriptRetryToolbar?.();
                }
            };
        }

        async function refreshScriptRecovery() {
            const owner = captureScriptRecoveryOwnership();
            const retryBtn = document.getElementById('btn-retry-script');
            const panel = document.getElementById('script-recovery-panel');
            window._scriptRecoveryDetail = null;
            if (retryBtn) { retryBtn.style.display = 'none'; }
            window.refreshScriptRetryToolbar?.();
            if (panel) {
                panel.style.display = '';
                panel.innerHTML = `<div class="card-body small text-muted" role="status" aria-live="polite">${escapeHtml(t('script.recovery.status-checking', 'Checking recovery status…'))}</div>`;
            }
            try {
                const recovery = await readScriptRecoveryStatus(true);
                if (!owner.current()) { return; }
                owner.settle();
                window._scriptRecoveryRestoring = false;
                window._scriptRecoveryRestorationSettled = true;
                window._scriptRecoveryRestorationSelection = null;
                if (window._scriptRecoveryRunActive) { return; }
                const action = getScriptRecoveryAction(recovery);
                window._scriptRecoveryConfirmed = makeScriptRecoveryStatus(owner.generation, action === 'retry');
                window.refreshScriptRetryToolbar?.();
                retryBtn.style.display = action === 'retry' ? 'inline-block' : 'none';
                if (action === 'restart') {
                    renderStartOverRequired(recovery);
                    return;
                }
                if (action === 'retry') {
                    const resumeAtPass = recovery.failed_pass
                        ? t('script.recovery.can-resume-at', 'Generation can resume from its checkpoint at {pass}.', {pass: recovery.failed_pass})
                        : t('script.recovery.can-resume', 'Generation can resume from its checkpoint.');
                    showToast(resumeAtPass, 'warning');
                    renderScriptRecovery(recovery.detail || null);
                } else {
                    renderScriptRecovery(null);
                }
            } catch (e) {
                if (!owner.current()) { return; }
                owner.settle();
                window._scriptRecoveryRestorationSettled = true;
                window._scriptRecoveryRestorationSelection = null;
                if (window._scriptRecoveryRunActive) { return; }
                window._scriptRecoveryConfirmed = makeScriptRecoveryStatus(owner.generation, false);
                window.refreshScriptRetryToolbar?.();
                if (getStartOverRefusalKind(e?.messageKey)) {
                    // A restart refusal is a read answer, not a failed read (#2797).
                    renderStartOverRequired({message_key: e.messageKey, detail: describeApiError(e)});
                    return;
                }
                if (panel) {
                    panel.style.display = '';
                    panel.innerHTML = `<div class="card-body small text-danger" role="status" aria-live="polite">${escapeHtml(getActionErrorMessage(
                        t('script.recovery.status-unreadable', 'Recovery status could not be read'), e,
                        t('script.recovery.status-unreadable-detail', 'This does not mean the run is unrecoverable. Use Check recovery status to read the checkpoint state before starting generation again.')))}</div>
                        <div class="card-body border-top"><button type="button" class="btn btn-sm btn-outline-secondary" onclick="refreshScriptRecovery()">${escapeHtml(t('script.recovery.status-unreadable-check', 'Check recovery status'))}</button></div>`;
                }
                showActionError(t('script.recovery.status-unreadable', 'Recovery status could not be read'), e,
                    t('script.recovery.status-unreadable-recovery', 'Retry stays unavailable until the status is confirmed. Use Check recovery status in the recovery panel before starting generation again.'), 'warning');
            }
        }

        function renderStartOverRequired(recovery) {
            const panel = document.getElementById('script-recovery-panel');
            if (!panel) { return; }
            window._scriptRecoveryDetail = null;
            const kind = getStartOverRefusalKind(recovery.message_key);
            const sourceCut = kind === 'source';
            const setupChanged = kind === 'setup';
            const refused = kind === 'refused';
            const title = sourceCut
                ? t('script.recovery.source-cut-title', 'Saved chunk boundary splits a phrase')
                : setupChanged
                    ? t('script.recovery.setup-changed-title', 'Setup changed since this run started')
                    : refused
                        ? t('script.recovery.refused-title', 'This run cannot resume')
                        : t('script.recovery.cast-changed-title', 'Approved cast changed');
            const explanation = sourceCut
                ? t('safety.generation.recovery_source_cut', 'A saved chunk boundary splits a destination. Use Start over with a chunk size that keeps the phrase together.')
                : setupChanged || refused
                    ? recovery.detail
                    : recovery.detail || t('script.recovery.cast-changed-detail', 'The approved cast changed since this run started, so it cannot resume; start a new run. The saved checkpoint was preserved.');
            const guidance = sourceCut || setupChanged || refused ? '' : t('script.recovery.cast-changed-guidance', 'Your checkpoint, manifest and cast were preserved. Use Start over to generate again with the approved cast.');
            showToast(explanation, 'warning', 12000);
            panel.style.display = '';
            panel.innerHTML = `
                <div role="status" aria-live="polite" aria-atomic="true">
                    <div class="card-header"><strong>${escapeHtml(title)}</strong></div>
                    <div class="card-body">
                        <p style="white-space: pre-line">${escapeHtml(explanation)}</p>
                        ${guidance ? `<p class="small text-muted">${escapeHtml(guidance)}</p>` : ''}
                        <button type="button" class="btn btn-outline-warning" onclick="document.getElementById('btn-gen-script-fresh').click()"><i class="fas fa-undo me-1" aria-hidden="true"></i>${escapeHtml(t('script.recovery.cast-changed-start-over', 'Start over'))}</button>
                    </div>
                </div>`;
        }

        // Failed-request recovery panel (issue #522 s23): where it failed, every
        // attempt with its HTTP status and category, the source, the exact
        // prompt, and the three ways out — resume, paste a segmentation, or
        // narrate the chunk as-is (split only at its quote marks).
        function renderScriptRecovery(detail) {
            const panel = document.getElementById('script-recovery-panel');
            if (!panel) {
                return;
            }
            if (!detail) {
                window._scriptRecoveryDetail = null;
                panel.style.display = 'none';
                panel.innerHTML = '';
                return;
            }
            window._scriptRecoveryDetail = detail;
            const last = detail.last_error || {};
            const lastCause = formatScriptLlmError(last.message_key, last.message_values);
            const lastErrorText = lastCause || last.error;
            const formatFailureCodes = (record, category) => {
                const codes = Array.isArray(record.failure_codes) ? record.failure_codes : [];
                const labels = codes.map(code => {
                    const rules = record.quote_rules && Object.hasOwn(record.quote_rules, code)
                        ? record.quote_rules[code] : null;
                    return Array.isArray(rules) && rules.length ? `${code} (${rules.join(', ')})` : code;
                });
                if (category && !codes.includes(category)) {
                    labels.unshift(category);
                }
                return labels.join(', ');
            };
            const stopMessage = (() => {
                switch (detail.stop_reason) {
                    case 'deterministic_repeat': return t('script.recovery.stop-repeat', 'At temperature zero, another retry would repeat the same request.');
                    case 'retries_exhausted': return t('script.recovery.stop-retries', 'The retry limit was reached.');
                    case 'split_exhausted': return t('script.recovery.stop-split', 'The chunk could not be split further.');
                    case 'token_budget_exhausted': return t('script.recovery.stop-tokens', 'The reply reached the token limit.');
                    case 'reasoning_overflow': return t('script.recovery.stop-reasoning', 'The model ran out of tokens while reasoning.');
                    case 'source_cut': return t('script.recovery.stop-cut', 'A chunk boundary needs review.');
                    case 'recombination_rejected': return t('script.recovery.stop-join', 'The combined parts failed validation.');
                    case 'api_error': return t('script.recovery.stop-api', 'The model request failed.');
                    default: return '';
                }
            })();
            const attemptRows = (detail.attempts || []).map(a => {
                const attemptError = formatScriptLlmError(a.message_key, a.message_values) || a.error || '';
                return `
                <tr>
                    <td>${escapeHtml(String(a.attempt ?? ''))}</td>
                    <td>${escapeHtml(a.outcome || '')}</td>
                    <td>${a.http_status != null ? escapeHtml(String(a.http_status)) : '—'}</td>
                    <td>${escapeHtml(a.error_category || formatFailureCodes(a))}</td>
                    <td>${a.finish_reason ? escapeHtml(a.finish_reason) : ''}${a.completion_tokens != null ? ' · ' + escapeHtml(t('script.recovery.tokens-unit', '{count} tok', {count: a.completion_tokens})) : ''}</td>
                    <td>${a.next_retry_seconds != null ? escapeHtml(t('script.recovery.seconds-unit', '{count} s', {count: a.next_retry_seconds})) : '—'}</td>
                    <td class="text-truncate" style="max-width: 24em;" title="${escapeHtml(attemptError)}">${escapeHtml(attemptError)}</td>
                </tr>`;
            }).join('');
            const profile = detail.retry_profile || {};
            const isAttribute = detail.failed_pass === 'attribute';
            const where = isAttribute
                ? escapeHtml(t('script.recovery.where-batch', 'batch of {entries} entries (script entries {first}–{last})', {entries: (detail.batch_entries || []).length, first: String((detail.batch_indices || [])[0] ?? '?'), last: String((detail.batch_indices || []).slice(-1)[0] ?? '?')}))
                : escapeHtml(t('script.recovery.where-chunk', 'chunk {chunk} of {total}', {chunk: String(detail.failed_chunk), total: String(detail.chunks_total)}));
            const pasteHint = isAttribute
                ? `${t('script.recovery.attribute-hint', 'Speakers JSON, one per batch entry (n as shown). NARRATOR lines stay NARRATOR.')} <code>[{"n":0,"speaker":"NAME"}, …]</code>`
                : `${t('script.recovery.segment-hint', 'Segmentation JSON, every word of the source, in order.')} <code>[{"type":"NARRATOR"|"SPOKEN"${detail.model_system ? '|"SYSTEM"' : ''},"text":"..."}]</code>`;
            const skipLabel = isAttribute ? t('script.recovery.skip-attribute', 'Mark speakers UNKNOWN') : t('script.recovery.skip-segment', 'Narrate as-is');
            panel.style.display = '';
            panel.innerHTML = `
                <div class="card-header"><strong>${t('script.recovery.title', 'Script generation needs your help')}</strong></div>
                <div class="card-body">
                    <p>${t('script.recovery.intro', 'Generation stopped because the model did not return a usable result. Review this section, then retry, use Copy prompt with another model, paste a result for validation, or use the fallback action below.')}</p>
                    ${lastCause ? `<p class="mb-2" data-recovery-cause>${escapeHtml(lastCause)}</p>` : ''}
                    <details class="mb-3">
                        <summary>${t('script.recovery.technical', 'Technical details')}</summary>
                    <strong><i class="fas fa-triangle-exclamation me-1"></i>${escapeHtml(t('script.recovery.stopped-at', 'Generation stopped at {pass} · {where}', {pass: detail.failed_pass || t('script.recovery.pass-segment', 'segment'), where}))}</strong>
                    <span class="small text-muted">${escapeHtml(t('script.recovery.profile-line', '{done} chunks accepted · retries {limit}, backoff {seconds}s ×{multiplier} ±{jitter}%, on exhaustion: {mode}', {done: String(detail.chunks_done), limit: String(profile.api_retry_limit ?? t('script.recovery.default', 'default')), seconds: String(profile.retry_initial_delay_seconds), multiplier: String(profile.retry_multiplier), jitter: Math.round((profile.retry_jitter || 0) * 100), mode: profile.on_api_exhaustion || 'fail'}))}</span>
                    <div class="small mb-2">${escapeHtml(t('script.recovery.last-error', 'Last error: {category}', {category: lastCause || formatFailureCodes(detail, last.category) || detail.reason || t('script.recovery.unknown', 'unknown')}))}${last.http_status != null ? ' ' + escapeHtml(t('script.recovery.http', '(HTTP {status})', {status: String(last.http_status)})) : ''}${!lastCause && lastErrorText ? ` — ${escapeHtml(lastErrorText)}` : ''}${isAttribute && detail.roster ? `<br>${escapeHtml(t('script.recovery.roster', 'Roster: {names}', {names: detail.roster.join(', ')}))}` : ''}</div>
                    ${stopMessage ? `<div class="small mb-2">${escapeHtml(stopMessage)}</div>` : ''}
                    <div class="table-responsive mb-2">
                        <table class="table table-sm small mb-0">
                            <thead><tr><th>#</th><th>${t('script.recovery.col-outcome', 'Outcome')}</th><th>${t('script.recovery.col-http', 'HTTP')}</th><th>${t('script.recovery.col-category', 'Category / codes')}</th><th>${t('script.recovery.col-finish', 'Finish')}</th><th>${t('script.recovery.col-retry', 'Next retry')}</th><th>${t('script.recovery.col-error', 'Error')}</th></tr></thead>
                            <tbody>${attemptRows || `<tr><td colspan="7" class="text-muted">${t('script.recovery.no-attempts', 'No attempt records for this chunk.')}</td></tr>`}</tbody>
                        </table>
                    </div>
                    </details>
                    <div class="row g-2">
                        <div class="col-md-6">
                            <label class="form-label small mb-1">${isAttribute ? t('script.recovery.batch-entries', 'Batch entries') : t('script.recovery.source-chunk', 'Source chunk')}</label>
                            <textarea class="form-control font-monospace" rows="8" readonly style="font-size: 0.8em;">${escapeHtml(detail.source || '')}</textarea>
                        </div>
                        <div class="col-md-6">
                            <label class="form-label small mb-1" for="script-recovery-inject">${pasteHint}</label>
                            <textarea class="form-control font-monospace" id="script-recovery-inject" rows="8" style="font-size: 0.8em;" placeholder='${isAttribute ? '[{"n": 0, "speaker": "NAME"}]' : '[{"type": "SPOKEN", "text": "..."}, {"type": "NARRATOR", "text": "..."}]'}'></textarea>
                        </div>
                    </div>
                    <div id="script-recovery-findings" class="small text-danger mt-2"></div>
                    <div class="d-flex flex-wrap gap-2 mt-2">
                        <button id="script-recovery-retry" class="btn btn-sm btn-primary" onclick="retryScriptGeneration()"${isScriptRetryBusy() ? ' disabled' : ''}><i class="fas fa-rotate-right me-1"></i>${t('script.recovery.retry', 'Retry this chunk')}</button>
                        <button class="btn btn-sm btn-outline-secondary" onclick="onCopyRecoveryPrompt()"><i class="fas fa-copy me-1"></i>${t('script.recovery.copy-prompt', 'Copy prompt')}</button>
                        <button class="btn btn-sm btn-outline-success" onclick="onInjectRecoverySegmentation()"><i class="fas fa-file-import me-1"></i>${t('script.recovery.apply-segmentation', 'Validate & apply segmentation')}</button>
                        <button class="btn btn-sm btn-outline-warning" onclick="onSkipRecoveryChunk()"><i class="fas fa-forward me-1"></i>${skipLabel}</button>
                    </div>
                </div>`;
        }

        async function onCopyRecoveryPrompt() {
            const detail = window._scriptRecoveryDetail;
            if (!detail || !detail.prompt || window._scriptRecoveryPending || window._scriptRecoveryRunActive) {
                return;
            }
            const text = `SYSTEM:\n${detail.prompt.system}\n\nUSER:\n${detail.prompt.user}`;
            await copyToClipboard(text, t('core.copy.subject-prompt', 'Prompt'));
        }

        function renderRecoveryFindings(detail) {
            const el = document.getElementById('script-recovery-findings');
            if (!el) {
                return;
            }
            if (!detail) {
                el.innerHTML = '';
                return;
            }
            const findings = (detail.findings || []).map(f => `<li>${escapeHtml(f.message || f.code || JSON.stringify(f))}${f.entry_number ? ` ${escapeHtml(t('script.recovery.entry-number', '(entry {number})', {number: String(f.entry_number)}))}` : ''}</li>`).join('');
            el.innerHTML = `<div>${escapeHtml(detail.message || t('script.recovery.rejected', 'Rejected.'))}</div>${findings ? `<ul class="mb-0">${findings}</ul>` : ''}`;
        }

        async function onInjectRecoverySegmentation() {
            const detail = window._scriptRecoveryDetail;
            const book = currentBookFilename;
            const generation = window._scriptRecoveryGeneration || 0;
            const box = document.getElementById('script-recovery-inject');
            if (!box || !isScriptRecoveryDetailCurrent(detail, book, generation)) {
                return;
            }
            let entries;
            try {
                entries = JSON.parse(box.value);
            } catch (e) {
                renderRecoveryFindings({ message: t('script.recovery.not-json', 'Not valid JSON: {message}', {message: e.message}) });
                return;
            }
            if (!Array.isArray(entries)) {
                renderRecoveryFindings({ message: t('script.recovery.expected-array', 'Expected a JSON array of entries, each with a type and a text.') });
                return;
            }
            try {
                const result = await API.post('/api/generate_script/inject', { chunk: detail.failed_chunk, entries });
                if (!isScriptRecoveryDetailCurrent(detail, book, generation)) { return; }
                renderRecoveryFindings(null);
                showToast(t('script.recovery.accepted', 'Accepted ({resolution}). Resume to continue.', {resolution: result.resolution}), 'success');
                await refreshScriptRecovery();
            } catch (e) {
                if (!isScriptRecoveryDetailCurrent(detail, book, generation)) { return; }
                renderRecoveryFindings(e.detail && typeof e.detail === 'object' ? e.detail : { message: describeApiError(e) });
            }
        }

        async function onSkipRecoveryChunk() {
            const detail = window._scriptRecoveryDetail;
            const book = currentBookFilename;
            const generation = window._scriptRecoveryGeneration || 0;
            if (!isScriptRecoveryDetailCurrent(detail, book, generation)) {
                return;
            }
            const question = detail.failed_pass === 'attribute'
                ? t('script.recovery.skip-question-attribute', 'Label every spoken line in this batch UNKNOWN and continue? You can fix speakers in the Editor afterwards.')
                : t('script.recovery.skip-question-segment', 'Put chunk {chunk} into the script split only at its quote marks (no speaker attribution beyond NARRATOR/SPOKEN)? Nothing is dropped.', {chunk: detail.failed_chunk});
            const chunk = detail.failed_chunk;
            const pass = detail.failed_pass;
            if (!await showConfirm(question, {title: t('script.recovery.fallback-title', 'Continue with fallback script?'), actionLabel: t('script.recovery.fallback-action', 'Use fallback'), danger: false})) { return; }
            if (!isScriptRecoveryDetailCurrent(detail, book, generation)
                || detail.failed_chunk !== chunk || detail.failed_pass !== pass) {
                showToast(t('safety.script.recovery_changed_review', 'The book or recovery section changed. Review the latest recovery details before continuing.'), 'warning'); return;
            }
            try {
                const result = await API.post('/api/generate_script/skip', { chunk });
                if (!isScriptRecoveryDetailCurrent(detail, book, generation)) { return; }
                showToast(t('script.recovery.accepted', 'Accepted ({resolution}). Resume to continue.', {resolution: result.resolution}), 'success');
                await refreshScriptRecovery();
            } catch (e) {
                if (!isScriptRecoveryDetailCurrent(detail, book, generation)) { return; }
                renderRecoveryFindings(e.detail && typeof e.detail === 'object' ? e.detail : { message: describeApiError(e) });
            }
        }

        window.retryScriptGeneration = async () => {
            const admission = captureScriptRetryAdmission();
            if (!admission.current() || !admission.claim()) { return; }
            const retryBtn = document.getElementById('btn-retry-script');
            retryBtn.disabled = true;
            try {
                const recovery = await readScriptRecoveryStatus();
                if ((!admission.current() && !admission.restored()) || !admission.confirmed()
                    || !admission.isLatestRetry() || !admission.reclaim()
                    || !admission.claimCurrent()) { return; }
                if (getScriptRecoveryAction(recovery) !== 'retry') {
                    showToast(t('script.recovery.retry-withheld', 'Recovery is no longer confirmed. Check recovery status before resuming.'), 'warning');
                    refreshScriptRecovery();
                    return;
                }
                const payload = {};
                if (recovery.legacy_confirmation) {
                    const confirmed = await showConfirm(
                        formatUiSafetyText('safety.script.legacy_checkpoint', 'This older checkpoint does not record which book it belongs to. Resume only if you recognize it as progress for the currently selected book. The source and generation settings must still match.'),
                        {title: t('safety.script.legacy_checkpoint.title', 'Confirm older checkpoint'), actionLabel: t('script.recovery.resume-checkpoint', 'Resume this checkpoint')});
                    if (!confirmed) { return; }
                    if ((!admission.current() && !admission.restored()) || !admission.confirmed()
                    || !admission.isLatestRetry() || !admission.reclaim()
                    || !admission.claimCurrent()) { return; }
                    payload.legacy_checkpoint_token = recovery.legacy_confirmation.checkpoint_token;
                    payload.legacy_book_token = recovery.legacy_confirmation.book_token;
                }
                if ((!admission.current() && !admission.restored()) || !admission.confirmed()
                    || !admission.isLatestRetry() || !admission.reclaim()
                    || !admission.claimCurrent()) { return; }
                admission.markSubmitted();
                const result = await API.post('/api/generate_script/retry', payload);
                const acceptedNow = window._scriptRecoveryAcceptedRun || 0;
                if (acceptedNow && acceptedNow !== admission.submissionToken()
                    && !window.isScriptRunDelivered(acceptedNow)) { return; }
                const runToken = window.reserveScriptRecoveryRun('retry', !admission.selectionCurrent());
                const selectionCurrent = admission.selectionCurrent();
                if (window.confirmScriptRecoveryRun(runToken, 'retry', !selectionCurrent, result?.task_claim_id)) {
                    if (selectionCurrent) { retryBtn.style.display = 'none'; }
                    pollScriptLogs('script', null, runToken);
                }
            } catch (e) {
                if (!admission.selectionCurrent() || !admission.isLatestRetry() || !admission.claimCurrent()) { return; }
                if (!admission.wasSubmitted()
                    && (admission.statusSuperseded() || admission.readSuperseded())) { return; }
                showActionError(t('script.recovery.resume-failed', 'Script resume was not confirmed'), e, t('script.recovery.resume-recovery', 'Check the Script task state, recovery panel and Test Connection in Setup before resuming again.'), 'warning');
                refreshScriptRecovery();
            } finally {
                admission.release();
            }
        };

