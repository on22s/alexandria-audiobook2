        // Generate resumes saved progress for the same text and settings;
        // Start over asks for a fresh run (#597). Same handler, one flag.
        let _scriptStartOver = false;
        let _scriptStartOverDispatch = 0;
        let _scriptStartOverInFlight = false;
        const SCRIPT_RESTART_OWNER_CHANGED = 'The task that was cancelled is no longer the current run.';
        // Start over while a run is active (#613): the server answers 409
        // ("Script generation is running") and the page showed nothing. Now the
        // click means "cancel this run, then start again": confirm, cancel,
        // wait for the task to report not running (bounded), then generate.
        function isScriptStopped(status) {
            return status?.running === false && !status.ownership_unconfirmed;
        }

        function isExpectedScriptStop(status, claimId, startTime) {
            if (!isScriptStopped(status)) { return false; }
            const endedClaim = status.worker_claim_id || status.task_claim_id;
            return endedClaim
                ? endedClaim === claimId
                : Number.isFinite(startTime) && status.start_time === startTime;
        }

        function reportScriptRestartFailure(error) {
            showActionError(t('script.start.restart-failed', 'Start over could not be completed'), error,
                t('script.start.restart-recovery', 'Check the Script task state and start again after it stops.'), 'warning');
        }

        async function waitForScriptToStop(expectedClaimId, {
            isCurrent = () => true, maxMs = 30000, checks = Infinity, intervalMs = 500,
            keepHistoricalStop = () => false, startTime,
        } = {}) {
            const started = Date.now();
            for (let attempt = 0; attempt < checks && Date.now() - started < maxMs && isCurrent(); attempt++) {
                let status;
                try { status = await API.get('/api/status/script'); } catch (e) { return false; }
                if (status?.worker_pending) {
                    await new Promise(r => setTimeout(r, intervalMs));
                    continue;
                }
                if (isScriptStopped(status)) {
                    if (isExpectedScriptStop(status, expectedClaimId, startTime)) {
                        return isCurrent() || keepHistoricalStop() ? status : false;
                    }
                    if (isCurrent()) { throw Error('The terminal status did not identify the run that was cancelled.'); }
                    return false;
                }
                if (!isCurrent() || (status?.task_claim_id && status.task_claim_id !== expectedClaimId)) { return false; }
                await new Promise(r => setTimeout(r, intervalMs));
            }
            return false;
        }

        function matchesScriptRestartOwner(claimId, originalToken) {
            const token = window._scriptRecoveryRunToken || 0;
            const record = window.getScriptAdmissionByToken?.(token);
            if ((record?.restartInvalidated || record?.restartContended)
                && record.restartClaimId === claimId) { return false; }
            // Reattachment can assign the same server owner its first browser token.
            if (record?.claimId) { return record.claimId === claimId; }
            return token === originalToken;
        }

        function bindScriptRestartTarget(scope, record) {
            if (record.restartClaimId && record.restartClaimId !== scope.claimId) {
                delete record.restartStop;
                delete record.restartInvalidated;
                delete record.restartContended;
            }
            record.restartClaimId = scope.claimId;
            record.restartStartTime = scope.startTime;
            scope.record = record;
        }

        async function stopScriptForRestart(claimId, isCurrent, source, waitOptions) {
            if (!claimId || !isCurrent()) { return false; }
            const status = await API.get('/api/status/script').catch(() => null);
            if (!isCurrent() || !status?.running || status.ownership_unconfirmed || status.worker_pending
                || status.task_claim_id !== claimId) { return false; }
            const current = window.getScriptAdmissionByToken?.(window._scriptRecoveryRunToken);
            const pending = current?.source === 'generate' && current.state === 'provisional' ? current : null;
            const target = pending || (current?.claimId === claimId ? current : null);
            if (pending?.restartClaimId && pending.restartClaimId !== claimId) { return false; }
            const scope = {claimId, startTime: status.start_time, record: null};
            if (target) { bindScriptRestartTarget(scope, target); }
            window._scriptRestartScope = scope;
            try {
                try {
                    await API.post('/api/generate_script/cancel', {expected_claim_id: claimId});
                } catch (e) { return false; }
                if (!isCurrent()) { return false; }
                _resetPauseBtn('btn-pause-script');
                const stopped = await waitForScriptToStop(claimId, {
                    ...waitOptions, isCurrent, keepHistoricalStop: () => !!scope.record, startTime: scope.startTime,
                });
                if (!stopped) { return false; }
                const stoppedRun = scope.record;
                if (stoppedRun) {
                    stoppedRun.restartStop = stopped;
                    if (!isCurrentScriptRecoveryRun(stoppedRun.token) && stoppedRun.claimId === claimId
                        && (stoppedRun.state === 'accepted' || stoppedRun.state === 'superseded')) {
                        completeScriptAdmission(stoppedRun, stopped, source);
                    }
                }
                if (!isCurrent()) { return false; }
                const record = window.getScriptAdmissionByToken?.(window._scriptRecoveryAcceptedRun);
                if (record?.claimId === claimId) { window.onScriptTaskTerminal?.(stopped, record.token, source); }
                return stopped;
            } finally {
                window._scriptRestartScope = null;
            }
        }

        function queueScriptRestart(claimId) {
            const runToken = window._scriptRecoveryRunToken;
            window._scriptQueuedRestart = {
                selection: makeScriptRecoveryStatus(window._scriptRecoveryGeneration || 0, true),
                epoch: window._bookSelectionEpoch,
                runToken,
                claimId,
            };
            showToast(t('script.start.restart-queued', 'Start over is queued until the current start finishes.'), 'info');
        }

        function getQueuedScriptRestartTarget(queued) {
            const target = window.getScriptAdmissionByToken?.(queued.runToken);
            if ((queued.claimId && queued.claimId !== target?.claimId)
                || (target?.restartClaimId && (target.restartInvalidated || target.claimId !== target.restartClaimId))) {
                throw Error(SCRIPT_RESTART_OWNER_CHANGED);
            }
            return target;
        }

        function launchQueuedScriptRestart(target, stopped) {
            if (!stopped || !matchesScriptRestartOwner(target.claimId, target.token)) {
                throw Error('previous run still active');
            }
            window._scriptStartOver = true;
            _scriptStartOver = true;
            window._scriptRestartFromClaimId = target.claimId;
            const launch = document.getElementById('btn-gen-script');
            if (launch) { launch.disabled = false; launch.click(); }
        }

        document.getElementById('btn-gen-script-fresh').addEventListener('click', async () => {
            if (_scriptStartOverInFlight) { return; }
            if (document.getElementById('script-batch-mode')?.checked) {
                showToast(t('script.start-over.single-book', 'Start over applies to a single book. Turn off Batch Mode to use it.'), 'warning');
                return;
            }
            const book = currentBookFilename;
            const batch = !!document.getElementById('script-batch-mode')?.checked;
            const epoch = window._bookSelectionEpoch;
            const bookEpoch = window._scriptRecoveryBookEpoch || 0;
            const dispatch = _scriptStartOverDispatch;
            const runToken = window._scriptRecoveryRunToken || 0;
            const isCurrent = () => book === currentBookFilename && batch === !!document.getElementById('script-batch-mode')?.checked
                && epoch === window._bookSelectionEpoch && bookEpoch === (window._scriptRecoveryBookEpoch || 0);
            let state;
            try {
                state = await API.get('/api/status/script');
                if (!state) { throw Error('Script status is unavailable'); }
            }
            catch (e) {
                console.error('Could not check Script status before starting over:', e);
                showToast(t('script.start-over.status-unavailable', 'Script status could not be checked. Check that Alexandria is running, then try Start over again.'), 'warning');
                return;
            }
            const running = !!(state.running || state.ownership_unconfirmed);
            if (state.worker_pending) {
                showToast(t('script.start.restart-recovery', 'Check the Script task state and start again after it stops.'), 'warning');
                return;
            }
            const claimId = state.ownership_unconfirmed ? null : state.task_claim_id;
            const ownsConsentRun = () => running
                ? matchesScriptRestartOwner(claimId, runToken)
                : runToken === (window._scriptRecoveryRunToken || 0);
            const question = running
                ? 'Cancel the current run, discard its saved progress, and start again from chunk 1?'
                : 'Discard the saved progress for this text and start again from chunk 1?';
            if (!await showConfirm(question, {title: 'Discard script progress?', actionLabel: 'Start over', danger: true})) { return; }
            if (!isCurrent()) { showToast(t('script.start-over.changed', 'The book or Batch Mode changed. Review it before starting over.'), 'warning'); return; }
            if (_scriptStartOverInFlight || dispatch !== _scriptStartOverDispatch) { return; }
            if (running && (!claimId || !ownsConsentRun())) {
                showToast(t('script.start.restart-recovery', 'Check the Script task state and start again after it stops.'), 'warning');
                return;
            }
            if (!ownsConsentRun()) { return; }
            // Claim the entire handoff before checking the owner or sending Cancel.
            _scriptStartOverInFlight = true;
            _scriptStartOverDispatch++;
            try {
                if (running) {
                    const stopped = await stopScriptForRestart(claimId,
                        () => isCurrent() && ownsConsentRun(), 'start-over');
                    if (!isCurrent()) { return; }
                    if (!ownsConsentRun()) { throw Error(SCRIPT_RESTART_OWNER_CHANGED); }
                    if (!stopped) {
                        showToast(t('script.start-over.not-stopped', 'The run has not stopped yet - try Start over again in a moment.'), 'warning');
                        return;
                    }
                    if (window._scriptGeneratePending) {
                        queueScriptRestart(claimId);
                        return;
                    }
                }
                if (!isCurrent()) { showToast(t('script.start-over.changed', 'The book or Batch Mode changed. Review it before starting over.'), 'warning'); return; }
                _scriptStartOver = true;
                window._scriptStartOver = true;
                window._scriptRestartFromClaimId = running ? claimId : null;
                // the page's own poller re-enables Generate a tick after the run
                // stops; a click on a still-disabled button is silently dropped
                document.getElementById('btn-gen-script').disabled = false;
                document.getElementById('btn-gen-script').click();
            } catch (e) {
                reportScriptRestartFailure(e);
            } finally {
                _scriptStartOverInFlight = false;
            }
        });
        let bookPreflightJob = null;
        let bookPreflightPending = false;

        function renderBookPreflightVisibility() {
            const batch = !!document.getElementById('script-batch-mode')?.checked;
            document.getElementById('btn-gen-script-fresh').style.display = batch ? 'none' : '';
            const controls = document.getElementById('book-preflight-controls');
            if (controls) { controls.hidden = batch && !bookPreflightPending && !bookPreflightJob; }
            document.getElementById('btn-book-preflight').style.display = batch ? 'none' : '';
        }

        function renderBookPreflight(result) {
            const panel = document.getElementById('book-preflight-result');
            panel.style.display = '';
            const stale = result.source_is_current === false
                ? `<div class="text-warning">${escapeHtml(t('script.preflight.source-changed', 'The selected source has changed. This result belongs to the earlier source.'))}</div>` : '';
            const summary = result.summary;
            let details = '';
            if (summary) {
                const plan = summary.planned_calls || {};
                details = `<div>${escapeHtml(t('script.preflight.planned-calls', 'Predicted full-book calls: Step 1 {step1}, Step 2 {step2}, Step 3 {step3}. Retries can add calls.', {step1: plan[1] ?? 0, step2: plan[2] ?? 0, step3: plan[3] ?? 0}))}</div>`;
                details += (summary.samples || []).map(sample => {
                    const codes = Object.entries(sample.failure_codes || {}).map(([code, count]) => `${code}: ${count}`).join(', ');
                    return `<div>${escapeHtml(t('script.preflight.sample-row', '{label} sample, source chunk {chunk}: {status}', {label: sample.label, chunk: sample.chunk_index + 1, status: sample.status}))}${codes ? ` — ${escapeHtml(codes)}` : ''}${sample.error ? ` — ${escapeHtml(formatTaskLogLine(sample.error))}` : ''}</div>`;
                }).join('');
            }
            panel.innerHTML = `<strong>${escapeHtml(t('script.preflight.heading', 'Book test: {status}', {status: result.status}))}</strong> · ${escapeHtml(result.source_filename || '')}${stale}${details}${result.error ? `<div class="text-danger">${escapeHtml(result.error)}</div>` : ''}<div class="text-muted">${escapeHtml(t('script.preflight.guidance', 'Samples use the configured model and prompts. Passing samples does not establish full-book accuracy. Adjust settings or start generation when ready.'))}</div>`;
            document.getElementById('btn-cancel-book-preflight').style.display = result.status === 'running' ? '' : 'none';
            renderBookPreflightVisibility();
        }

        function getLoadedScriptSourceFilename() {
            return currentBookFilename || '';
        }

        window.startBookPreflight = async () => {
            if (bookPreflightPending || bookPreflightJob) { return; }
            if (document.getElementById('script-batch-mode')?.checked) {
                showToast(t('script.preflight.batch-mode', 'Switch off Batch Mode to test one book with the LLM.'), 'warning');
                return;
            }
            const source = getLoadedScriptSourceFilename();
            if (!source) { showToast(t('script.preflight.no-source', 'Select or upload a book before running preflight.'), 'warning'); return; }
            const button = document.getElementById('btn-book-preflight');
            bookPreflightPending = true;
            button.disabled = true;
            try {
                if (!(await confirmIfRemote(t('core.remote.task.book-sample-test', 'this book sample test'), true))) { return; }
                if (document.getElementById('script-batch-mode')?.checked) { return; }
                if (source !== getLoadedScriptSourceFilename()) {
                    showToast(t('script.preflight.book-changed', 'The loaded book changed. Review it before running preflight.'), 'warning'); return;
                }
                const result = await API.post('/api/generate_script/preflight', {
                    strip_front_matter: _isStripFrontMatterChecked(),
                    ...(_isLiteralSourcePreservingChecked() ? {literal_source_preserving: true} : {}),
                    first_person_narrator: document.getElementById('script-first-person-narrator').value.trim() || null
                });
                const job = result.job_id;
                bookPreflightJob = job;
                renderBookPreflight(result);
                _startPolling('book_preflight', () => API.get(`/api/generate_script/preflight/${job}`, {timeoutMs: 10000}), {
                    doneCheck: data => data.job_id === job && data.status !== 'running',
                    onTick: async data => {
                        if (bookPreflightJob !== job || data.job_id !== job) { return; }
                        renderBookPreflight(data);
                        // A Manual LLM waits for answers here, as Generate does (#1920).
                        const status = await API.get('/api/status/script', {timeoutMs: 10000});
                        if (bookPreflightJob === job) { renderManualRequest(status, 'script'); }
                    },
                    onDone: data => {
                        if (bookPreflightJob !== job || data.job_id !== job) { return; }
                        renderManualRequest({ running: false }, 'script');
                        bookPreflightJob = null;
                        button.disabled = false;
                        renderBookPreflightVisibility();
                    }
                });
            } catch (error) {
                showActionError(t('script.preflight.unconfirmed', 'Book test was not confirmed'), error, t('script.preflight.unconfirmed-recovery', 'Review the current book-test status and selected source before testing or cancelling again.'));
            } finally {
                bookPreflightPending = false;
                button.disabled = bookPreflightJob !== null;
                renderBookPreflightVisibility();
            }
        };

        window.cancelBookPreflight = async () => {
            const job = bookPreflightJob;
            if (!job) { return; }
            try {
                await API.post(`/api/generate_script/preflight/${job}/cancel`, {});
                showToast(t('script.preflight.cancel-queued', 'Book-test cancellation queued; waiting for the worker to exit.'), 'info');
            } catch (error) {
                showActionError(t('script.preflight.unconfirmed', 'Book test was not confirmed'), error, t('script.preflight.unconfirmed-recovery', 'Review the current book-test status and selected source before testing or cancelling again.'));
            }
        };
        // End book-preflight controls.

        document.getElementById('btn-gen-script').addEventListener('click', async () => {
            if (document.getElementById('btn-gen-script').disabled) { return; }
            const startOver = window._scriptStartOver === undefined ? _scriptStartOver : window._scriptStartOver;
            const expectedRestartClaimId = window._scriptRestartFromClaimId;
            const restartToken = window._scriptRecoveryRunToken || 0;
            _scriptStartOver = false;
            window._scriptStartOver = false;
            window._scriptRestartFromClaimId = null;
            const batchMode = document.getElementById('script-batch-mode');
            if (batchMode.checked) {
                return _startBatchScript();
            }

            const fileInput = document.getElementById('file-upload');
            const statusEl = document.getElementById('upload-status');

            const hasLoadedFile = !!getLoadedScriptSourceFilename();
            if (!hasLoadedFile && fileInput.files.length === 0) {
                statusEl.innerHTML = `<span class="text-danger"><i class="fas fa-exclamation-triangle me-1"></i>${escapeHtml(t('script.upload.select-file', 'Please select a text file first using the file picker above.'))}</span>`;
                return;
            }

            const confirmedSelection = makeScriptRecoveryStatus(
                window._scriptRecoveryGeneration || 0, true);
            const confirmedEpoch = window._bookSelectionEpoch;
            // Single-book runs were never gated: a remote ACTIVE profile is a
            // visible choice in Setup. A remote FAILOVER target is not, so the
            // same prompt covers it here.
            if (!(await ensureScriptStartConfirmed('this script generation', true))) { return; }
            if (!scriptRecoverySelectionMatches(confirmedSelection)
                || confirmedEpoch !== window._bookSelectionEpoch) { return; }
            if (expectedRestartClaimId && !matchesScriptRestartOwner(expectedRestartClaimId, restartToken)) {
                reportScriptRestartFailure(Error(SCRIPT_RESTART_OWNER_CHANGED));
                return;
            }

            const genBtn = document.getElementById('btn-gen-script');
            const cancelBtn = document.getElementById('btn-cancel-script');
            const pauseBtn = document.getElementById('btn-pause-script');
            const retryBtn = document.getElementById('btn-retry-script');
            genBtn.disabled = true;
            retryBtn.style.display = 'none';
            cancelBtn.style.display = 'inline-block';
            pauseBtn.style.display = 'inline-block';
            pauseBtn.innerHTML = `<i class="fas fa-pause me-1"></i>${escapeHtml(t('core.pause.pause', 'Pause'))}`;
            pauseBtn.classList.remove('btn-outline-success');
            pauseBtn.classList.add('btn-outline-warning');
            _resetPauseBtn('btn-pause-script');

            if (window._scriptGeneratePending) {
                if (startOver) { queueScriptRestart(expectedRestartClaimId); }
                return;
            }
            window._scriptGeneratePending = true;
            const submittedSelection = makeScriptRecoveryStatus(
                window._scriptRecoveryGeneration || 0, true);
            const predecessor = expectedRestartClaimId ? window._scriptRecoveryRunToken : 0;
            const runToken = window.reserveScriptRecoveryRun('generate');
            if (predecessor) {
                const replacement = window.getScriptAdmissionByToken?.(runToken);
                if (replacement) { replacement.restartPredecessor = predecessor; }
            }
            let selectionUnverified = false;
            try {
                const options = {
                    strip_front_matter: _isStripFrontMatterChecked(),
                    ...(_isLiteralSourcePreservingChecked() ? {literal_source_preserving: true} : {}),
                    first_person_narrator:
                        document.getElementById('script-first-person-narrator').value.trim() || null,
                    start_over: startOver,
                    ...(expectedRestartClaimId ? {expected_restart_claim_id: expectedRestartClaimId} : {}),
                };
                let result;
                try {
                    result = await API.post('/api/generate_script', options);
                } catch (error) {
                    const proof = error?.data?.discard_confirmation;
                    const isCurrent = () => isCurrentScriptRecoveryRun(runToken)
                        && scriptRecoverySelectionMatches(submittedSelection)
                        && confirmedEpoch === window._bookSelectionEpoch
                        && !batchMode.checked;
                    if (startOver || error?.status !== 409
                        || error.messageKey !== 'safety.generation.recovery_evidence_refusal'
                        || !/^[0-9a-f]{64}$/.test(proof?.checkpoint_token)
                        || !/^[0-9a-f]{64}$/.test(proof?.book_token)
                        || !isCurrent()) { throw error; }
                    if (!submittedSelection.book
                        || submittedSelection.selection?.token !== proof.book_token
                        || (submittedSelection.selection.filename
                            && submittedSelection.selection.filename !== submittedSelection.book)) {
                        selectionUnverified = true;
                        throw error;
                    }
                    const actionLabel = t('safety.script.run.start-over', 'Start over');
                    const discard = await showConfirm(describeApiError(error), {
                        title: `${actionLabel}: ${submittedSelection.book}`, actionLabel, danger: true,
                    });
                    if (!discard || !isCurrent()) { throw error; }
                    result = await API.post('/api/generate_script', {
                        ...options, start_over: true,
                        legacy_checkpoint_token: proof.checkpoint_token,
                        legacy_book_token: proof.book_token,
                    });
                }
                const record = window.getScriptAdmissionByToken?.(runToken);
                const restartClaimId = record?.restartClaimId;
                const stop = record?.restartStop;
                if (restartClaimId && !isCurrentScriptRecoveryRun(runToken)) {
                    // A newer owner can finish before this acknowledgement.
                    // Record the old admission without changing the active run.
                    if (restartClaimId === result?.task_claim_id) {
                        const acknowledged = acknowledgeScriptAdmission(record.id, restartClaimId);
                        if (acknowledged && stop) { completeScriptAdmission(acknowledged, stop, 'start-over'); }
                    }
                } else if (window.confirmScriptRecoveryRun(runToken, 'generate',
                    !scriptRecoverySelectionMatches(submittedSelection), result?.task_claim_id)) {
                    if (stop && restartClaimId === result?.task_claim_id) {
                        window.onScriptTaskTerminal?.(stop, runToken, 'start-over');
                    } else {
                        pollScriptLogs('script', null, runToken);
                    }
                }
            } catch (e) {
                window.cancelScriptRecoveryRun(runToken);
                const detail = e.message || 'Unknown error';
                if (!window._scriptRecoveryRunActive) {
                    genBtn.disabled = false;
                    cancelBtn.style.display = 'none';
                    pauseBtn.style.display = 'none';
                }
                if (scriptRecoverySelectionMatches(submittedSelection)) {
                    const restart = e?.messageKey && getStartOverRefusalKind(e.messageKey);
                    if (restart) {
                        const message = selectionUnverified
                            ? `${describeApiError(e)} ${t('script.start.reselect-recovery', 'Reselect the book file before clicking Generate Annotated Script again.')}`
                            : describeApiError(e);
                        statusEl.innerHTML = `<span class="text-danger" style="white-space: pre-line"><i class="fas fa-times me-1"></i>${escapeHtml(message)}</span>`;
                    } else if (detail.includes('No input file')) {
                        statusEl.innerHTML = `<span class="text-danger"><i class="fas fa-exclamation-triangle me-1"></i>${escapeHtml(t('script.upload.no-file', 'No file loaded. Please select a text file first.'))}</span>`;
                    } else {
                        const message = getActionErrorMessage(t('script.start.unconfirmed', 'Script generation start was not confirmed'),
                            e, t('script.start.unconfirmed-recovery', 'Check the Script task state, selected book and Test Connection in Setup before starting again.'));
                        statusEl.innerHTML = `<span class="text-danger"><i class="fas fa-times me-1"></i>${escapeHtml(message)}</span>`;
                    }
                }
            } finally {
                window._scriptGeneratePending = false;
                const queued = window._scriptQueuedRestart;
                window._scriptQueuedRestart = null;
                const isCurrent = () => !batchMode.checked
                    && scriptRecoverySelectionMatches(queued.selection)
                    && queued.epoch === window._bookSelectionEpoch;
                if (queued && !_scriptStartOverInFlight && isCurrent()) {
                    _scriptStartOverInFlight = true;
                    _scriptStartOverDispatch++;
                    window._scriptGeneratePending = true;
                    try {
                        const target = getQueuedScriptRestartTarget(queued);
                        let stopped = false;
                        if (target?.state === 'accepted') {
                            stopped = await stopScriptForRestart(target.claimId,
                                () => isCurrent() && matchesScriptRestartOwner(target.claimId, target.token),
                                'queued-restart', {checks: 8, intervalMs: 60});
                        } else if (target?.state === 'delivered') {
                            const status = await API.get('/api/status/script');
                            stopped = matchesScriptRestartOwner(target.claimId, target.token)
                                && isExpectedScriptStop(status, target.claimId, target.restartStartTime);
                        }
                        if (isCurrent()) { launchQueuedScriptRestart(target, stopped); }
                    } catch (e) {
                        if (isCurrent()) {
                            reportScriptRestartFailure(e);
                            if (!window._scriptRecoveryRunActive) {
                                genBtn.disabled = false;
                                cancelBtn.style.display = 'none';
                                pauseBtn.style.display = 'none';
                            }
                        }
                    } finally {
                        window._scriptGeneratePending = false;
                        _scriptStartOverInFlight = false;
                    }
                }
            }
        });

        // Pause is SIGSTOP on the worker, which Windows does not have; the
        // server reports that in GET /api/config capabilities. Every Pause
        // button shares _makePauseResumeHandler, which returns before posting
        // when the button is disabled, and the start paths only touch
        // display/innerHTML - so disabling here is enough to make all six
        // inert without changing any of them (issue #588: "Pause failed" on
        // every click on Windows).
        function applyPauseSupport(capabilities) {
            if (!capabilities || capabilities.pause_resume !== false) { return; }
            const scriptHint = document.getElementById('script-pause-unavailable-help');
            if (scriptHint) { scriptHint.hidden = false; }
            ['btn-pause-script', 'btn-pause-batch-script'].forEach((id) => {
                const btn = document.getElementById(id);
                if (btn) { btn.setAttribute('aria-describedby', 'script-pause-unavailable-help'); }
            });
            document.querySelectorAll('button[onclick^="pauseResume"]').forEach((btn) => {
                btn.disabled = true;
                btn.title = 'Pause is not available on Windows. Use Cancel; a cancelled run resumes from its checkpoint.';
                btn.classList.remove('btn-outline-warning');
                btn.classList.add('btn-outline-secondary');
            });
        }

        // Restores the Pause appearance after a fresh start or cancellation;
        // click handlers read the current server state before choosing an action.
        function _resetPauseBtn(btnId) {
            const btn = document.getElementById(btnId);
            if (!btn) { return; }
            btn.innerHTML = `<i class="fas fa-pause me-1"></i>${escapeHtml(t('core.pause.pause', 'Pause'))}`;
            btn.classList.remove('btn-outline-success');
            btn.classList.add('btn-outline-warning');
        }

        // Shared by every cancel-button handler in this file - posts to the
        // cancel endpoint, runs an optional onSuccess callback, and toasts on
        // failure. Added so a new cancel button doesn't have to remember to
        // copy the try/catch+toast pattern by hand.
        async function cancelTask(url, {
            onSuccess,
            body = {},
            errorMessage = (e) => getActionErrorMessage(t('core.cancel.not-confirmed', 'Cancellation was not confirmed'), e, t('core.cancel.recovery', 'Check the current task state before cancelling again; work may still be running.')),
            toastType = 'warning',
            timeoutMs = null,
            timeoutMessage = null,
        } = {}) {
            try {
                const result = timeoutMs !== null
                    ? await API.post(url, body, {timeoutMs, ...(timeoutMessage ? {timeoutMessage} : {})})
                    : await API.post(url, body);
                if (onSuccess) { onSuccess(result); }
                return true;
            } catch (e) {
                showToast(errorMessage(e), toastType);
                return false;
            }
        }

        const scriptCancellationRequests = new Map();

        function clearScriptCancellation(taskName) {
            const operation = scriptCancellationRequests.get(taskName);
            if (!operation) { return; }
            scriptCancellationRequests.delete(taskName);
            operation.button.disabled = false;
            operation.hint.hidden = true;
        }

        async function requestScriptCancellation(taskName, url, buttonId, pauseId, label) {
            if (scriptCancellationRequests.get(taskName)?.pending) { return false; }
            const button = document.getElementById(buttonId);
            const hint = document.getElementById('script-cancellation-status');
            const operation = { button, hint, pending: true };
            const unconfirmedMessage = t('safety.script.cancel_unconfirmed', 'Cancellation of {task} was not confirmed. Check the task activity before trying again; work may still be running.', {task: label});
            scriptCancellationRequests.set(taskName, operation);
            button.disabled = true;
            hint.hidden = false;
            hint.textContent = t('script.cancel.requesting', 'Requesting cancellation of {task}…', {task: label});
            const accepted = await cancelTask(url, {
                timeoutMs: 10000,
                timeoutMessage: unconfirmedMessage,
                onSuccess: (result) => {
                    if (scriptCancellationRequests.get(taskName) !== operation) { return; }
                    _resetPauseBtn(pauseId);
                    hint.textContent = ['published_cleanup_stop', 'published_cleanup_stop_requested'].includes(result?.status)
                        ? t('script.cancel.published', 'The script was already published. Waiting for its worker to stop.')
                        : t('script.cancel.stopping', 'Cancelling {task}… Waiting for the worker to stop.', {task: label});
                },
            });
            if (!accepted && scriptCancellationRequests.get(taskName) === operation) {
                operation.pending = false;
                button.disabled = false;
                hint.textContent = unconfirmedMessage;
                window.updateEtaStatus?.();
            }
            return accepted;
        }

        // Same "unknown error" fallback cancelTask's default errorMessage
        // uses, for callers (debounced autosaves) that POST a real body and
        // so can't go through cancelTask itself, which always posts {}.
        function _toastSaveError(action, e) {
            showActionError(t('core.save.failed', 'Failed to save {action}', {action}), e, t('core.save.recovery', 'Review the current saved settings and task state before retrying this action.'), 'warning');
        }

        function _makePauseResumeHandler(pauseUrl, resumeUrl, btnId) {
            // Retry once or twice on 503 ("starting up, retry in a moment") instead of
            // making the user notice the toast and click again themselves.
            const postWithRetry = async (url) => {
                for (let attempt = 0; ; attempt++) {
                    try {
                        return await API.post(url, {});
                    } catch (e) {
                        if (e.status === 503 && attempt < 2) {
                            await new Promise(r => setTimeout(r, 700));
                            continue;
                        }
                        throw e;
                    }
                }
            };
            // The button is presentation; the server supplies action state.
            return async () => {
                const btn = document.getElementById(btnId);
                if (btn.disabled) { return; }
                btn.disabled = true;
                let paused;
                try {
                    try {
                        const taskName = Object.keys(PAUSE_BUTTON_FOR_TASK)
                            .find(task => PAUSE_BUTTON_FOR_TASK[task] === btnId);
                        if (!taskName) { throw new Error(t('core.pause.unknown-task', 'Unknown pause task')); }
                        const status = await API.get(`/api/status/${taskName}`);
                        paused = !!status.paused;
                    } catch (e) {
                        showActionError(t('core.pause.status-failed', 'Task status check failed'), e, t('core.pause.status-recovery', 'Wait for a current status update before trying Pause or Resume again.'), 'warning');
                        return;
                    }
                    if (!paused) {
                        await postWithRetry(pauseUrl);
                        btn.innerHTML = `<i class="fas fa-play me-1"></i>${t('core.pause.resume', 'Resume')}`;
                        btn.classList.remove('btn-outline-warning');
                        btn.classList.add('btn-outline-success');
                    } else {
                        await postWithRetry(resumeUrl);
                        btn.innerHTML = `<i class="fas fa-pause me-1"></i>${t('core.pause.pause', 'Pause')}`;
                        btn.classList.remove('btn-outline-success');
                        btn.classList.add('btn-outline-warning');
                    }
                } catch (e) {
                    showActionError(t('core.pause.not-confirmed', '{action} was not confirmed', {action: paused ? t('core.pause.resume', 'Resume') : t('core.pause.pause', 'Pause')}), e, t('core.pause.recovery', 'Check the current task state before trying Pause or Resume again.'), 'warning');
                } finally {
                    btn.disabled = false;
                }
            };
        }

        const _scriptPauseResume = _makePauseResumeHandler(
            '/api/generate_script/pause', '/api/generate_script/resume', 'btn-pause-script');
        const _batchPauseResume  = _makePauseResumeHandler(
            '/api/generate_script/batch/pause', '/api/generate_script/batch/resume', 'btn-pause-batch-script');

        // #600: the finished part of a running generation into the library,
        // run untouched. Loading it while the run continues is refused by the
        // library (the run would overwrite the active book when it finishes),
        // so the toast says how to use it.
        window.snapshotScript = async () => {
            const suggested = `${getCurrentBookName()} snapshot ${new Date().toISOString().slice(0, 16).replace('T', ' ')}`;
            const book = currentBookFilename;
            const values = await showPresetEditor({title: t('script.snapshot.save-title', 'Save snapshot'), name: suggested, includeDescription: false,
                nameLabel: t('script.snapshot.name', 'Snapshot name'), actionLabel: t('script.snapshot.save-title', 'Save snapshot'),
                helperText: t('script.snapshot.helper', 'Save the finished part of this run to the library as:')});
            if (!values) { return; }
            if (book !== currentBookFilename) { showToast(t('safety.script.snapshot_book_changed', 'The book changed. Review it before saving a snapshot.'), 'warning'); return; }
            const name = values.name;
            try {
                const res = await API.post('/api/generate_script/snapshot', { name });
                showToast(t('script.snapshot.saved', 'Snapshot "{name}" saved: {lines} finished lines ({chunks} chunks split). To work on it now, cancel this run (Generate resumes it later) and load the snapshot from the library.', {name: res.name, lines: res.entries, chunks: res.chunks_done}), 'success', 12000);
            } catch (e) {
                showActionError(t('script.snapshot.unconfirmed', 'Snapshot save was not confirmed'), e, t('script.snapshot.recovery', 'Check the saved snapshots before saving another copy.'), 'warning');
            }
        };

        window.cancelScript = () => requestScriptCancellation('script', '/api/generate_script/cancel',
            'btn-cancel-script', 'btn-pause-script', t('script.cancel.task-script', 'script generation'));
        window.pauseResumeScript      = _scriptPauseResume;

