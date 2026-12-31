        function getScriptRecoveryBridge() {
            return typeof window !== 'undefined' ? window : null;
        }

        function reattachTaskActivity(taskName, buttonIds = [], statusId = null, afterDone = null, initialState = null) {
            const bridge = typeof window !== 'undefined' ? window : null;
            const wasActive = bridge?._scriptRecoveryRunActive;
            if (taskName === 'script' && initialState?.worker_pending) {
                pollScriptLogs('script', null, wasActive ? bridge._scriptRecoveryRunToken : 0, initialState);
                return;
            }
            const scriptRunToken = taskName === 'script'
                ? (bridge?.observeScriptRecoveryRun?.(initialState?.task_claim_id,
                    initialState?.running && !initialState.ownership_unconfirmed) || bridge?._scriptRecoveryRunToken || 0) : 0;
            const observed = bridge?.getScriptAdmissionByToken?.(scriptRunToken);
            if (observed && !wasActive) { bridge.acceptScriptAdmission(observed.id); }
            claimTaskStart(taskName);
            const buttons = buttonIds.map(id => document.getElementById(id)).filter(Boolean);
            const statusEl = statusId ? document.getElementById(statusId) : null;
            const label = taskName.replaceAll('_', ' ');
            if (taskName === 'script') {
                const gen = document.getElementById('btn-gen-script');
                if (gen) { gen.disabled = true; }
            }
            buttons.forEach(button => { button.disabled = true; });
            if (initialState?.ownership_unconfirmed) {
                const message = getTaskOwnershipMessage(initialState);
                if (statusEl) { statusEl.textContent = message; }
                else { showToast(message, 'warning'); }
            }
            else if (statusEl) { statusEl.textContent = t('core.task.restored-running', '{task} running...', {task: label}); }
            else { showToast(t('core.task.still-running', '{task} is still running.', {task: label}), 'info'); }
            let terminalHandled = false;
            let stopPolling;
            const claim = typeof taskStartClaims === 'undefined' ? null : taskStartClaims.get(taskName);
            const releaseClaim = () => {
                if (!claim || taskStartClaims.get(taskName) === claim) { releaseTaskStart(taskName); }
            };
            const ownsScriptControls = () => !scriptRunToken || bridge._scriptRecoveryRunToken === scriptRunToken;
            const formatLine = line => (typeof formatTaskLogLine === 'function' ? formatTaskLogLine(line) : line);
            if (observed && bridge?.registerScriptTerminalCleanup) {
                const detachObserver = () => {
                    releaseClaim();
                    stopPolling?.();
                };
                bridge.registerScriptTerminalCleanup(scriptRunToken, state => {
                    if (terminalHandled) { return; }
                    terminalHandled = true;
                    detachObserver();
                    if (!ownsScriptControls()) { return; }
                    buttons.forEach(button => { button.disabled = false; });
                    const message = formatLine((state?.logs || []).slice(-1)[0]) || t('core.task.finished-result-unavailable', '{task} finished; the original request result is unavailable after reload.', {task: label});
                    if (statusEl) { statusEl.textContent = message; }
                    else { showToast(message, 'info'); }
                    if (afterDone) { afterDone(); }
                }, detachObserver);
            }
            stopPolling = _startPolling(`reattach:${taskName}`, () => API.get(`/api/status/${encodeURIComponent(taskName)}`, {timeoutMs: 10000}), {
                scriptRunToken,
                // When Generate is pending, a terminal status can belong to the
                // observed task that caused the start to be refused.
                doneCheck: state => observed?.state !== 'provisional' && !state.running && !state.ownership_unconfirmed,
                onTick: state => {
                    if (!ownsScriptControls() || (scriptRunToken && bridge._scriptRecoveryTerminalToken === scriptRunToken)) { return; }
                    if (scriptRunToken) { bridge.syncSnapshotButton?.(state); }
                    const last = formatLine((state.logs || []).slice(-1)[0]);
                    if (statusEl && state.ownership_unconfirmed) { statusEl.textContent = getTaskOwnershipMessage(state); }
                    else if (statusEl && last) { statusEl.textContent = last; }
                },
                onDone: async state => {
                    if (terminalHandled) { return; }
                    if (observed) { return; }
                    terminalHandled = true;
                    releaseClaim();
                    if (!ownsScriptControls()) { return; }
                    buttons.forEach(button => { button.disabled = false; });
                    if (taskName === 'script') {
                        const gen = document.getElementById('btn-gen-script');
                        if (gen && !scriptBatchPoller) { gen.disabled = false; }
                    }
                    const message = formatLine((state.logs || []).slice(-1)[0]) || t('core.task.finished-result-unavailable', '{task} finished; the original request result is unavailable after reload.', {task: label});
                    if (statusEl) { statusEl.textContent = message; }
                    else { showToast(message, 'info'); }
                    notifyJobDone(taskName, '', 'finished', state);
                    if (afterDone) { await afterDone(); }
                },
            });
        }

        let _reattachGeneration = 0;
        const _historyPaneNode = new WeakMap();
        const _historyPaneText = new WeakMap();
        function getLogPollGeneration(taskNames) {
            const polls = typeof _pollGen === 'undefined' ? {} : _pollGen;
            return JSON.stringify(taskNames.map(name => [polls[name] || 0, polls[`logs:${name}`] || 0]));
        }

        function getLatestCompletedLog(taskNames, statuses) {
            let latest = null;
            for (const name of taskNames) {
                const status = statuses[name];
                if (!status || status.running || status.ownership_unconfirmed || !Array.isArray(status.logs) || !status.logs.length) { continue; }
                const start = Number.isFinite(status.start_time) ? status.start_time : 0;
                if (!latest || start > latest.start) { latest = { name, start, logs: status.logs }; }
            }
            return latest;
        }

        // A failed hydration must never be papered over with an older run's
        // log. A failed task's finite start time decides whether it outranks the
        // newest readable log. A present null with an idle status means no run
        // started since the server booted, so it cannot outrank; absent, or null
        // with any other status, is unknown, so report honestly.
        function getCompletedLogView(taskNames, hydrated, snapshot, failed) {
            const latest = getLatestCompletedLog(taskNames, hydrated);
            const failures = taskNames.filter(name => failed.has(name));
            if (!failures.length) { return { latest }; }
            const failedIsNewer = failures.some(name => {
                const entry = snapshot?.[name];
                if (!entry || !Object.hasOwn(entry, 'start_time')) { return true; }
                const start = entry.start_time;
                if (start === null) { return entry.status !== 'idle'; }
                if (!Number.isFinite(start)) { return true; }
                return !latest || start > latest.start;
            });
            return { latest, diagnostic: failedIsNewer };
        }

        // Restore each running task independently: remote LLM work can coexist
        // with local training/Voice Lab and CPU exports.
        async function reattachRunningPollers() {
            const generation = ++_reattachGeneration;
            const bridge = typeof window !== 'undefined' ? window : null;
            const startupBook = bridge?._startupBookPending;
            // A Home refresh can straddle a whole poll, including its terminal
            // notification. Leave that run with the poller that already owns it.
            const active = typeof _activePolls === 'undefined' ? new Map() : _activePolls;
            const attached = new Set(active.keys());
            const alreadyPolling = key => attached.has(key) || active.has(key);
            const dispatchState = {
                generation,
                selectionEpoch: bridge?._bookSelectionEpoch || 0,
                bookEpoch: bridge?._scriptRecoveryBookEpoch || 0,
                selection: bridge?._selectedUploadIdentity || null,
                acceptedToken: bridge?._scriptRecoveryAcceptedRun || 0,
                terminalToken: bridge?._scriptRecoveryTerminalToken || 0
            };
            const dispatchFence = () => generation === _reattachGeneration
                && (bridge?._bookSelectionEpoch || 0) === dispatchState.selectionEpoch
                && (bridge?._scriptRecoveryBookEpoch || 0) === dispatchState.bookEpoch
                && (bridge?._selectedUploadIdentity || null) === dispatchState.selection
                && (bridge?._scriptRecoveryAcceptedRun || 0) === dispatchState.acceptedToken
                && (bridge?._scriptRecoveryTerminalToken || 0) === dispatchState.terminalToken;
            let statuses;
            let staleDispatch = false;
            try {
                statuses = await API.get('/api/status');
                staleDispatch = !dispatchFence();
            } catch (e) {
                if (!dispatchFence()) { return; }
                showActionError(
                    t('core.task.restore-all-failed', 'Could not restore running task controls'),
                    e,
                    t('core.task.restore-all-recovery', 'Check the app connection and reload task status before starting new work; a task may still be running.'),
                    'warning',
                );
                return;
            }
            const snapshot = statuses;
            let running = Object.fromEntries(Object.entries(statuses).map(([name, state]) => [name, state.running || state.ownership_unconfirmed]));

            const logGroups = [
                { elementId: 'script-logs', tasks: ['script', 'batch_script', 'review', 'batch_review', 'nicknames', 'cast_list'] },
                { elementId: 'voices-logs', tasks: ['persona'] },
                { elementId: 'audio-logs', tasks: ['audio'] },
                { elementId: 'voicelab-logs', tasks: ['voicelab'] },
            ];
            const pollGenerations = logGroups.map(group => getLogPollGeneration(group.tasks));
            const hydrateNames = new Set([...logGroups.flatMap(group => group.tasks),
                ...Object.keys(statuses).filter(name => statuses[name]?.ownership_unconfirmed)]);
            const failed = new Set();
            const fetched = await Promise.all([...hydrateNames].map(async taskName => {
                if (statuses[taskName]?.running && !statuses[taskName]?.ownership_unconfirmed) { return null; }
                try {
                    return [taskName, await API.get(`/api/status/${taskName}`)];
                } catch (e) {
                    console.debug(`${taskName} log hydration failed`, e);
                    failed.add(taskName);
                    return null;
                }
            }));
            staleDispatch = staleDispatch || !dispatchFence();
            const hydrated = Object.fromEntries(fetched.filter(Boolean));
            statuses = { ...statuses, ...hydrated };
            running = Object.fromEntries(Object.entries(statuses).map(([name, state]) => [name, state.running || state.ownership_unconfirmed]));
            logGroups.forEach((group, index) => {
                if (staleDispatch) { return; }
                if (group.tasks.some(name => running[name]) || pollGenerations[index] !== getLogPollGeneration(group.tasks)) { return; }
                const view = getCompletedLogView(group.tasks, hydrated, snapshot, failed);
                const el = document.getElementById(group.elementId);
                if (!el) { return; }
                const historyNode = _historyPaneNode.get(el);
                const ownsHistoryPane = Boolean(historyNode) && el.children.length === 1 && el.children[0] === historyNode;
                const previousText = _historyPaneText.get(el);
                const ownsPreviousText = previousText !== undefined && el.innerText === previousText;
                if (view.diagnostic && (view.latest || !el.innerText || ownsHistoryPane || ownsPreviousText)) {
                    const node = createUiMessageNode('span', 'core.task.logs-history-failed', 'Earlier log history could not be loaded. Check the connection, then reload.');
                    el.replaceChildren(node);
                    el.title = '';
                    el.scrollTop = el.scrollHeight;
                    _historyPaneNode.set(el, node);
                    _historyPaneText.set(el, el.innerText);
                    return;
                }
                if (view.latest) {
                    el.innerText = view.latest.logs.map(line => (typeof formatTaskLogLine === 'function' ? formatTaskLogLine(line) : line)).join('\n');
                    el.title = t('core.task.logs-restored', 'Restored {task} logs', {task: view.latest.name.replaceAll('_', ' ')});
                    el.scrollTop = el.scrollHeight;
                    _historyPaneNode.delete(el);
                    _historyPaneText.set(el, el.innerText);
                } else if (ownsHistoryPane || ownsPreviousText) {
                    el.replaceChildren();
                    _historyPaneNode.delete(el);
                    _historyPaneText.delete(el);
                }
            });

            const show = (id, disp = 'inline-block') => {
                const el = document.getElementById(id); if (el) { el.style.display = disp; }
            };
            const disable = (id) => {
                const el = document.getElementById(id); if (el) { el.disabled = true; }
            };

            const attachPreparer = taskName => () => {
                if (!alreadyPolling(taskName)) { _pollPreparerLogs(taskName); }
            };
            const reattachers = {
                batch_script: () => {
                    disable('btn-gen-script');
                    show('btn-pause-batch-script'); show('btn-cancel-batch-script');
                    _pollScriptBatchLogs();
                },
                script: async () => {
                    // A reservation poll has no run token yet. Let its next
                    // tick confirm the worker and take over the same loop.
                    if (active.get('logs:script') === 0) { return; }
                    const dispatchTask = statuses.script || null;
                    const live = await API.get('/api/status/script');
                    if (!dispatchFence()) { return; }
                    if (dispatchTask?.book_token && live?.book_token
                        && dispatchTask.book_token !== live.book_token) { return; }
                    if (!live?.running && !live?.ownership_unconfirmed) { return; }
                    const bridge = typeof window !== 'undefined' ? window : null;
                    if (bridge?._scriptRecoveryRunActive
                        && (bridge._scriptRecoveryAcceptedRun || 0) !== dispatchState.acceptedToken) { return; }
                    if (live.worker_pending) {
                        if (active.has('logs:script')) { return; }
                        reattachTaskActivity('script', [], 'script-logs', null, live);
                        return;
                    }
                    const recoveryRunToken = bridge?.observeScriptRecoveryRun?.(live.task_claim_id,
                        live.running && !live.ownership_unconfirmed) || null;
                    const observed = bridge?.getScriptAdmissionByToken?.(recoveryRunToken);
                    if (bridge?.observeScriptRecoveryRun && (!observed
                        || (observed.state === 'provisional' && bridge._scriptRecoveryRunToken !== recoveryRunToken))) {
                        reattachTaskActivity('script', [], 'script-logs', null, live);
                        return;
                    }
                    if (observed?.state === 'accepted' && active.get('logs:script') === recoveryRunToken) { return; }
                    if (observed) { bridge.acceptScriptAdmission(observed.id); }
                    disable('btn-gen-script');
                    show('btn-cancel-script'); show('btn-pause-script');
                    pollScriptLogs('script', () => {
                        if (!observed) {
                            if (!scriptBatchPoller) {
                                const b = document.getElementById('btn-gen-script'); if (b) { b.disabled = false; }
                            }
                            show('btn-cancel-script', 'none'); show('btn-pause-script', 'none');
                        }
                    }, recoveryRunToken, live);
                },
                batch_review: async () => {
                    disable('btn-review-batch-start');
                    show('btn-pause-batch-review'); show('btn-cancel-batch-review');
                    await loadReviewBatchScripts();
                    pollReviewBatch();
                },
                review: () => {
                    _disableReviewButtons(true);
                    _showReviewControls(true);
                    pollScriptLogs('review', _onReviewDone);
                },
                nicknames: () => {
                    disable('btn-find-nicknames');
                    show('btn-pause-nick'); show('btn-cancel-nick');
                    pollScriptLogs('nicknames', async (status) => {
                        const btn = document.getElementById('btn-find-nicknames');
                        if (btn) { btn.disabled = false; }
                        show('btn-pause-nick', 'none'); show('btn-cancel-nick', 'none');
                        await loadCharacterAliases(true, status);
                    });
                },
                cast_list: () => {
                    disable('btn-build-cast-list');
                    show('btn-cancel-cast-list');
                    pollScriptLogs('cast_list', async () => {
                        const btn = document.getElementById('btn-build-cast-list');
                        if (btn) { btn.disabled = false; }
                        show('btn-cancel-cast-list', 'none');
                        await loadCastList(true);
                    });
                },
                persona: () => {
                    pollPersonaStatus();
                },
                voicelab: async () => {
                    // This module follows the workbench in the page. Status
                    // can arrive while its script tag is still loading.
                    if (typeof pollVoicelab === 'undefined' && document.readyState === 'loading') {
                        await new Promise(resolve => document.addEventListener('DOMContentLoaded', resolve, {once: true}));
                    }
                    if (generation !== _reattachGeneration || alreadyPolling('voicelab')) { return; }
                    _vlSetRunning(true);
                    refreshVoicelabHealth();
                    pollVoicelab();
                },
                lora_training: () => {
                    disable('btn-lora-train');
                    show('btn-lora-cancel');
                    show('lora-progress-section', 'block');
                    pollLoraTraining();
                },
                preparer: attachPreparer('preparer'),
                batch_preparer: attachPreparer('batch_preparer'),
                audio: () => {
                    show('btn-cancel-merge');
                    pollLogs('audio', 'audio-logs', () => {
                        show('btn-cancel-merge', 'none');
                        window.resetExportQualityView?.();
                    });
                },
                benchmark: () => { refreshBenchmarkStatus(); },
                audacity_export: () => { pollExport('audacity_export'); },
                m4b_export: () => { pollExport('m4b_export'); },
                chapter_export: () => { pollExport('chapter_export'); },
                dataset_builder: async () => {
                    const state = await API.get('/api/status/dataset_builder');
                    if (!state.running) { return; }
                    if (!state.dataset_name) { throw new Error(t('workbench.dataset.active-unavailable', 'Active Dataset Builder project is unavailable')); }
                    await dsbLoadProjects(state.dataset_name);
                },
                voices: () => { reattachTaskActivity('voices', ['btn-suggest-voices'], 'suggest-status', loadVoices); },
                llm_test: () => { reattachTaskActivity('llm_test', ['llm-test-btn'], 'llm-test-result'); },
                lmstudio_optimize: () => { reattachTaskActivity('lmstudio_optimize', ['lmstudio-optimize-toggle'], 'lmstudio-status-badge', refreshLmStudioStatus); },
                voice_design: () => { reattachTaskActivity('voice_design', ['btn-design-preview'], 'design-status', loadDesignedVoices); },
                lora_test: () => { reattachTaskActivity('lora_test', [], 'lora-test-status'); },
                word_timing: () => {
                    if (typeof applyWordTimingTaskActivity === 'function') { applyWordTimingTaskActivity(true); }
                    reattachTaskActivity('word_timing', ['editor-word-timing'], 'editor-word-status', () => {
                        if (typeof applyWordTimingTaskActivity === 'function') { applyWordTimingTaskActivity(false); }
                    });
                },
                speech_verification: () => {
                    if (typeof applySpeechVerificationTaskActivity === 'function') { applySpeechVerificationTaskActivity(true); }
                    reattachTaskActivity('speech_verification', ['editor-line-speech-recheck'], 'editor-line-speech-status', () => {
                        if (typeof applySpeechVerificationTaskActivity === 'function') { applySpeechVerificationTaskActivity(false); }
                    });
                },
                drift_check: () => { reattachTaskActivity('drift_check', [], null, () => loadChunks(false)); },
                outlier_check: async () => { attachEditorOutlierCheck(await API.get('/api/status/outlier_check')); },
            };
            const controlGroups = new Map(logGroups.flatMap(group =>
                group.tasks.map(name => [name, group.elementId])));
            controlGroups.set('preparer', 'preparer-controls');
            controlGroups.set('batch_preparer', 'preparer-controls');
            const attachments = new Map();
            for (const [name, isRunning] of Object.entries(running)) {
                if (!isRunning) { continue; }
                const group = controlGroups.get(name) || name;
                if (!attachments.has(group)) { attachments.set(group, []); }
                attachments.get(group).push(name);
            }
            await Promise.allSettled([...attachments.values()].map(async names => {
                for (const name of names) {
                    // Only Script needs the saved book. Its initial load advances
                    // the recovery epoch without changing the user's selection.
                    if (name === 'script' && startupBook && !dispatchState.selectionEpoch && !dispatchState.bookEpoch) {
                        dispatchState.bookEpoch = await startupBook;
                        if (!dispatchFence()) { continue; }
                    }
                    if (generation !== _reattachGeneration) { return; }
                    if (statuses[name]?.ownership_unconfirmed) {
                        if (name === 'script' && !dispatchFence()) { continue; }
                        reattachTaskActivity(name, [], controlGroups.get(name) || null, null, statuses[name]);
                        continue;
                    }
                    const attach = Object.prototype.hasOwnProperty.call(reattachers, name)
                        ? reattachers[name] : () => reattachTaskActivity(name);
                    try {
                        await attach();
                    } catch (e) {
                        if (!dispatchFence()) { return; }
                        showActionError(
                            t('core.task.restore-controls-failed', 'Could not restore {task} controls', {task: name.replaceAll('_', ' ')}),
                            e,
                            t('core.task.restore-controls-recovery', 'Check the app connection and task status before starting again; the task may still be running.'),
                            'warning',
                        );
                    }
                }
            }));
        }

        // Init
        const startupConfig = loadConfig();
        const captureStartupBook = () => {
            window._startupBookPending = null;
            return window._scriptRecoveryBookEpoch || 0;
        };
        window._startupBookPending = startupConfig.then(captureStartupBook, captureStartupBook);
        window._voiceRosterStartupPending = startupConfig.then(() => loadVoices()).catch(e => {
            showActionError(
                t('core.voices.startup-load-failed', 'Could not load voices'),
                e,
                t('core.voices.startup-load-recovery', 'Retry loading Voices after configuration finishes loading.'),
            );
        }).finally(() => { window._voiceRosterStartupPending = null; });
        // Before the book name is known, the page drops the reply as one for another book.
        const startupBookBeforeCast = currentBookFilename;
        const loadStartupCastList = () => {
            const bookChanged = currentBookFilename !== startupBookBeforeCast;
            if (!bookChanged && (castListRequest > 0 || isCastListEditorOpen())) { return; }
            return loadCastList(Boolean(castListOpenRequested));
        };
        startupConfig.then(loadStartupCastList, loadStartupCastList);
        loadSavedScripts();
        loadDesignedVoices();
        dsbLoadProjects();
        updateSystemStats();
        updateEtaStatus();
        pollLmStudioStatus();
        reattachRunningPollers();
        setInterval(updateSystemStats, 10000); // Update every 10s
        setInterval(updateEtaStatus, 10000); // Update every 10s
        setInterval(pollLmStudioStatus, 30000); // Update visible Setup every 30s
        document.addEventListener('visibilitychange', pollLmStudioStatus);
