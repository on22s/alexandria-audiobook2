        // The build this tab was served with (stamped server-side). Stays the
        // literal placeholder if the page was opened as a raw file → treat as
        // unknown and never warn.
        const PAGE_BUILD = (document.querySelector('meta[name="app-build"]')?.content || '').trim();
        const PAGE_BUILD_KNOWN = PAGE_BUILD && PAGE_BUILD !== '__APP_BUILD__';

        // Reuses the /api/system/stats poll below — adds no timer. Shows the
        // non-destructive banner only on a real mismatch; unknown either side is
        // informational. Once dismissed/shown it never forces a reload.
        function checkStaleBuild(currentBuild) {
            const banner = document.getElementById('stale-build-banner');
            if (!banner) { return; }
            const current = (currentBuild || '').trim();
            if (!PAGE_BUILD_KNOWN || !current) { return; }
            if (current !== PAGE_BUILD) {
                banner.style.display = 'block';
            }
        }

        function applySystemStatusText(id, text) {
            const element = document.getElementById(id);
            if (element && element.textContent !== text) { element.textContent = text; }
        }

        // The answer of the server, so that a change of the language can write the texts again.
        let _unsupportedPython = null;
        // Once closed, the notice stays closed until the page loads again or the user clicks the badge.
        let _unsupportedPythonShown = false;
        function renderUnsupportedPython() {
            const notice = document.getElementById('unsupported-python-banner'), badge = document.getElementById('unsupported-python-badge');
            if (!badge) { return; }
            // A server from before the update gives no day. After its restart it does.
            badge.hidden = !_unsupportedPython?.last_day;
            if (badge.hidden) { notice.style.display = 'none'; return; }
            // The day has no time, so it is formatted in UTC. West of Greenwich, local time would give the day before.
            const lastDay = dateStyle => new Intl.DateTimeFormat(getIntlUiLocale(), {dateStyle, timeZone: 'UTC'}).format(new Date(_unsupportedPython.last_day));
            applySystemStatusText('unsupported-python-text', t('safety.shell.unsupported_python', 'Alexandria runs on Python {version} here, which is no longer tested or supported. The version that you have now keeps working. Only an update after {last_day} may need Python {oldest} or newer. With Pinokio, stop the app and click Update. If this notice comes back, the log of the update says why. With your own environment, follow the steps in the README.', {..._unsupportedPython, last_day: lastDay('long')}));
            applySystemStatusText('unsupported-python-badge-text', t('safety.shell.unsupported_python_badge', 'Python {version}: updates until {last_day}', {..._unsupportedPython, last_day: lastDay('medium')}));
            if (!_unsupportedPythonShown) {
                _unsupportedPythonShown = true;
                notice.style.display = 'block';
            }
        }

        function openUnsupportedPythonNotice() {
            const notice = document.getElementById('unsupported-python-banner');
            notice.style.display = 'block';
            // It is above the bar with the badge, so it can open out of view.
            notice.scrollIntoView({block: 'nearest'});
        }

        let _systemStatsPending = false;
        async function updateSystemStats() {
            if (_systemStatsPending) { return; }
            _systemStatsPending = true;
            try {
                // A lost response must release the single-flight guard for the next interval.
                const stats = await API.get('/api/system/stats', {timeoutMs: 10000});
                const buildWrap = document.getElementById('sys-build');
                const gpuWrap = document.getElementById('sys-gpu');
                const diskWrap = document.getElementById('sys-disk');

                const runtime = stats.runtime || {};
                applySystemStatusText('sys-build-val', runtime.short_revision
                    ? t('core.system.build', 'build {revision}', {revision: runtime.short_revision})
                    : t('core.system.build-unknown', 'build unknown'));
                checkStaleBuild(runtime.short_revision);
                _unsupportedPython = stats.unsupported_python;
                renderUnsupportedPython();
                const packageVersions = Object.entries(runtime.packages || {})
                    .filter(item => item[1])
                    .map(item => `${item[0]} ${item[1]}`)
                    .join(', ');
                buildWrap.title = [
                    runtime.revision ? t('core.system.revision', 'Revision: {revision}', {revision: runtime.revision}) : t('core.system.revision-unavailable', 'Revision unavailable'),
                    runtime.branch ? t('core.system.branch', 'Branch: {branch}', {branch: runtime.branch}) : '',
                    runtime.python ? `Python ${runtime.python}` : '',
                    packageVersions,
                ].filter(Boolean).join('\n');

                if (stats.gpu_mismatch) {
                    // A GPU is physically present but torch can't use it - everything
                    // is silently running on CPU. Worth a much louder signal than the
                    // normal VRAM-pressure red, since this is a broken install, not
                    // just "busy right now".
                    applySystemStatusText('sys-gpu-val', t('core.system.cpu-fallback', 'CPU fallback!'));
                    gpuWrap.title = t('core.system.gpu-mismatch', '{vendor} GPU was detected on this system, but the installed torch build cannot use it - generation and training will run on CPU and be dramatically slower. This usually means torch/torchaudio is the wrong build for this GPU; re-run install.js to fix it.', {vendor: stats.gpu_mismatch_vendor || 'A'});
                    gpuWrap.classList.add('text-danger');
                    gpuWrap.classList.remove('text-light');
                } else if (stats.gpu) {
                    const used = stats.gpu.reserved_gb.toFixed(1);
                    const total = stats.gpu.total_gb.toFixed(1);
                    applySystemStatusText('sys-gpu-val', t('core.system.gpu-used', '{used}/{total} GB', {used, total}));
                    gpuWrap.title = '';
                    if (stats.gpu.allocated_percent > 90) {
                        gpuWrap.classList.add('text-danger');
                        gpuWrap.classList.remove('text-light');
                    } else {
                        gpuWrap.classList.remove('text-danger');
                        gpuWrap.classList.add('text-light');
                    }
                } else {
                    applySystemStatusText('sys-gpu-val', t('core.system.gpu-unavailable', 'Unavailable'));
                    gpuWrap.classList.remove('text-danger');
                    gpuWrap.classList.add('text-light');
                    gpuWrap.title = '';
                }

                applySystemStatusText('sys-disk-val', t('core.system.disk-free', '{free} GB', {free: stats.disk.free_gb}));
                applySystemStatusText('sys-gpu-warning', stats.gpu_mismatch
                    ? t('core.system.gpu-warning-mismatch', 'GPU unavailable; using CPU.')
                    : stats.gpu?.allocated_percent > 90 ? t('core.system.gpu-warning-pressure', 'High GPU memory usage.') : '');
                applySystemStatusText('sys-disk-warning', stats.disk.low_space ? t('core.system.disk-warning', 'Low disk space.') : '');
                applySystemStatusText('sys-status-error', '');
                if (stats.disk.low_space) {
                    diskWrap.classList.add('text-danger');
                    diskWrap.classList.remove('text-light');
                } else {
                    diskWrap.classList.remove('text-danger');
                    diskWrap.classList.add('text-light');
                }
            } catch (e) {
                applySystemStatusText('sys-status-error', t('core.system.readings-stale', 'System readings could not be refreshed. Showing last available readings; check the app connection.'));
                console.error('Failed to update system stats', e);
            }
            finally { _systemStatsPending = false; }
        }

        // Format a duration in seconds as a short "1h 5m" / "5m 30s" / "30s" string.
        function formatDuration(seconds) {
            if (seconds == null || !isFinite(seconds) || seconds < 0) { return '--'; }
            seconds = Math.round(seconds);
            if (seconds < 60) { return t('core.duration.seconds', '{seconds}s', {seconds}); }
            const m = Math.floor(seconds / 60);
            if (seconds < 3600) { return t('core.duration.minutes', '{minutes}m {seconds}s', {minutes: m, seconds: seconds % 60}); }
            const h = Math.floor(seconds / 3600);
            return t('core.duration.hours', '{hours}h {minutes}m', {hours: h, minutes: Math.floor((seconds % 3600) / 60)});
        }

        // Always-visible "what's running and how long until it's done" indicator,
        // shown next to the GPU/disk stats so it's visible from any tab.
        let _etaStatusPending = false;
        let _etaStatusSnapshot = null;
        function clearEtaDurationSize(node) {
            node?.removeAttribute('data-duration-size');
            node?.removeAttribute('data-hour-size');
        }

        function renderEtaLocaleChrome() {
            const eta = _etaStatusSnapshot;
            const size = document.getElementById('sys-eta-size');
            clearEtaDurationSize(size);
            if (eta?.ownership_unconfirmed) {
                applySystemStatusText('sys-eta-val', getTaskOwnershipMessage(eta));
                return;
            }
            if (!eta?.running) { return; }
            const task = eta.task ? getTaskLabel(eta.task) : eta.label;
            const withProgress = progress => progress
                ? t('core.eta.with-progress', '{label} — {progress}', {label: task, progress})
                : task;
            const progress = eta.progress;
            // Batch status can include counts for both the book and its current pass.
            const sizedProgress = typeof progress === 'string'
                ? progress.replace(/\b\d+\/(\d+)\b/g, '$1/$1') : progress;
            let text = withProgress(progress);
            const sizedLabel = withProgress(sizedProgress);
            if (eta.eta_seconds != null || eta.elapsed_seconds != null) {
                const withDuration = (label, seconds) => eta.eta_seconds != null
                    ? t('core.eta.with-remaining', '{label} (ETA {remaining})', {label, remaining: formatDuration(seconds)})
                    : t('core.eta.with-elapsed', '{label} (running {elapsed})', {label, elapsed: formatDuration(seconds)});
                // Reserve the width and wrapped height of both localized forms.
                size?.setAttribute('data-duration-size', withDuration(sizedLabel, 3599));
                size?.setAttribute('data-hour-size', withDuration(sizedLabel, 359999));
                text = withDuration(text, eta.eta_seconds ?? eta.elapsed_seconds);
            } else if (sizedProgress !== progress) {
                size?.setAttribute('data-duration-size', sizedLabel);
            }
            applySystemStatusText('sys-eta-val', text);
        }
        async function updateEtaStatus() {
            if (_etaStatusPending) { return; }
            const wrap = document.getElementById('sys-eta');
            const valEl = document.getElementById('sys-eta-val');
            _etaStatusPending = true;
            try {
                // A lost response must release the single-flight guard for the next interval.
                const eta = await API.get('/api/status/eta', {timeoutMs: 10000});
                _etaStatusSnapshot = eta;
                if (!eta.running && !eta.ownership_unconfirmed) {
                    if (wrap.style.display !== 'none') { wrap.style.display = 'none'; }
                    return;
                }
                renderEtaLocaleChrome();
                if (valEl.title) { valEl.title = ''; }
                if (wrap.style.display !== 'flex') { wrap.style.display = 'flex'; }
            } catch (e) {
                _etaStatusSnapshot = null;
                console.error('Failed to update ETA status', e);
                if (wrap.style.display !== 'none' && valEl.textContent) {
                    clearEtaDurationSize(document.getElementById('sys-eta-size'));
                    if (!valEl.title) { valEl.title = valEl.textContent; }
                    applySystemStatusText('sys-eta-val', t('core.eta.unavailable', 'Status unavailable — a task may still be running'));
                }
            } finally {
                _etaStatusPending = false;
            }
        }

        function pollLmStudioStatus() {
            const setup = document.getElementById('setup-tab');
            if (document.hidden || !setup || setup.style.display === 'none') { return; }
            return refreshLmStudioStatus();
        }

        async function refreshLmStudioStatus() {
            const badge = document.getElementById('lmstudio-status-badge');
            const toggle = document.getElementById('lmstudio-optimize-toggle');
            if (!badge || !toggle) { return; }
            if (toggle._optimizePending) { return; }
            const request = {};
            badge._statusRequest = request;
            const isCurrent = () => badge._statusRequest === request && !toggle._optimizePending;
            try {
                const status = await API.get('/api/lmstudio/status');
                if (!isCurrent()) { return; }
                if (status.remote) {
                    badge.textContent = t('core.lmstudio.remote', 'Remote (optimize via SSH)');
                    toggle.checked = !!status.optimized;
                    badge.className = 'badge bg-info text-dark';
                    toggle.disabled = false;
                } else if (!status.available) {
                    badge.textContent = t('core.lmstudio.cli-missing', 'lms CLI not found');
                    badge.className = 'badge bg-secondary';
                    toggle.disabled = true;
                } else if (!status.loaded) {
                    badge.textContent = t('core.lmstudio.not-loaded', 'Model not loaded');
                    badge.className = 'badge bg-secondary';
                    toggle.disabled = false;
                    toggle.checked = false;
                } else if (status.optimized) {
                    badge.textContent = t('core.lmstudio.on', 'On (ctx {context}, parallel {parallel})', {context: status.context_length, parallel: status.parallel});
                    badge.className = 'badge bg-success';
                    toggle.disabled = false;
                    toggle.checked = true;
                } else {
                    badge.textContent = t('core.lmstudio.off', 'Off (ctx {context}, parallel {parallel})', {context: status.context_length, parallel: status.parallel});
                    badge.className = 'badge bg-warning text-dark';
                    toggle.disabled = false;
                    toggle.checked = false;
                }
            } catch (e) {
                if (!isCurrent()) { return; }
                badge.textContent = t('core.lmstudio.unavailable', 'Status unavailable');
                badge.className = 'badge bg-secondary';
            }
        }

        async function toggleLmStudioOptimize() {
            const toggle = document.getElementById('lmstudio-optimize-toggle');
            const badge = document.getElementById('lmstudio-status-badge');
            if (toggle._optimizePending) { return; }
            toggle._optimizePending = true;
            badge._statusRequest = {};
            const enable = toggle.checked;
            toggle.disabled = true;
            badge.textContent = t('core.lmstudio.applying', 'Applying...');
            badge.className = 'badge bg-secondary';
            try {
                await API.post('/api/lmstudio/optimize', { enable });
                showToast(enable
                    ? t('core.lmstudio.enabled', 'LM Studio set to VRAM-safe settings')
                    : t('core.lmstudio.reset', 'LM Studio reset to default settings'), 'success');
            } catch (e) {
                showActionError(
                    t('core.lmstudio.update-unconfirmed', 'LM Studio settings update is unconfirmed'),
                    e,
                    t('core.lmstudio.update-unconfirmed-recovery', 'Check the refreshed LM Studio status before changing settings again.'),
                );
                toggle.checked = !enable;
            } finally {
                toggle._optimizePending = false;
                toggle.disabled = false;
                await refreshLmStudioStatus();
            }
        }
