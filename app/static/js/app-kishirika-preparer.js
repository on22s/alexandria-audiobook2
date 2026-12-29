        // ── Preparer ──────────────────────────────────────────────
        let prepBatchQueue = [];

        window.togglePrepBatchMode = () => {
            const isBatch = document.getElementById('prep-batch-mode').checked;
            document.getElementById('prep-single-area').style.display = isBatch ? 'none' : 'block';
            document.getElementById('prep-batch-area').style.display  = isBatch ? 'block' : 'none';
            document.querySelectorAll('.prep-single-only').forEach(el => { el.style.display = isBatch ? 'none' : ''; });
        };

        // Every setting that does not belong to one book. A single start and a batch both send all of them (#3963).
        function _getPreparerSettings() {
            const diarizationMode = document.getElementById('prep-diarization-mode').value;
            return {
                lang:            document.getElementById('prep-lang').value,
                min_confidence:  getNumFieldValue('prep-confidence', 0.85),
                min_snr:         getNumFieldValue('prep-snr', 25, true),
                model:           document.getElementById('prep-model').value || null,
                fallback_model:  document.getElementById('prep-fallback-model').value || null,
                chunk_size:      getNumFieldValue('prep-chunk-size', 10),
                min_chunk_duration: getNumFieldValue('prep-min-chunk-duration', 2),
                resume:          document.getElementById('prep-resume').checked,
                force:           document.getElementById('prep-force').checked,
                skip_annotation: false,
                batch_size:      getNumFieldValue('prep-batch-size', 1, true),
                enrich_with_llm: document.getElementById('prep-enrich-with-llm').checked,
                allow_cpu_fallback: document.getElementById('prep-allow-cpu-fallback').checked,
                llm_model_path:  document.getElementById('prep-llm-model-path').value || null,
                enrich_speaker_attribution: document.getElementById('prep-enrich-speaker').checked,
                enrich_narration_style:     document.getElementById('prep-enrich-narration').checked,
                enrich_emotional_tone:      document.getElementById('prep-enrich-emotion').checked,
                diarize:                    diarizationMode === 'full',
                auto_detect_speakers:       diarizationMode === 'auto',
                hf_token:                   document.getElementById('prep-hf-token').value || null,
            };
        }

        // The server refuses too, but only after the browser has sent every audio file.
        function _isPreparerModelMissing(settings) {
            setFieldFeedback('prep-model');
            if (settings.model?.trim()) { return false; }
            setFieldFeedback('prep-model', createUiMessageNode('span', 'error.preparer.missing_model', 'Enter the path of the primary GGUF model under Advanced. The Preparer needs it for every book.'));
            openConfigField(document.getElementById('prep-model'));
            return true;
        }

        window.onPrepBatchFilesChange = () => {
            if (prepSubmitting || prepActiveTask === 'batch_preparer') {
                document.getElementById('prep-batch-files').value = '';
                showToast(t('preparer.batch.wait', 'Wait for the current preparation to finish or cancel it before changing batch files.'), 'warning');
                return;
            }
            const files = document.getElementById('prep-batch-files').files;
            const tbody = document.getElementById('prep-batch-queue-body');
            tbody.innerHTML = '';
            prepBatchQueue.forEach(task => { task.picker?.dispose(); });
            prepBatchQueue = [];

            if (!files.length) {
                document.getElementById('prep-batch-queue-container').style.display = 'none';
                return;
            }
            document.getElementById('prep-batch-queue-container').style.display = 'block';

            [...files].forEach((file, i) => {
                const row = document.createElement('tr');
                row.innerHTML = `
                    <td title="${escapeHtml(file.name)}" style="max-width:350px;white-space:normal;overflow-wrap:anywhere;">${escapeHtml(file.name)}</td>
                    <td id="prep-batch-status-${i}"><span class="badge bg-secondary">${escapeHtml(taskStatusLabel('pending'))}</span></td>
                `;
                tbody.appendChild(row);
                const pickerArea = document.createElement('div');
                row.firstElementChild.appendChild(pickerArea);
                const picker = window.createAudioChannelPicker(pickerArea, file, 'preparer');
                prepBatchQueue.push({ audio: file, picker });
            });
        };

        const PREPARER_TASKS = {
            preparer: {start: '/api/preparer/start', cancel: '/api/preparer/cancel',
                       starting: 'Starting…', failure: 'Failed to start: '},
            batch_preparer: {start: '/api/preparer/batch/upload_start', cancel: '/api/preparer/batch/cancel',
                             starting: 'Starting batch…', failure: 'Failed to start batch: '},
        };
        let prepActiveTask = null;
        let prepSubmitting = false;

        function _applyPreparerControls(taskName, submitting = false) {
            prepActiveTask = taskName;
            prepSubmitting = submitting;
            document.getElementById('btn-prep-start').disabled = submitting || taskName !== null;
            document.getElementById('btn-prep-cancel').style.display = taskName ? 'inline-block' : 'none';
            document.getElementById('prep-batch-files').disabled = submitting || taskName === 'batch_preparer';
            document.getElementById('prep-audio-file').disabled = submitting || taskName === 'preparer';
            document.getElementById('prep-source-file').disabled = submitting || taskName === 'preparer';
            window.preparerChannelPicker?.setDisabled?.(submitting || taskName === 'preparer');
            prepBatchQueue.forEach(task => { task.picker?.setDisabled?.(submitting || taskName === 'batch_preparer'); });
        }

        function _showPreparerProgressSection() {
            document.getElementById('preparer-progress-section').style.display = 'block';
        }

        async function _submitPreparer(taskName, formData, onAccepted) {
            if (prepSubmitting || prepActiveTask) { return; }
            const task = PREPARER_TASKS[taskName];
            _applyPreparerControls(null, true);
            _showPreparerProgressSection();
            document.getElementById('prep-status-msg').innerHTML = `<span class="text-info">${escapeHtml(taskName === 'batch_preparer' ? t('preparer.start.starting-batch', 'Starting batch…') : t('preparer.start.starting', 'Starting…'))}</span>`;
            try {
                const res = await fetch(task.start, {method: 'POST', body: formData});
                await API._handleError(res);
                _applyPreparerControls(taskName);
                _pollPreparerLogs(taskName);
            } catch (e) {
                _applyPreparerControls(null);
                showActionError(
                    taskName === 'batch_preparer'
                        ? t('preparer.start.batch-unconfirmed', 'Batch preparer start is unconfirmed')
                        : t('preparer.start.unconfirmed', 'Preparer start is unconfirmed'),
                    e,
                    t('preparer.start.unconfirmed-recovery', 'Check preparer task status and output files before starting again. Review any input or configuration refusal below.'),
                );
                return false;
            }
            onAccepted?.();
            return true;
        }

        async function _submitPreparerAfterSelection(taskName, buildForm, onAccepted) {
            if (prepSubmitting || prepActiveTask) { return; }
            _applyPreparerControls(null, true);
            try {
                const form = await buildForm();
                // Transfer the UI reservation synchronously to the existing request owner.
                prepSubmitting = false;
                return _submitPreparer(taskName, form, onAccepted);
            } catch (error) {
                _applyPreparerControls(null);
                showActionError(
                    t('preparer.audio.prepare-failed', 'Could not prepare selected audio'),
                    error,
                    t('preparer.audio.prepare-failed-recovery', 'Your files are retained. Select an expired or changed preview again before starting.'),
                );
            }
        }

        window.startPreparer = async () => {
            const isBatch = document.getElementById('prep-batch-mode').checked;
            if (isBatch) { return _startBatchPreparer(); }

            const audioFile = document.getElementById('prep-audio-file').files[0];
            setFieldFeedback('prep-audio-file');
            if (!audioFile) { setFieldFeedback('prep-audio-file', createUiMessageNode('span', 'preparer.start.no-audio', 'Audio file required')); return; }

            const picker = window.preparerChannelPicker;
            const channelSelection = picker ? picker.getSelection() : {channel: 'mix', token: null};
            const sourceFile = document.getElementById('prep-source-file').files[0];
            const settings = _getPreparerSettings();
            if (_isPreparerModelMissing(settings)) { return; }

            const config = {
                ...settings,
                audio_filename: audioFile.name,
                audio_channel: channelSelection.channel,
                output_filename: document.getElementById('prep-output').value,
                source_filename: sourceFile ? sourceFile.name : null,
                source_threshold: getNumFieldValue('prep-source-threshold', 0.65),
                keep_unaligned:  document.getElementById('prep-keep-unaligned').checked,
                source_start:    document.getElementById('prep-source-start').value ? getNumFieldValue('prep-source-start', 0, true) : null,
                source_start_text: document.getElementById('prep-source-start-text').value || null,
                no_auto_anchor:  document.getElementById('prep-no-auto-anchor').checked,
            };

            return _submitPreparerAfterSelection('preparer', async () => {
                if (channelSelection.pending) { channelSelection.token = await channelSelection.pending; }
                if (document.getElementById('prep-audio-file').files[0] !== audioFile) { throw new Error('Audio selection changed. Start again with the current file.'); }
                const fd = new FormData();
                fd.append('config_json', JSON.stringify(config));
                if (channelSelection.token) { fd.append('preview_token', channelSelection.token); }
                else { fd.append('audio_file', audioFile); }
                if (sourceFile) { fd.append('source_file', sourceFile); }

                return fd;
            }, () => {
                picker?.consumeStage?.(channelSelection.token);
                // It counts for one start. Left ticked, the next start would delete this run's work.
                document.getElementById('prep-force').checked = false;
            });
        };

        window.cancelPreparer = () => {
            if (!prepActiveTask) { return; }
            return cancelTask(PREPARER_TASKS[prepActiveTask].cancel);
        };

        async function _startBatchPreparer() {
            if (!prepBatchQueue.length) { showToast(t('preparer.start.no-files', 'No files selected'), 'warning'); return; }

            const files = prepBatchQueue.map(t => t.audio);
            const pickers = prepBatchQueue.map(t => t.picker);
            const settings = _getPreparerSettings();
            if (_isPreparerModelMissing(settings)) { return; }
            let selections;
            return _submitPreparerAfterSelection('batch_preparer', async () => {
                selections = await Promise.all(pickers.map(async picker => {
                    const selected = picker.getSelection();
                    return {...selected, token: selected.pending ? await selected.pending : selected.token};
                }));
                const tasks = files.map((file, index) => ({
                    audio_channel: selections[index].channel,
                    preview_token: selections[index].token || "",
                    audio_filename:  file.name,
                    output_filename: `voice_dataset_${file.name.replace(/\.[^.]+$/, '')}.zip`,
                }));
                const fd = new FormData();
                fd.append('config_json', JSON.stringify({...settings, tasks}));
                files.forEach((file, index) => { if (!selections[index].token) { fd.append('audio_files', file); } });
                return fd;
            }, () => {
                pickers.forEach((picker, index) => picker.consumeStage?.(selections[index].token));
                document.getElementById('prep-force').checked = false;  // For one start, as above.
            });
        }

        function _pollPreparerLogs(taskName) {
            _applyPreparerControls(taskName);
            _showPreparerProgressSection();
            const logEl = document.getElementById('preparer-logs');
            const renderLogs = createTaskLogRenderer(logEl);

            _startPolling(taskName, () => API.get(`/api/status/${taskName}`, {timeoutMs: 10000}), {
                doneCheck: state => !state.running,
                onTick: state => {
                    if (prepActiveTask !== taskName) { return; }
                    renderLogs(state);
                    // Hatch: the dataset-build texture, same as the builder's
                    // (#2042). The server already embeds the estimate.
                    const progress = state.eta || null;
                    const bar = document.getElementById('preparer-progress-bar');
                    const wrap = bar?.closest?.('.tp-wrap');
                    if (wrap) { wrap.hidden = !state.running; }
                    renderTexturedProgress(bar, {
                        fraction: progress && Number.isFinite(progress.fraction) ? progress.fraction : null,
                        label: getTaskLabel(taskName),
                        task: getTaskLabel(taskName),
                        state: state.paused ? 'paused' : null,
                    });

                    // Update batch queue status badges
                    if (taskName === 'batch_preparer' && state.tasks) {
                        state.tasks.forEach((task, i) => {
                            const el = document.getElementById(`prep-batch-status-${i}`);
                            if (!el) { return; }
                            const colours = { pending: 'secondary', running: 'primary', done: 'success', failed: 'danger', cancelled: 'warning' };
                            const colour = Object.prototype.hasOwnProperty.call(colours, task.status) ? colours[task.status] : 'secondary';
                            el.innerHTML = `<span class="badge bg-${colour}">${escapeHtml(taskStatusLabel(task.status))}</span>`;
                        });
                    }
                },
                onDone: state => {
                    if (prepActiveTask !== taskName) { return; }
                    notifyJobDone(taskName, '', 'finished', state);
                    _applyPreparerControls(null);
                    const outcome = getTaskCompletionOutcome(state);
                    const label = taskName === 'preparer'
                        ? t('preparer.outcome.label', 'Preparation')
                        : t('preparer.outcome.label-batch', 'Batch preparation');
                    const tone = outcome === 'failed' ? 'text-danger' : outcome === 'cancelled' ? 'text-warning' : 'text-success';
                    const msg = outcome === 'failed'
                        ? t('preparer.outcome.failed', '{label} failed. Review the activity log before retrying; completed datasets remain available below.', {label})
                        : outcome === 'cancelled'
                            ? t('preparer.outcome.cancelled', '{label} cancelled. Completed datasets remain available below.', {label})
                            : t('preparer.outcome.finished', '{label} finished. Download completed datasets below.', {label});
                    document.getElementById('prep-status-msg').innerHTML = `<span class="${tone}">${escapeHtml(msg)}</span>`;
                    loadPreparerOutputs();  // refresh the download list with any new ZIPs
                }
            });
        }

        // The browser can restore an old choice that this computer cannot run.
        async function loadPreparerSpeakerPackages() {
            let missing = [];
            try {
                missing = (await API.post('/api/preparer/speaker_packages', {})).missing || [];
            } catch (e) {
                console.warn(e);
            }
            const select = document.getElementById('prep-diarization-mode');
            for (const option of select.options) {
                option.disabled = missing.length > 0 && option.value !== 'off';
            }
            if (missing.length) {
                select.value = 'off';
                select.setAttribute('aria-describedby', 'prep-diarization-missing');
            } else {
                select.removeAttribute('aria-describedby');
            }
            document.getElementById('prep-diarization-missing').hidden = !missing.length;
        }

        // List/download the dataset ZIPs produced by completed preparer runs.
        async function loadPreparerOutputs() {
            const el = document.getElementById('preparer-outputs');
            if (!el) { return; }
            try {
                const res = await API.get('/api/preparer/list');
                const files = res.files || [];
                if (!files.length) {
                    el.innerHTML = `<div class="text-muted small">${escapeHtml(t('preparer.outputs.empty-long', 'No datasets yet. Completed preparer runs will appear here.'))}</div>`;
                    return;
                }
                el.innerHTML = files.map(f => {
                    const when = f.modified ? formatUiDate(new Date(f.modified * 1000)) : '';
                    return `<div class="list-group-item d-flex justify-content-between align-items-center">
                        <span class="text-truncate me-2">
                            <i class="fas fa-file-zipper me-2"></i>${escapeHtml(f.filename)}
                            <span class="text-muted ms-1">${f.size_mb} MB${when ? ` · ${escapeHtml(when)}` : ''}</span>
                        </span>
                        <a class="btn btn-sm btn-outline-success flex-shrink-0" href="/api/preparer/download/${encodeURIComponent(f.filename)}" download>
                            <i class="fas fa-download me-1"></i>${escapeHtml(t('preparer.outputs.download', 'Download'))}
                        </a>
                    </div>`;
                }).join('');
            } catch (e) {
                el.innerHTML = `<div class="text-danger small">${escapeHtml(getActionErrorMessage('Preparer outputs unavailable', e, 'Check the app connection, then refresh the output list. A failed list request does not mean the output files are missing.'))}</div>`;
            }
        }
