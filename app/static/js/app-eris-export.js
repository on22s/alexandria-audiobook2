        // --- Audacity Export ---
        function isExportComplete(status) {
            return status.result?.status === 'done' && typeof status.result.message === 'string';
        }

        function pollExport(taskName) {
            const exports = {
                audacity_export: { statusId: 'audacity-status', url: '/api/export_audacity', filename: 'audacity_export.zip' },
                m4b_export: { statusId: 'm4b-status', cancelId: 'm4b-cancel-btn', url: '/api/audiobook_m4b', filename: 'audiobook.m4b' },
                chapter_export: { statusId: 'chapter-status', cancelId: 'chapter-cancel-btn' },
            };
            const config = exports[taskName];
            if (!config) { throw new Error(t('core.export.unknown-task', 'Unknown export task')); }
            claimTaskStart(taskName);
            const generation = (exportStatusGenerations.get(taskName) || 0) + 1;
            exportStatusGenerations.set(taskName, generation);
            const statusEl = document.getElementById(config.statusId);
            const cancelBtn = config.cancelId ? document.getElementById(config.cancelId) : null;
            statusEl.textContent = t('core.export.in-progress', 'Exporting...');
            if (cancelBtn) { cancelBtn.style.display = ''; }
            _startPolling(taskName, () => API.get(`/api/status/${taskName}`, {timeoutMs: 10000}), {
                doneCheck: status => !status.running,
                onTick: status => {
                    const last = status.logs[status.logs.length - 1] || '';
                    if (cancelBtn && (last.startsWith('Writing') || last.startsWith('Encoding M4B:'))) { statusEl.textContent = last; }
                },
                onDone: status => {
                    releaseTaskStart(taskName);
                    window.resetExportQualityView?.();
                    if (taskName === 'm4b_export' || taskName === 'chapter_export') { window.resetExportMasteringView?.(); }
                    if (cancelBtn) { cancelBtn.style.display = 'none'; }
                    const result = status.result;
                    const message = typeof result?.message === 'string' ? result.message : t('core.export.result-unavailable', 'Export result unavailable. Check the logs before downloading.');
                    const complete = isExportComplete(status);
                    if (!complete) {
                        statusEl.innerHTML = `<span class="text-danger"><i class="fas fa-times me-1"></i>${escapeHtml(message)}</span>`;
                    } else if (taskName === 'chapter_export') {
                        statusEl.innerHTML = `<span class="text-success"><i class="fas fa-check me-1"></i>${escapeHtml(message)}</span>`;
                        loadChapterExports();
                    } else {
                        statusEl.innerHTML = `<span class="text-success"><i class="fas fa-check me-1"></i>${escapeHtml(t('core.export.done', 'Done!'))}</span>`;
                        const a = document.createElement('a');
                        a.href = `${config.url}?t=${Date.now()}`;
                        a.download = config.filename;
                        document.body.appendChild(a);
                        a.click();
                        document.body.removeChild(a);
                        setTimeout(() => {
                            if (exportStatusGenerations.get(taskName) === generation && !taskStartClaims.has(taskName)) {
                                statusEl.innerHTML = '';
                            }
                        }, 5000);
                    }
                },
            });
        }

        window.exportAudacity = async () => {
            if (!claimTaskStart('audacity_export')) { return; }
            const statusEl = document.getElementById('audacity-status');
            statusEl.innerHTML = `<span class="text-info"><i class="fas fa-spinner fa-spin me-1"></i>${escapeHtml(t('core.export.in-progress', 'Exporting...'))}</span>`;

            try {
                window.resetExportQualityView?.();
                await API.post('/api/export_audacity', {});

                pollExport('audacity_export');
            } catch (e) {
                releaseTaskStart('audacity_export');
                statusEl.innerHTML = `<span class="text-danger"><i class="fas fa-times me-1"></i>${escapeHtml(getActionErrorMessage(t('safety.core.export.audacity-unconfirmed', 'Audacity export start is unconfirmed'), e, t('safety.core.export.audacity-recovery', 'Check the export task status and output list before starting again. If the server refused the request, review the validation details below.')))}</span>`;
            }
        };

        // --- Chapter-by-chapter export ---
        const CHAPTER_PRESETS_KEY = 'alexandria.chapter-template-presets';
        function getLocalStorageValue(key, fallback = null) {
            try { return localStorage.getItem(key) ?? fallback; } catch (e) { return fallback; }
        }
        function setLocalStorageValue(key, value) {
            try { localStorage.setItem(key, value); return true; } catch (e) { return false; }
        }
        function getChapterTemplatePresets() {
            try {
                const parsed = JSON.parse(getLocalStorageValue(CHAPTER_PRESETS_KEY, '{}'));
                return parsed && typeof parsed === 'object' && !Array.isArray(parsed)
                    ? Object.assign(Object.create(null), parsed) : Object.create(null);
            } catch (e) { return Object.create(null); }
        }
        function renderChapterTemplatePresets() {
            const select = document.getElementById('chapter-template-preset');
            if (!select) { return; }
            const current = select.value;
            select.innerHTML = `<option value="">${escapeHtml(t('audio.chapters.saved-presets', 'Saved presets'))}</option>`;
            Object.keys(getChapterTemplatePresets()).sort().forEach(name => {
                const option = document.createElement('option');
                option.value = name;
                option.textContent = name;
                select.appendChild(option);
            });
            select.value = current;
        }
        window.loadChapterTemplatePreset = function loadChapterTemplatePreset(name) {
            if (!name) { return; }
            const preset = getChapterTemplatePresets()[name];
            if (preset) {
                document.getElementById('chapter-template').value = preset.template || '';
                document.getElementById('chapter-padding').value = String(preset.padding ?? 2);
                document.getElementById('chapter-selection').value = preset.selection || '';
            }
        };
        window.saveChapterTemplatePreset = async function saveChapterTemplatePreset() {
            const getSnapshot = () => JSON.stringify({presets: getChapterTemplatePresets(),
                template: document.getElementById('chapter-template').value,
                padding: document.getElementById('chapter-padding').value,
                selection: document.getElementById('chapter-selection').value});
            const snapshot = getSnapshot();
            const values = await showPresetEditor({title: t('core.export.preset.save-title', 'Save chapter filename preset'), includeDescription: false});
            if (!values) { return; }
            if (getSnapshot() !== snapshot) {
                showToast(t('safety.core.export.preset.changed', 'The chapter settings or presets changed. Review them before saving.'), 'warning');
                return;
            }
            const {name} = values;
            const presets = getChapterTemplatePresets();
            if (Object.hasOwn(presets, name.trim())) {
                if (!await showConfirm(formatUiSafetyText('safety.core.export.preset.replace', 'Replace chapter filename preset "{name}"? Its saved template, padding and chapter selection will be replaced.', {name: name.trim()}), {title: t('safety.core.export.preset.replace-title', 'Replace chapter filename preset?'), actionLabel: t('core.export.preset.replace-action', 'Replace preset'), danger: true})) { return; }
                if (getSnapshot() !== snapshot) {
                    showToast(t('safety.core.export.preset.changed', 'The chapter settings or presets changed. Review them before saving.'), 'warning');
                    return;
                }
            }
            presets[name.trim()] = {
                template: document.getElementById('chapter-template').value.trim(),
                padding: parseInt(document.getElementById('chapter-padding').value, 10),
                selection: document.getElementById('chapter-selection').value.trim(),
            };
            if (setLocalStorageValue(CHAPTER_PRESETS_KEY, JSON.stringify(presets))) {
                renderChapterTemplatePresets();
                document.getElementById('chapter-template-preset').value = name.trim();
                showToast(t('core.export.preset.saved', 'Chapter filename preset saved.'), 'success');
            } else { showToast(t('core.export.preset.save-failed', 'Could not save preset: browser storage is unavailable.'), 'error'); }
        };
        let chapterPresetDeletePending = false;
        window.deleteChapterTemplatePreset = async function deleteChapterTemplatePreset() {
            if (chapterPresetDeletePending) { return; }
            const select = document.getElementById('chapter-template-preset');
            const name = select?.value;
            if (!name) { return; }
            const presets = getChapterTemplatePresets();
            if (!Object.hasOwn(presets, name)) { return; }
            const snapshot = JSON.stringify(presets);
            chapterPresetDeletePending = true;
            try {
                if (!await showConfirm(formatUiSafetyText('safety.core.export.preset.delete', 'Delete chapter filename preset "{name}"? This cannot be undone unless you exported your presets.', {name}), {title: t('safety.core.export.preset.delete-title', 'Delete chapter filename preset?'), actionLabel: t('core.export.preset.delete-action', 'Delete preset'), danger: true})) { return; }
                if (select.value !== name || JSON.stringify(getChapterTemplatePresets()) !== snapshot) {
                    showToast(t('safety.core.export.preset.delete-changed', 'The presets changed. Review the current selection before deleting.'), 'warning');
                    return;
                }
                delete presets[name];
                if (setLocalStorageValue(CHAPTER_PRESETS_KEY, JSON.stringify(presets))) {
                    renderChapterTemplatePresets();
                    showToast(t('core.export.preset.deleted', 'Chapter filename preset deleted.'), 'success');
                } else { showToast(t('core.export.preset.delete-failed', 'Could not delete preset: browser storage is unavailable.'), 'error'); }
            } finally {
                chapterPresetDeletePending = false;
            }
        };
        window.exportChapterTemplatePresets = function exportChapterTemplatePresets() {
            const blob = new Blob([JSON.stringify(getChapterTemplatePresets(), null, 2)], {type: 'application/json'});
            const link = document.createElement('a');
            link.href = URL.createObjectURL(blob);
            link.download = 'alexandria-chapter-presets.json';
            link.click();
            URL.revokeObjectURL(link.href);
        };
        window.importChapterTemplatePresets = function importChapterTemplatePresets(input) {
            const file = input.files?.[0];
            input.value = '';
            if (!file) { return; }
            const request = {};
            window._chapterPresetImportRequest = request;
            const isCurrent = () => window._chapterPresetImportRequest === request;
            if (file.size > 1048576) { showToast(t('audio.presets.too-large', 'Could not import presets: file exceeds the 1 MiB limit.'), 'error'); return; }
            const reader = new FileReader();
            reader.onload = () => {
                if (!isCurrent()) { return; }
                try {
                    const imported = JSON.parse(reader.result);
                    if (!imported || typeof imported !== 'object' || Array.isArray(imported)) { throw new Error('expected an object'); }
                    const valid = Object.fromEntries(Object.entries(imported).filter(([name, preset]) =>
                        name.trim() && preset && typeof preset === 'object' && typeof preset.template === 'string'));
                    if (!Object.keys(valid).length) { throw new Error('no valid presets found'); }
                    const merged = {...getChapterTemplatePresets(), ...valid};
                    if (!setLocalStorageValue(CHAPTER_PRESETS_KEY, JSON.stringify(merged))) { throw new Error('browser storage is unavailable'); }
                    renderChapterTemplatePresets();
                    showToast(t('audio.presets.imported', 'Imported {count} chapter preset(s).', {count: Object.keys(valid).length}), 'success');
                } catch (e) { showActionError(t('audio.presets.import-failed', 'Could not import presets'), e, t('audio.presets.import-failed-recovery', 'Keep the preset file. Check that it contains valid chapter presets and that browser storage is available, then import again.'), "error"); }
            };
            reader.onerror = () => {
                if (isCurrent()) { showToast(t('audio.presets.unreadable', 'Could not import presets: file could not be read.'), 'error'); }
            };
            reader.readAsText(file);
        };
        renderChapterTemplatePresets();
        // One parser for every chapter-range box: Result-tab export and the
        // Editor's generate-by-chapter panel (#1921). Returns zero-based numbers.
        window.parseChapterSelection = parseChapterSelection;
        function parseChapterSelection(value) {
            const text = value || '';
            if (text.length > 65536) { throw new Error('Chapter selection exceeds the 65,536-character input limit.'); }
            if (!text.trim()) { return null; }
            const selected = new Set();
            let expanded = 0;
            for (const part of text.split(',')) {
                const token = part.trim();
                if (!token) { continue; }
                const [first, last = first] = token.split('-').map(Number);
                if (!/^\d+(?:\s*-\s*\d+)?$/.test(token) || first < 1 || last < first) {
                    throw new Error(t('editor.chapters.enter', 'Enter chapter numbers, for example 1-3, 5.'));
                }
                if (!Number.isSafeInteger(first) || !Number.isSafeInteger(last)) {
                    throw new Error('Chapter numbers must be safe whole numbers.');
                }
                const count = last - first + 1;
                if (count > 10000 - expanded) { throw new Error('Chapter selection exceeds the 10,000-entry expansion limit.'); }
                expanded += count;
                for (let n = first; n <= last; n += 1) { selected.add(n - 1); }
            }
            if (!selected.size) { throw new Error(t('editor.chapters.enter', 'Enter chapter numbers, for example 1-3, 5.')); }
            return Array.from(selected).sort((a, b) => a - b);
        }
        function chapterExportParams() {
            return {
                format: document.getElementById('chapter-format').value,
                per_chunk_chapters: document.getElementById('chapter-per-chunk').checked,
                template: document.getElementById('chapter-template').value.trim() || '{chapter_number} - {chapter_name}',
                padding: parseInt(document.getElementById('chapter-padding').value, 10),
                book_name: document.getElementById('chapter-book-name').value.trim(),
                series_name: document.getElementById('chapter-series-name').value.trim(),
                volume_number: document.getElementById('chapter-volume').value.trim(),
                chapters: parseChapterSelection(document.getElementById('chapter-selection').value),
                changed_only: document.getElementById('chapter-changed-only').checked,
                require_ready: document.getElementById('chapter-require-ready').checked,
                ...(window.getExportMasteringOptions?.() ? {mastering: window.getExportMasteringOptions()} : {}),
                ...(window.getExportQualityOptions?.() ? {export_quality: window.getExportQualityOptions()} : {})
            };
        }
        function renderChapterList(rows, exported) {
            const el = document.getElementById('chapter-list');
            document.getElementById('chapter-zip-link').style.display = exported && rows.some(r => r.exists) ? '' : 'none';
            if (!rows.length) { el.innerHTML = `<span class="text-muted">${escapeHtml(exported ? t('audio.chapters.none-exported', 'No exported chapter files found.') : t('audio.chapters.none-planned', 'No chapter files are currently planned. Export checks saved files before keeping them.'))}</span>`; return; }
            el.innerHTML = '<ol class="mb-0 ps-3">' + rows.map(r => {
                const name = escapeHtml(r.file);
                if (exported && r.exists) {
                    return `<li><a href="/api/chapter_exports/file/${encodeURIComponent(r.file)}" download="${name}">${name}</a> <span class="text-muted">${(r.bytes / 1048576).toFixed(1)} MB</span></li>`;
                }
                return `<li><span class="font-monospace">${name}</span></li>`;
            }).join('') + '</ol>';
        }
        async function loadChapterExports() {
            const request = ++chapterPreviewRequest;
            const book = currentBookFilename;
            try {
                const m = await API.get('/api/chapter_exports');
                if (request !== chapterPreviewRequest || book !== currentBookFilename) { return; }
                if (Array.isArray(m.chapters)) { renderChapterList(m.chapters, true); }
            } catch (e) { /* nothing exported yet */ }
        }
        async function getChapterExportPreview(params) {
            const q = new URLSearchParams({ format: params.format, per_chunk_chapters: params.per_chunk_chapters, template: params.template,
                padding: params.padding, book_name: params.book_name, series_name: params.series_name, volume_number: params.volume_number,
                changed_only: params.changed_only, require_ready: params.require_ready });
            if (params.mastering) { q.set('mastering', JSON.stringify(params.mastering)); }
            if (params.chapters !== null) {
                params.chapters.forEach(index => q.append('chapters', index));
            }
            return API.get('/api/export_chapters/preview?' + q.toString());
        }
        let chapterPreviewRequest = 0;
        document.getElementById('chapter-preview-btn').addEventListener('click', async () => {
            const request = ++chapterPreviewRequest;
            const book = currentBookFilename;
            try {
                const params = chapterExportParams();
                const result = await getChapterExportPreview(params);
                if (request !== chapterPreviewRequest || book !== currentBookFilename ||
                    JSON.stringify(params) !== JSON.stringify(chapterExportParams())) { return; }
                renderChapterList(result.chapters, false);
                document.getElementById('chapter-status').textContent = params.changed_only
                    ? t('audio.chapters.planned-changed-only', '{count} chapter(s) planned for export with Changed only enabled. Saved files are checked during export.', {count: result.chapters.length})
                    : t('audio.chapters.planned', '{count} chapter(s) planned for export. Saved files are checked during export.', {count: result.chapters.length});
            } catch (e) {
                if (request === chapterPreviewRequest && book === currentBookFilename) {
                    showActionError(t('audio.chapters.preview-failed', 'Preview failed'), e, t('audio.chapters.preview-failed-recovery', 'Review the chapter range and filename template, then preview the export again.'), "error");
                }
            }
        });
        document.getElementById('chapter-export-btn').addEventListener('click', async () => {
            if (!claimTaskStart('chapter_export')) { return; }
            chapterPreviewRequest += 1;
            const statusEl = document.getElementById('chapter-status');
            const cancelBtn = document.getElementById('chapter-cancel-btn');
            statusEl.innerHTML = `<span class="text-info"><i class="fas fa-spinner fa-spin me-1"></i>${escapeHtml(t('core.export.in-progress', 'Exporting...'))}</span>`;
            cancelBtn.style.display = '';
            try {
                const book = currentBookFilename;
                const params = chapterExportParams();
                await getChapterExportPreview(params);
                if (book !== currentBookFilename || JSON.stringify(params) !== JSON.stringify(chapterExportParams())) {
                    throw new Error(t('audio.chapters.export.settings-changed', 'The book or chapter settings changed. Preview the current selection before exporting.'));
                }
                statusEl.textContent = params.changed_only
                    ? t('audio.chapters.exporting-changed-only', 'Checking saved files and exporting selected chapters with Changed only enabled…')
                    : t('audio.chapters.exporting', 'Checking saved files and exporting selected chapters…');
                window.resetExportMasteringView?.(); window.resetExportQualityView?.();
                await API.post('/api/export_chapters', params);
                pollExport('chapter_export');
            } catch (e) {
                releaseTaskStart('chapter_export');
                cancelBtn.style.display = 'none';
                statusEl.innerHTML = `<span class="text-danger"><i class="fas fa-times me-1"></i>${escapeHtml(getActionErrorMessage(t('audio.chapters.export-unconfirmed', 'Chapter export start is unconfirmed'), e, t('safety.core.export.audacity-recovery', 'Check the export task status and output list before starting again. If the server refused the request, review the validation details below.')))}</span>`;
            }
        });
        document.getElementById('chapter-cancel-btn').addEventListener('click', async () => {
            await cancelTask('/api/export_chapters/cancel');
        });
        loadChapterExports();

        // Handle M4B cover image upload
        document.getElementById('m4b-cover-input').addEventListener('change', async (e) => {
            const file = e.target.files[0];
            const statusEl = document.getElementById('m4b-cover-status');
            if (!file) { return; }
            window.invalidateM4bPublicationCover?.();
            const formData = new FormData();
            formData.append('file', file);
            try {
                const resp = await fetch('/api/m4b_cover', { method: 'POST', body: formData });
                await API._handleError(resp);
                statusEl.textContent = t('audio.m4b.cover.uploaded', 'Uploaded');
                statusEl.className = 'small text-success';
            } catch (err) {
                console.error('Failed to upload M4B cover:', err);
                statusEl.textContent = describeApiError(err);
                statusEl.className = 'small text-danger';
            }
        });

        window.removeM4bCover = async () => {
            window.invalidateM4bPublicationCover?.();
            const statusEl = document.getElementById('m4b-cover-status');
            try {
                await API.del('/api/m4b_cover');
                document.getElementById('m4b-cover-input').value = '';
                statusEl.textContent = t('audio.m4b.cover.removed', 'Removed');
                statusEl.className = 'small text-muted';
            } catch (err) {
                console.error('Failed to remove M4B cover:', err);
                statusEl.textContent = describeApiError(err);
                statusEl.className = 'small text-danger';
            }
        };

        window.cancelM4B = () => cancelTask('/api/merge_m4b/cancel');

        window.exportM4B = async () => {
            if (!claimTaskStart('m4b_export')) { return; }
            const statusEl = document.getElementById('m4b-status');
            const perChunk = document.getElementById('m4b-per-chunk').checked;
            statusEl.innerHTML = `<span class="text-info"><i class="fas fa-spinner fa-spin me-1"></i>${escapeHtml(t('audio.m4b.exporting', 'Exporting M4B...'))}</span>`;

            try {
                const publication = await window.getM4bPublicationPayload?.() || {};
                window.resetExportMasteringView?.(); window.resetExportQualityView?.();
                await API.post('/api/merge_m4b', {
                    per_chunk_chapters: perChunk,
                    title: document.getElementById('m4b-title').value,
                    author: document.getElementById('m4b-author').value,
                    narrator: document.getElementById('m4b-narrator').value,
                    year: document.getElementById('m4b-year').value,
                    description: document.getElementById('m4b-description').value,
                    require_ready: document.getElementById('m4b-require-ready').checked,
                    ...publication,
                    ...(window.getExportMasteringOptions?.() ? {mastering: window.getExportMasteringOptions()} : {}),
                    ...(window.getExportQualityOptions?.() ? {export_quality: window.getExportQualityOptions()} : {})
                });

                pollExport('m4b_export');
            } catch (e) {
                releaseTaskStart('m4b_export');
                statusEl.innerHTML = `<span class="text-danger"><i class="fas fa-times me-1"></i>${escapeHtml(getActionErrorMessage(t('audio.m4b.export-unconfirmed', 'M4B export start is unconfirmed'), e, t('safety.core.export.audacity-recovery', 'Check the export task status and output list before starting again. If the server refused the request, review the validation details below.')))}</span>`;
            }
        };

