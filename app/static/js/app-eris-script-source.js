        // --- Script Tab ---
        function renderEpubExtractionReport(report) {
            const panel = document.getElementById('epub-extraction-report-panel');
            const preview = document.getElementById('epub-extraction-report-json');
            if (!panel || !preview) { return; }
            preview.textContent = report ? JSON.stringify(report, null, 2) : '';
            panel.hidden = !report;
            panel.open = false;
        }
        function getControlCharacterWarning(values) {
            if (!values) { return ''; }
            const isText = values.source_kind === 'text';
            if (values.count === 1) {
                return isText
                    ? t('script.upload.control-characters.text.one', 'Script generation refuses this book because of {count} invisible control character ({characters}). It is in {places}. Remove it from the file, then upload the book again.', values)
                    : t('script.upload.control-characters.one', 'Script generation refuses this book because of {count} invisible control character ({characters}). It is in {places}. Remove it from the EPUB, then upload the book again.', values);
            }
            return isText
                ? t('script.upload.control-characters.text.many', 'Script generation refuses this book because of {count} invisible control characters ({characters}). They are in {places}. Remove them from the file, then upload the book again.', values)
                : t('script.upload.control-characters.many', 'Script generation refuses this book because of {count} invisible control characters ({characters}). They are in {places}. Remove them from the EPUB, then upload the book again.', values);
        }
        function getReadaloudWarning(upload) {
            const ctrl = upload.control_character_warning
                || (upload.readaloud_warning_key === 'script.upload.control-characters' ? upload.readaloud_warning_values : null);
            const ctrlNotice = ctrl ? getControlCharacterWarning(ctrl) : '';
            const reader = upload.html_reader_warning;
            const readerNotice = reader
                ? (reader.command
                    ? t('script.upload.html-package-missing', 'The package selectolax is missing or does not load, so the app reads HTML chapters with its older reader. The log names the reason. With Pinokio, stop the app and click Update. With your own Python environment, run this command in it, then restart the app: {command}', reader)
                    : t('script.upload.html-older-reader', 'The app reads some HTML chapters with its older reader, because the newer one cannot read them correctly. The log names the reason for each chapter. Chapters: {count}. First: {resource}', reader))
                : '';
            const inlineNotice = upload.inline_text_warning || '';
            const sec = upload.secondary_readaloud_warning;
            let otherNotice = '';
            if (sec) {
                otherNotice = getNavigationWarning({
                    readaloud_warning: sec.text || '',
                    readaloud_warning_key: sec.key,
                    readaloud_warning_values: sec.values,
                    ambiguous_navigation_encoding: upload.ambiguous_navigation_encoding,
                });
            } else if (upload.readaloud_warning_key === 'script.upload.control-characters' && upload.ambiguous_navigation_encoding) {
                otherNotice = getNavigationWarning({ readaloud_warning_key: 'script.upload.ambiguous-navigation' });
            } else if ((upload.readaloud_warning_key && upload.readaloud_warning_key !== 'script.upload.control-characters')
                || upload.ambiguous_navigation_encoding
                || (!ctrlNotice && !readerNotice)) {
                otherNotice = getNavigationWarning(upload);
            }
            return joinUiSentences([ctrlNotice, otherNotice, inlineNotice, readerNotice]);
        }
        function getNavigationWarning(upload) {
            if (upload.readaloud_warning_key === 'script.upload.ambiguous-navigation' || upload.ambiguous_navigation_encoding) {
                const notice = t('script.upload.ambiguous-navigation', 'The EPUB table of contents can be read in two encodings. Check the chapter titles before recording.');
                if (upload.ambiguous_navigation_encoding) {
                    return joinUiSentences([getReadaloudExportWarning(upload), notice]);
                }
                return notice;
            }
            return getReadaloudExportWarning(upload);
        }
        function getReadaloudExportWarning(upload) {
            const values = upload.readaloud_warning_values;
            switch (upload.readaloud_warning_key) {
                case 'script.upload.unsafe-member':
                    return t('script.upload.unsafe-member', 'Read-along export is unavailable. Unsafe EPUB archive member: {member}', values);
                case 'script.upload.missing-nav-target':
                    return t('script.upload.missing-nav-target', 'Read-along export will skip table of contents links to missing files, including {href}.', values);
                case 'script.upload.rebuilt-nav':
                    return t('script.upload.rebuilt-nav', 'Could not use EPUB navigation files {members}. Read-along export will rebuild navigation from the NCX.', values);
                case 'script.upload.replaced-nav':
                    return t('script.upload.replaced-nav', 'Skipped unsafe EPUB navigation file {member}. Using the NCX table of contents.', values);
                case 'script.upload.skipped-navigation':
                    return t('script.upload.skipped-navigation', 'Skipped unsafe EPUB navigation files: {members}', values);
                case 'script.upload.readaloud-warning':
                    return t('script.upload.readaloud-warning', 'Read-along export is unavailable. {detail}', values);
                default:
                    return upload.readaloud_warning || '';
            }
        }
        window.renderEpubExtractionReport = renderEpubExtractionReport;

        window.selectExistingScriptUpload = async () => {
            const select = document.getElementById('existing-upload-select');
            if (!select.value) { return; }
            window.resetDocxPreview?.();
            window.resetCalibreSourceView?.();
            window.resetReadalongViews?.();
            const filename = select.value;
            let book = currentBookFilename;
            const request = {};
            window._bookSelectionEpoch++;
            window._existingUploadSelectionRequest = request;
            const isCurrent = () => window._existingUploadSelectionRequest === request
                && select.value === filename && currentBookFilename === book;
            if (!await ensureCastListEditsDiscardable()) {
                if (isCurrent()) { select.value = currentBookFilename; }
                return;
            }
            if (!isCurrent()) { return; }
            window.renderEpubExtractionReport?.(null);
            const statusEl = document.getElementById('upload-status');
            const selecting = enqueueBookSelection(request, async () => {
                if (!isCurrent()) { return; }
                const result = await API.post('/api/uploads/select', { filename });
                if (!isCurrent()) { return; }
                applyCurrentBookFilename(result.stored_filename);
                book = currentBookFilename;
                if (/^[0-9a-f]{64}$/.test(result.book_identity_token || '')) {
                    window._selectedUploadIdentity = { filename: book, token: result.book_identity_token, request };
                }
                document.getElementById('file-upload').value = '';
                statusEl.innerHTML = `<span class="text-success"><i class="fas fa-check me-1"></i>${escapeHtml(t('script.existing-upload.reusing', 'Reusing: {file}', {file: result.stored_filename}))}</span>`;
                document.getElementById('cast-list-panel').style.display = 'none';
                clearCastListEditor();
                await loadCastList(false);
            });
            try { await selecting; }
            catch (e) {
                if (isCurrent()) { statusEl.innerHTML = `<span class="text-danger">${escapeHtml(getActionErrorMessage(t('script.existing-upload.select-unconfirmed', 'Book selection was not confirmed'), e, t('script.existing-upload.select-recovery', 'Check the current loaded book before selecting another upload.')))}</span>`; }
            } finally {
                if (window._existingUploadSelectionPending === selecting) { window._existingUploadSelectionPending = null; }
            }
        };

        window.openRetainedDocxDetails = async function() {
            const details = document.getElementById('docx-retained-details');
            details.hidden = false;
            details.textContent = t('script.docx.loading-metadata', 'Loading retained DOCX metadata...');
            try {
                const inventory = await API.get('/api/uploads/docx-retained');
                details.textContent = JSON.stringify(inventory, null, 2);
            } catch (error) {
                details.textContent = t('script.docx.inventory-unavailable', 'Retained DOCX inventory unavailable. Retry inspection before offline cleanup.');
            }
        };

        let docxPreviewCandidate = null;
        window.resetDocxPreview = function() {
            docxPreviewCandidate = null;
            document.getElementById('docx-preview-panel').hidden = true;
            document.getElementById('docx-preview-cancel').disabled = false;
            for (const id of ['docx-preview-policy', 'docx-preview-warnings', 'docx-preview-text']) {
                document.getElementById(id).textContent = '';
            }
        };
        function isCurrentDocxPreview(candidate) {
            return docxPreviewCandidate === candidate
                && window._existingUploadSelectionRequest === candidate.request
                && window._bookSelectionEpoch === candidate.epoch
                && currentBookFilename === candidate.book
                && document.getElementById('file-upload').files[0] === candidate.file;
        }
        async function sendDocxUpload(file, digest = null) {
            const body = new FormData();
            body.append('file', file);
            const query = digest === null ? '&docx_preview=true'
                : `&docx_confirmed=true&docx_preview_digest=${encodeURIComponent(digest)}`;
            const response = await fetch('/api/upload?select_active=false' + query, {method: 'POST', body});
            await API._handleError(response);
            return response.json();
        }
        window.previewDocxUpload = async function(file, request) {
            window.resetDocxPreview();
            const candidate = {file, request, epoch: window._bookSelectionEpoch, book: currentBookFilename, accepting: false};
            docxPreviewCandidate = candidate;
            const status = document.getElementById('upload-status');
            try {
                const preview = await sendDocxUpload(file);
                if (!isCurrentDocxPreview(candidate)) { return; }
                if (typeof preview.text !== 'string' || typeof preview.policy_text !== 'string'
                    || !Array.isArray(preview.warnings) || !preview.warnings.every(value => typeof value === 'string')
                    || !/^[0-9a-f]{64}$/.test(preview.preview_digest || '')) {
                    throw new Error(t('script.docx.invalid-preview', 'Invalid DOCX preview response; preview this file again.'));
                }
                candidate.preview = preview;
                document.getElementById('docx-preview-policy').textContent = preview.policy_text;
                document.getElementById('docx-preview-warnings').textContent = preview.warnings.join('\n');
                document.getElementById('docx-preview-text').textContent = preview.text;
                document.getElementById('docx-preview-accept').disabled = false;
                document.getElementById('docx-preview-panel').hidden = false;
                status.textContent = t('script.docx.review-before-accepting', 'Review the entire extracted text before accepting. The current book is unchanged.');
            } catch (error) {
                if (!isCurrentDocxPreview(candidate)) { return; }
                window.resetDocxPreview();
                document.getElementById('file-upload').value = '';
                status.textContent = describeApiError(error);
            }
        };
        window.cancelDocxPreview = function() {
            if (docxPreviewCandidate?.selecting) {
                document.getElementById('upload-status').textContent = t('script.docx.selection-submitted', 'Book selection has already been submitted; wait for its result before selecting another book.');
                return;
            }
            window.resetDocxPreview();
            window._bookSelectionEpoch++;
            window._existingUploadSelectionRequest = {};
            document.getElementById('file-upload').value = '';
            document.getElementById('upload-status').textContent = t('script.docx.preview-cancelled', 'DOCX preview cancelled. No new source selected.');
        };
        window.acceptDocxPreview = async function() {
            const candidate = docxPreviewCandidate;
            if (!candidate || !candidate.preview || candidate.accepting || !isCurrentDocxPreview(candidate)) { return; }
            candidate.accepting = true;
            document.getElementById('docx-preview-accept').disabled = true;
            const status = document.getElementById('upload-status');
            try {
                const uploaded = await sendDocxUpload(candidate.file, candidate.preview.preview_digest);
                if (!isCurrentDocxPreview(candidate)) { return; }
                if (uploaded.preview_digest !== candidate.preview.preview_digest || typeof uploaded.stored_filename !== 'string') {
                    throw new Error('DOCX acceptance receipt did not match the displayed preview.');
                }
                await enqueueBookSelection(candidate.request, async () => {
                    if (!isCurrentDocxPreview(candidate)) { return; }
                    if (!await ensureCastListEditsDiscardable()) {
                        candidate.accepting = false;
                        document.getElementById('docx-preview-accept').disabled = false;
                        return;
                    }
                    if (!isCurrentDocxPreview(candidate)) { return; }
                    candidate.selecting = true;
                    document.getElementById('docx-preview-cancel').disabled = true;
                    status.textContent = t('script.docx.selecting-accepted', 'Selecting the accepted DOCX text...');
                    const selected = await API.post('/api/uploads/select', {filename: uploaded.stored_filename});
                    if (!isCurrentDocxPreview(candidate)) { return; }
                    candidate.selectedBook = selected.stored_filename;
                    applyCurrentBookFilename(selected.stored_filename);
                    if (/^[0-9a-f]{64}$/.test(selected.book_identity_token || '')) {
                        window._selectedUploadIdentity = {filename: currentBookFilename, token: selected.book_identity_token, request: candidate.request};
                    }
                    document.getElementById('existing-upload-select').value = '';
                    status.textContent = t('script.docx.accepted', 'Accepted DOCX text: {file}. Exact original and receipt retained.', {file: selected.stored_filename});
                    document.getElementById('cast-list-panel').style.display = 'none';
                    clearCastListEditor();
                    await loadCastList(false);
                    if (window._existingUploadSelectionRequest !== candidate.request
                        || window._bookSelectionEpoch !== candidate.epoch
                        || currentBookFilename !== selected.stored_filename) { return; }
                    await loadExistingScriptUploads();
                });
            } catch (error) {
                if (!isCurrentDocxPreview(candidate)
                    && !(candidate.selectedBook === currentBookFilename
                        && window._existingUploadSelectionRequest === candidate.request
                        && window._bookSelectionEpoch === candidate.epoch)) { return; }
                window.resetDocxPreview();
                // Same same-file retry rule as the preview catch above:
                // clear the input so picking this DOCX again fires 'change'.
                document.getElementById('file-upload').value = '';
                status.textContent = t('script.docx.accept-unconfirmed', 'DOCX acceptance or selection was not confirmed. Check existing uploads and the current book before retrying. {error}', {error: describeApiError(error)});
            }
        };

        document.getElementById('file-upload').addEventListener('change', async () => {
            window.resetDocxPreview?.();
            window.resetCalibreSourceView?.();
            window.resetReadalongViews?.();
            const fileInput = document.getElementById('file-upload');
            const statusEl = document.getElementById('upload-status');
            if (fileInput.files.length === 0) { return; }
            const file = fileInput.files[0];
            const includeExtractionReport = /\.epub$/i.test(file.name)
                && document.getElementById('epub-extraction-report-enabled')?.checked === true;
            if (!await ensureCastListEditsDiscardable()) { fileInput.value = ''; return; }
            if (fileInput.files[0] !== file) { return; }
            window.renderEpubExtractionReport?.(null);

            const request = {};
            window._bookSelectionEpoch++;
            window._existingUploadSelectionRequest = request;
            const isCurrent = () => window._existingUploadSelectionRequest === request
                && fileInput.files[0] === file;
            statusEl.innerHTML = `<span class="text-info"><i class="fas fa-spinner fa-spin me-1"></i>${escapeHtml(t('script.upload.loading', 'Loading file...'))}</span>`;
            if (/\.docx$/i.test(file.name)) {
                await window.previewDocxUpload(file, request);
                return;
            }
            try {
                await enqueueBookSelection(request, async () => {
                    if (!isCurrent()) { return; }
                    const res = await API.upload(file, {includeExtractionReport});
                    if (!isCurrent()) { return; }
                    applyCurrentBookFilename(res.stored_filename);
                    window.renderEpubExtractionReport?.(res.extraction_report || null);
                    if (/^[0-9a-f]{64}$/.test(res.book_identity_token || '')) {
                        window._selectedUploadIdentity = { filename: currentBookFilename, token: res.book_identity_token, request };
                    }
                    document.getElementById('existing-upload-select').value = '';
                    const fileStatus = res.reused
                        ? t('script.upload.status-reused', 'Reused existing copy: {file}', {file: res.stored_filename})
                        : t('script.upload.status-loaded', 'Loaded: {file}', {file: res.stored_filename});
                    statusEl.innerHTML = `<span class="text-success"><i class="fas fa-check me-1"></i>${escapeHtml(fileStatus)}</span>`;
                    if (res.readaloud_warning) {
                        statusEl.innerHTML += ` <span class="text-warning">${escapeHtml(getReadaloudWarning(res))}</span>`;
                    }
                    document.getElementById('cast-list-panel').style.display = 'none';
                    clearCastListEditor();
                    await loadCastList(false);
                    if (!isCurrent()) { return; }
                    await loadExistingScriptUploads();
                });
            } catch (e) {
                if (!isCurrent()) { return; }
                // Clear the input so re-picking the same file fires 'change'
                // again; otherwise the "try again" message cannot be acted on.
                fileInput.value = '';
                window.renderEpubExtractionReport?.(null);
                statusEl.innerHTML = `<span class="text-danger"><i class="fas fa-times me-1"></i>${escapeHtml(getActionErrorMessage(t('script.upload.unconfirmed', 'Book upload was not confirmed'), e, t('script.upload.unconfirmed-recovery', 'Check the current loaded book and existing uploads before uploading again.')))}</span>`;
            }
        });

