// Full mixed candidates are private until explicit review and delivery checks.
const SoundMixes = (() => {
    let sequence = 0, busy = false, context = null, profiles = null, savedRows = null;
    const el = id => document.getElementById(id);
    const box = () => el('sound-mixes-content');
    const message = value => { el('sound-mixes-status').textContent = value; };
    const make = (tag, text = '') => { const node = document.createElement(tag); node.textContent = text; return node; };
    const digest = value => typeof value === 'string' && /^[a-f0-9]{64}$/.test(value);
    const integer = (value, low, high) => Number.isSafeInteger(value) && value >= low && value <= high;
    function button(label, callback) {
        const node = make('button', label); node.type = 'button'; node.className = 'btn btn-sm btn-outline-secondary me-2 my-1'; node.onclick = callback; return node;
    }
    function stopAudio() {
        box().querySelectorAll('audio').forEach(audio => { audio.onended = null; audio.pause(); audio.removeAttribute('src'); audio.load(); });
    }
    function setBusy(value) {
        busy = value;
        box().querySelectorAll('button,input,select,textarea').forEach(node => { node.disabled = value; });
        el('sound-mixes-refresh').disabled = value;
    }
    async function json(url, body) {
        const response = await fetch(url, body === undefined ? {} : {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
        await API._handleError(response); return response.json();
    }
    async function getCurrentContext() {
        const response = await fetch('/api/sound_design/cues?offset=0&limit=1');
        if (response.status === 409) {
            let refused = null;
            try { refused = await response.json(); } catch (_error) { refused = null; }
            if (refused?.message_key === 'error.sound.cues.no_active_book') { return null; }
            const detail = refused?.detail;
            const failure = new Error(typeof detail === 'string' && detail ? detail : (detail?.message || t('sound.mixes.invalid-context', 'Invalid current book context.')));
            failure.status = 409;
            if (detail !== undefined) { failure.detail = detail; }
            if (typeof refused?.message_key === 'string') { failure.messageKey = refused.message_key; }
            if (refused?.message_values && typeof refused.message_values === 'object') { failure.messageValues = refused.message_values; }
            if (refused?.data && typeof refused.data === 'object') { failure.data = refused.data; }
            throw failure;
        }
        await API._handleError(response);
        const snapshot = await response.json();
        if (!digest(snapshot?.context_revision)) { throw new Error(t('sound.mixes.invalid-context', 'Invalid current book context.')); }
        return snapshot.context_revision;
    }
    async function sourceJson(response) {
        const limit = 65536, declared = response.headers.get('Content-Length');
        if (declared !== null && (!/^\d+$/.test(declared) || !integer(Number(declared), 0, limit))) {
            await response.body?.cancel();
            throw new Error(t('sound.mixes.source-too-large', 'Source comparison response exceeds its limit.'));
        }
        if (!response.body) { throw new Error(t('sound.mixes.source-unavailable-response', 'Source comparison response is unavailable.')); }
        const reader = response.body.getReader(), parts = []; let bytes = 0, reads = 0;
        try {
            while (true) {
                const {done, value} = await reader.read();
                if (done) { break; }
                reads += 1;
                if (reads > limit || !(value instanceof Uint8Array) || value.byteLength > limit - bytes) {
                    await reader.cancel();
                    throw new Error(t('sound.mixes.source-too-large', 'Source comparison response exceeds its limit.'));
                }
                bytes += value.byteLength;
                if (value.byteLength) { parts.push(value.slice()); }
            }
        } finally { reader.releaseLock(); }
        const joined = new Uint8Array(bytes); let offset = 0;
        for (const part of parts) { joined.set(part, offset); offset += part.byteLength; }
        return JSON.parse(new TextDecoder('utf-8', {fatal: true}).decode(joined));
    }
    // Error bodies can carry a source page. Keep the same byte and read
    // limits when the shared error handler reads one, without cloning it.
    function sourceResponse(response) {
        const {ok, status, statusText, headers} = response;
        return {ok, status, statusText, headers, json: () => sourceJson(response)};
    }
    function sourcePage(report, row, offset, expected = null) {
        if (!report || Object.keys(report).sort().join(',') !== 'approval_revision,candidate_revision,next_offset,offset,page,page_size,schema,snapshot,status,total'
            || report.schema !== 1 || !['differences', 'unavailable'].includes(report.status) || !digest(report.snapshot)
            || report.candidate_revision !== row.candidate_revision || report.approval_revision !== row.approval_revision
            || report.offset !== offset || report.page_size !== 8192 || !integer(report.total, 1, Number.MAX_SAFE_INTEGER)
            || !integer(offset, 0, report.total - 1) || typeof report.page !== 'string' || report.page.length > 16384
            || Array.from(report.page).length !== Math.min(8192, report.total - offset)
            || report.next_offset !== (offset + 8192 < report.total ? offset + 8192 : null)
            || (expected && (report.snapshot !== expected.snapshot || report.total !== expected.total || report.status !== expected.status))) {
            throw new Error(t('safety.sound.mixes.source-changed', 'Source comparison changed or could not be verified.'));
        }
        return report;
    }
    function validate(data) {
        if (!data || !Array.isArray(data.candidates) || data.candidates.length > 16) { throw new Error(t('sound.mixes.invalid-inventory', 'Invalid candidate inventory.')); }
        if (!data.delivery_profiles || Object.keys(data.delivery_profiles).sort().join(',') !== 'm4b,mp3,wav') { throw new Error(t('sound.mixes.invalid-profiles', 'Invalid delivery profiles.')); }
        for (const profile of Object.values(data.delivery_profiles)) {
            if (!profile || typeof profile.available !== 'boolean'
                || (profile.available ? !digest(profile.revision) : profile.revision !== null)
                || typeof profile.summary !== 'string' || !profile.summary.length || profile.summary.length > 1024) { throw new Error(t('sound.mixes.invalid-profile', 'Invalid delivery profile.')); }
        }
        const seen = new Set();
        for (const row of data.candidates) {
            if (!row || typeof row.stage !== 'string' || !/^render-[A-Za-z0-9_-]{1,128}$/.test(row.stage) || seen.has(row.stage)
                || !digest(row.recovery_revision) || !integer(row.bytes, 0, 4 * 1024 ** 3) || row.media_verified !== false
                || !['incomplete', 'invalid_metadata', 'metadata_ready'].includes(row.status)
                || !['absent', 'invalid', 'recorded'].includes(row.approval_status)) { throw new Error(t('sound.mixes.invalid-inventory', 'Invalid candidate inventory.')); }
            seen.add(row.stage);
            if (row.status === 'metadata_ready' && (!digest(row.candidate_revision) || !digest(row.context_revision)
                || typeof row.book_id !== 'string' || row.book_id.length > 2048
                || !integer(row.frame_rate, 1, 192000) || !integer(row.frames, 1, row.frame_rate * 86400))) { throw new Error(t('sound.mixes.invalid-timing', 'Invalid candidate timing.')); }
            if (row.approval_status === 'recorded' && (!digest(row.approval_revision) || !row.delivery || !['mp3','wav','m4b'].includes(row.delivery.format))) { throw new Error(t('sound.mixes.invalid-approval', 'Invalid approval record.')); }
        }
        return data.candidates;
    }
    async function refresh() {
        if (busy) { return {status: 'busy'}; }
        const token = ++sequence; context = null; stopAudio(); box().replaceChildren(); message(t('sound.mixes.loading', 'Loading saved mixes…'));
        try {
            // The cue snapshot needs idle admission; do not race it with the
            // candidate listing's audio task claim.
            const contextRevision = await getCurrentContext();
            if (token !== sequence) { return {status: 'superseded'}; }
            const inventory = await json('/api/sound_design/candidates');
            const rows = validate(inventory);
            if (token !== sequence) { return {status: 'superseded'}; }
            context = contextRevision;
            profiles = inventory.delivery_profiles;
            savedRows = rows;
            if (context) {
                box().append(button(t('sound.mixes.render', 'Render full mix'), () => action(async () => {
                    await json('/api/sound_design/candidates/render', {context_revision: context});
                })));
            }
            for (const row of rows) { renderRow(row, token); }
            message(context ? t('sound.mixes.loaded', 'Saved mixes loaded. Playback verifies audio; approval rechecks current sources and takes.')
                : t('sound.mixes.no-active-book', 'No active book; render is unavailable. Saved mixes remain visible.'));
            return {status: 'loaded'};
        } catch (error) {
            if (token !== sequence) { return {status: 'superseded'}; }
            context = null; box().replaceChildren();
            if (savedRows && profiles) { for (const row of savedRows) { renderRow(row, token); } }
            message(describeApiError(error)); return {status: 'failed'};
        }
    }
    async function action(work, onSuccess = null) {
        if (busy) { return; }
        const token = sequence; stopAudio(); setBusy(true); let failure = null, result = null;
        try { result = await work(); } catch (error) { failure = describeApiError(error); }
        finally { setBusy(false); }
        if (token === sequence) {
            const loading = refresh(), refreshToken = sequence, outcome = await loading;
            if (refreshToken !== sequence || outcome.status === 'failed') { return; }
            if (failure) { message(t('sound.mixes.retry-after-error', '{detail} Refresh saved mixes before retrying.', {detail: failure})); }
            else if (onSuccess) { onSuccess(result); }
        }
    }
    async function deliver(row, confirmation = null) {
        const response = await fetch(`/api/sound_design/candidates/${row.stage}/deliver`, {
            method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({
                candidate_revision: row.candidate_revision, approval_revision: row.approval_revision,
                integrity_confirmation: confirmation})});
        try {
            await API._handleError(response.status === 409 ? sourceResponse(response) : response);
        } catch (error) {
            if (error.status !== 409 || error.messageKey || error.detail?.page === undefined) { throw error; }
            return {sourceReport: sourcePage(error.detail, row, 0)};
        }
        const result = await response.json(), quality = result?.quality;
        if (result?.status !== 'published' || result.file !== `mixed_audiobook.${row.delivery.format}`
            || result.candidate_revision !== row.candidate_revision || result.approval_revision !== row.approval_revision
            || !Array.isArray(result.warnings) || result.warnings.length > 20 || result.warnings.some(w => typeof w !== 'string' || w.length > 2048)
            || (quality !== null && (!quality || quality.status !== 'verified' || !digest(quality.sha256)
                || !integer(quality.output_bytes, 1, 4 * 1024 ** 3)))) { throw new Error(t('safety.sound.mixes.delivery-unverified', 'Delivery response could not be verified. Check the saved output before retrying.')); }
        return result;
    }
    function showSourceReview(row, first) {
        const token = sequence, expected = {snapshot: first.snapshot, total: first.total, status: first.status};
        const pages = Math.ceil(first.total / first.page_size), panel = make('div'); panel.className = 'border rounded p-2 my-2';
        panel.append(make('strong', first.status === 'unavailable' ? t('safety.sound.mixes.source-unavailable', 'Original source comparison is unavailable') : t('safety.sound.mixes.review-source', 'Review source text before delivery')));
        const range = make('p'), text = make('pre');
        text.style.whiteSpace = 'pre-wrap'; text.style.maxHeight = '40vh'; text.style.overflow = 'auto';
        const consent = make('input'); consent.type = 'checkbox'; consent.checked = false;
        const label = make('label', first.status === 'unavailable'
            ? t('safety.sound.mixes.consent-unavailable', 'I reviewed all {pages} pages of this explanation and want to deliver without an original-source comparison.', {pages})
            : t('safety.sound.mixes.consent', 'I reviewed all {pages} pages of this source comparison and want to deliver this exact text.', {pages}));
        label.append(consent);
        let current = 0, next = null;
        const previous = button(t('sound.mixes.source-previous', 'Previous source page'), () => loadPage(current - 8192));
        const following = button(t('sound.mixes.source-next', 'Next source page'), () => { if (next !== null) { return loadPage(next); } });
        const jump = make('input'); jump.type = 'number'; jump.min = '1'; jump.max = String(pages); jump.step = '1';
        jump.oninput = () => { consent.checked = false; };
        const jumpLabel = make('label', t('sound.mixes.source-page', 'Source page')); jumpLabel.append(jump);
        const go = button(t('sound.mixes.source-go', 'Go to source page'), () => {
            const number = Number(jump.value);
            if (!jump.value.trim() || !integer(number, 1, pages)) { message(t('sound.mixes.source-range', 'Choose a source page from 1 to {pages}.', {pages})); return; }
            return loadPage((number - 1) * 8192);
        });
        function present(page) {
            current = page.offset; next = page.next_offset;
            text.textContent = page.page; consent.checked = false;
            jump.value = String(Math.floor(current / 8192) + 1);
            range.textContent = pages === 1
                ? t('sound.mixes.source-range-one', 'Page {page} of {pages}. Entire report shown. Delivery rechecks the current text and audio.', {page: jump.value, pages})
                : t('sound.mixes.source-range-many', 'Page {page} of {pages}. This is part of the report; use the page controls to inspect the complete report. Delivery rechecks the current text and audio.', {page: jump.value, pages});
            previous.disabled = current === 0; following.disabled = next === null;
        }
        async function loadPage(offset) {
            if (busy || token !== sequence || !panel.isConnected || !integer(offset, 0, expected.total - 1)) { return; }
            consent.checked = false; setBusy(true); let page, failure;
            try {
                const response = await fetch(`/api/sound_design/candidates/${row.stage}/source_review`, {
                    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({
                        candidate_revision: row.candidate_revision, approval_revision: row.approval_revision,
                        expected_snapshot: expected.snapshot, offset})});
                await API._handleError(sourceResponse(response));
                if (response.status !== 200) { throw new Error(t('safety.sound.mixes.source-stale', 'Source comparison is stale or unavailable.')); }
                page = sourcePage(await sourceJson(response), row, offset, expected);
            } catch (error) { failure = describeApiError(error); }
            finally { setBusy(false); }
            // Invalidation drops the panel but retains busy until the current
            // request exits. Do not abort it early and lose worker ownership.
            if (token !== sequence || !panel.isConnected) { return; }
            if (failure) { panel.remove(); message(t('sound.mixes.retry-after-error', '{detail} Refresh saved mixes before retrying.', {detail: failure})); return; }
            present(page);
        }
        panel.append(range, previous, following, jumpLabel, go, text, label);
        panel.append(button(t('safety.sound.mixes.confirm-deliver', 'Confirm source text and deliver'), () => {
            if (busy || token !== sequence || !panel.isConnected) { return; }
            if (!consent.checked) { message(t('safety.sound.mixes.consent-required', 'Review the complete source comparison and check its confirmation.')); return; }
            consent.checked = false;
            return action(() => deliver(row, expected.snapshot), result => showDelivery(row, result));
        }));
        box().append(panel); present(first);
        message(t('safety.sound.mixes.source-required', 'Source review is required; no delivery was published.'));
    }
    function showDelivery(row, result) {
        if (result.sourceReport) {
            showSourceReview(row, result.sourceReport); return;
        }
        message(t('sound.mixes.published', 'Published {file}.{warnings}', {file: result.file, warnings: result.warnings.length ? ' ' + result.warnings.join(' ') : ''}));
        if (result.quality !== null) {
            const link = make('a', t('sound.mixes.download', 'Download {format} mixed audiobook', {format: row.delivery.format.toUpperCase()}));
            link.href = `/api/sound_design/delivery/${row.delivery.format}/download?sha256=${result.quality.sha256}`;
            link.download = result.file; link.className = 'btn btn-sm btn-primary my-2'; box().append(link);
        }
    }
    function renderRow(row, token) {
        const card = make('div'); card.className = 'border rounded p-2 my-2';
        card.append(make('strong', row.status === 'metadata_ready' ? t('sound.mixes.book', 'Book: {book}', {book: row.book_id}) : t('sound.mixes.incomplete', 'Incomplete or damaged mix')));
        card.append(make('p', row.approval_status === 'recorded'
            ? t('sound.mixes.approved', '{size} MiB. Approval recorded; delivery must recheck current sources and settings.', {size: (row.bytes / 1024 ** 2).toFixed(1)})
            : t('sound.mixes.not-approved', '{size} MiB. No valid approval recorded.', {size: (row.bytes / 1024 ** 2).toFixed(1)})));
        if (row.status === 'metadata_ready') {
            if (row.approval_status === 'recorded') {
                card.append(button(t('sound.mixes.deliver', 'Deliver saved {format} approval', {format: row.delivery.format.toUpperCase()}), () => action(
                    () => deliver(row), result => showDelivery(row, result))));
            }
            const duration = row.frames / row.frame_rate;
            card.append(make('p', t('sound.mixes.duration', 'Duration: {seconds} seconds. Playback continues in verified sections of up to 30 seconds.', {seconds: duration.toFixed(2)})));
            const label = make('label', t('sound.mixes.start-at', 'Start listening at seconds')), start = make('input');
            start.type = 'number'; start.min = '0'; start.max = String(duration); start.step = 'any'; start.value = '0'; label.append(start); card.append(label);
            const audio = make('audio'); audio.controls = true; audio.preload = 'none'; let next = 0;
            function playFrame(first) {
                if (token !== sequence || busy) { return; }
                const last = Math.min(row.frames, first + row.frame_rate * 30); next = last;
                audio.src = `/api/sound_design/candidates/${row.stage}/audition?candidate_revision=${row.candidate_revision}&start_frame=${first}&end_frame=${last}`;
                audio.play().catch(() => { if (token === sequence) { message(t('sound.mixes.use-play', 'Use the audio play control to begin listening.')); } });
            }
            audio.onended = () => { if (next < row.frames) { playFrame(next); } };
            audio.onerror = () => { if (token === sequence) { message(t('sound.mixes.playback-unverified', 'Playback could not be verified. Refresh before retrying.')); } };
            card.append(button(t('sound.mixes.listen', 'Listen'), () => {
                const seconds = Number(start.value);
                if (!start.value.trim() || !Number.isFinite(seconds) || seconds < 0 || seconds >= duration) { message(t('sound.mixes.start-range', 'Choose a start within the mix.')); return; }
                playFrame(Math.floor(seconds * row.frame_rate));
            }), audio);
            const formatLabel = make('label', t('sound.mixes.format', 'Delivery format')), format = make('select');
            for (const name of ['mp3', 'wav', 'm4b']) {
                const option = make('option', profiles[name].available ? name.toUpperCase() : t('sound.mixes.format-unavailable', '{format} (unavailable)', {format: name.toUpperCase()}));
                option.value = name; option.disabled = !profiles[name].available; format.append(option);
            }
            format.value = ['mp3', 'wav', 'm4b'].find(name => profiles[name].available) || 'mp3'; formatLabel.append(format); card.append(formatLabel);
            const profile = make('p', profiles[format.value].summary); card.append(profile);
            card.append(make('p', t('sound.mixes.approval-note', 'Approval uses default output-quality checks and no loudness mastering. Changing delivery settings requires a new approval.')));
            const reviewLabel = make('label', t('safety.sound.mixes.review-approve', 'I reviewed the full mixed candidate and approve it with these settings.')), reviewed = make('input');
            reviewed.type = 'checkbox'; reviewed.checked = false; reviewLabel.append(reviewed); card.append(reviewLabel);
            const metadata = make('div'); metadata.style.display = 'none'; metadata.className = 'border rounded p-2 my-2';
            const fields = {};
            for (const [key, label] of [['title', t('sound.mixes.field.title', 'Title')], ['author', t('sound.mixes.field.author', 'Author')], ['narrator', t('sound.mixes.field.narrator', 'Narrator')], ['year', t('sound.mixes.field.year', 'Year')], ['description', t('sound.mixes.field.description', 'Description')]]) {
                const wrapper = make('label', label), input = make(key === 'description' ? 'textarea' : 'input');
                wrapper.className = 'd-block my-1'; input.className = 'form-control form-control-sm';
                if (key === 'description') { input.rows = 3; } else { input.type = 'text'; }
                input.maxLength = 20000; input.value = key === 'title' ? 'Audiobook' : '';
                input.setAttribute('data-m4b-field', key); input.oninput = () => { reviewed.checked = false; };
                fields[key] = input; wrapper.append(input); metadata.append(wrapper);
            }
            const chaptersLabel = make('label', t('sound.mixes.per-chunk', 'Make each dialogue chunk a chapter')), perChunk = make('input');
            perChunk.type = 'checkbox'; perChunk.checked = false; perChunk.onchange = () => { reviewed.checked = false; };
            perChunk.setAttribute('data-m4b-field', 'per_chunk_chapters'); chaptersLabel.append(perChunk); metadata.append(chaptersLabel);
            metadata.append(make('p', t('sound.mixes.chapter-note', 'Chapter boundaries use the approved mix timeline. These entered tags are part of this approval.')));
            const cover = createSoundMixCoverControls(() => { reviewed.checked = false; }, () => token === sequence && !busy);
            metadata.append(cover.element);
            card.append(metadata);
            format.onchange = () => {
                profile.textContent = profiles[format.value].summary; reviewed.checked = false;
                metadata.style.display = format.value === 'm4b' ? '' : 'none';
            };
            card.append(button(t('safety.sound.mixes.record-approval', 'Record full-mix approval'), () => {
                if (!profiles[format.value]?.available) { message(t('sound.mixes.format-required', 'Choose an available delivery format before approval.')); return; }
                if (!reviewed.checked) { message(t('safety.sound.mixes.review-required', 'Review the full mix and check the confirmation before approval.')); return; }
                const delivery = {format: format.value, export_quality: null, mastering: null};
                if (format.value === 'm4b') {
                    delivery.m4b = Object.fromEntries(Object.entries(fields).map(([key, input]) => [key, input.value]));
                    delivery.m4b.per_chunk_chapters = perChunk.checked;
                    try { Object.assign(delivery.m4b, cover.getSelection()); }
                    catch (error) { message(describeApiError(error)); return; }
                }
                return action(() => json(`/api/sound_design/candidates/${row.stage}/approve`, {
                    candidate_revision: row.candidate_revision, expected_approval: row.approval_revision || null,
                    expected_encoding: profiles[format.value].revision,
                    full_mix_reviewed: true, delivery}));
            }));
        }
        card.append(button(t('safety.sound.mixes.discard', 'Discard saved mix'), () => {
            if (!confirm(formatUiSafetyText('safety.sound.mixes.discard-confirm', 'Permanently discard this saved mix and its approval? Original dialogue takes and imported sounds are kept.'))) { return; }
            return action(() => json(`/api/sound_design/candidates/${row.stage}/discard?recovery_revision=${row.recovery_revision}`, {}));
        }));
        box().append(card);
    }
    function invalidate() {
        sequence += 1; context = null; profiles = null;
        stopAudio(); box().replaceChildren();
        message(t('safety.sound.mixes.invalidated', 'Book or cue history changed. Refresh saved mixes and verify the full mix before delivery.'));
    }
    return {refresh, invalidate};
})();
