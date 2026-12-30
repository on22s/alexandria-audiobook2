        // --- Voices Tab ---
        const AVAILABLE_VOICES = ["Aiden", "Dylan", "Eric", "Ono_anna", "Ryan", "Serena", "Sohee", "Uncle_fu", "Vivian"];
        let _voiceSaveSnapshot = null;

        function getVoiceCandidateMarkup(candidates, activeCandidate) {
            if (candidates && !Array.isArray(candidates) && (typeof candidates !== 'object' || Object.keys(candidates).length > 0)) {
                return `<div class="small text-warning mt-2" role="status">${escapeHtml(t('voice.candidate.damaged', 'Saved voices on this card are damaged. Restore voice_config.json from a backup before editing this character.'))}</div>`;
            }
            const valid = Array.isArray(candidates) ? candidates.filter(candidate => !!candidate && typeof candidate === 'object' && !Array.isArray(candidate)) : [];
            return valid.length ? `<div class="small mt-2"><strong>${t('voice.candidate.saved-title', 'Saved candidates')}</strong>${getCandidatesNewestFirst(valid).map(candidate => `<div class="d-flex align-items-center gap-1 mt-1"><span class="text-truncate" title="${escapeHtml(candidate.candidate_id || '')}">${escapeHtml(getCandidateLabel(candidate))}${candidate.rank ? ` · #${candidate.rank}` : ''}${candidate.type === 'clone' && candidate.ref_text ? ` · “${escapeHtml(String(candidate.ref_text).slice(0, 40))}${String(candidate.ref_text).length > 40 ? '…' : ''}”` : ''}</span>${getCandidateAudioUrl(candidate) ? `<button class="btn btn-sm btn-outline-primary py-0 candidate-play" type="button" data-label="${escapeHtml(getCandidateLabel(candidate))}" aria-label="${escapeHtml(t('voice.candidate.play-aria', 'Play candidate {candidate}', {candidate: getCandidateLabel(candidate)}))}" onclick="toggleCandidatePlayback(this, ${getInlineStringArgument(candidate.candidate_id || '')})"><i class="fas fa-play"></i></button>` : ''}<button class="btn btn-sm ${candidate.favorite ? 'btn-warning' : 'btn-outline-warning'} py-0" type="button" data-voice-focus-key="${escapeHtml('candidate-favorite:' + (candidate.candidate_id || ''))}" aria-label="${escapeHtml(candidate.favorite ? t('voice.candidate.unfavourite-aria', 'Unfavourite candidate {candidate}', {candidate: candidate.candidate_id || ''}) : t('voice.candidate.favourite-aria', 'Favourite candidate {candidate}', {candidate: candidate.candidate_id || ''}))}" onclick="favoriteVoiceCandidate(this, ${getInlineStringArgument(candidate.candidate_id || '')}, ${candidate.favorite ? 'false' : 'true'})">★</button>${candidate.candidate_id && candidate.candidate_id === activeCandidate ? `<button class="btn btn-sm btn-success py-0" type="button" disabled aria-label="${escapeHtml(t('voice.candidate.in-use-aria', 'Candidate {candidate} is in use', {candidate: candidate.candidate_id}))}">${t('voice.candidate.in-use', 'In use')}</button>` : `<button class="btn btn-sm btn-outline-success py-0" type="button" aria-label="${escapeHtml(t('voice.candidate.use-aria', 'Use candidate {candidate}', {candidate: candidate.candidate_id || ''}))}" onclick="selectVoiceCandidate(this, ${getInlineStringArgument(candidate.candidate_id || '')})">${t('voice.candidate.use', 'Use')}</button>`}<button class="btn btn-sm btn-outline-danger py-0" type="button" aria-label="${escapeHtml(t('voice.candidate.delete-aria', 'Delete candidate {candidate}', {candidate: candidate.candidate_id || ''}))}" onclick="deleteVoiceCandidate(this, ${getInlineStringArgument(candidate.candidate_id || '')})">×</button></div>`).join('')}</div>` : '';
        }

        // Newest first (#1300). Candidates are stored in saving order, so the list
        // is reversed - except that a run of ranked suggestions (auto-suggest
        // saves #1..#n together) keeps its rank order; a rank that does not grow
        // starts a new run, so two suggestion batches never merge.
        function getCandidatesNewestFirst(candidates) {
            const runs = [];
            for (const candidate of candidates) {
                const run = runs[runs.length - 1];
                const previous = run ? run[run.length - 1] : null;
                if (candidate.rank && previous && previous.rank && candidate.rank > previous.rank) {
                    run.push(candidate);
                } else {
                    runs.push([candidate]);
                }
            }
            return runs.reverse().flat();
        }

        // #1298: a saved candidate reads as when it was saved, biggest unit first
        // (design-YYYYMMDD-HHMMSS, local time). Its id stays the identity and
        // shows on hover; a candidate saved before times were kept shows its id.
        function getCandidateLabel(candidate) {
            const id = candidate.candidate_id || '';
            const saved = candidate.saved_at ? new Date(candidate.saved_at) : null;
            if (!saved || Number.isNaN(saved.getTime())) {
                return id;
            }
            const two = number => String(number).padStart(2, '0');
            const prefix = id.includes('-') ? id.slice(0, id.indexOf('-')) : 'design';
            return `${prefix}-${saved.getFullYear()}${two(saved.getMonth() + 1)}${two(saved.getDate())}`
                + `-${two(saved.getHours())}${two(saved.getMinutes())}${two(saved.getSeconds())}`;
        }

        // #1299: what a saved candidate sounds like - its reference audio, or a
        // LoRA adapter's preview. null when there is nothing to play.
        function getCandidateAudioUrl(candidate) {
            if (candidate.ref_audio) {
                return getLocalAudioUrl(String(candidate.ref_audio), Date.now());
            }
            const adapterId = candidate.adapter_id || candidate.candidate_id;
            const model = (candidate.type === 'lora' || candidate.type === 'builtin_lora') ? getLoraModelsById().get(adapterId) : null;
            return model && model.preview_audio_url ? model.preview_audio_url : null;
        }

        function getLibraryVoiceReference(refAudio) {
            const path = String(refAudio || '').replace(/\\/g, '/').replace(/^(?:\.\/)+/, '');
            for (const [type, directory, voices] of [
                ['clone', 'clone_voices', window._cloneVoicesCache || []],
                ['design', 'designed_voices', window._designedVoicesCache || []],
            ]) {
                const voice = voices.find(v => path === `${directory}/${v.filename}`);
                if (voice) { return {type, id: voice.id}; }
            }
            return null;
        }

        // One look for every Voices-tab preview button: Stop and the solid
        // colour while playing, Play and the outline colour otherwise.
        window.setVoicePreviewButton = function setVoicePreviewButton(button, playing, label, colour) {
            button.innerHTML = playing ? '<i class="fas fa-stop"></i>' : '<i class="fas fa-play"></i>';
            button.setAttribute('aria-label', label);
            button.classList.toggle('btn-' + colour, playing);
            button.classList.toggle('btn-outline-' + colour, !playing);
        };

        function setCandidatePlayButton(button, playing) {
            window.setVoicePreviewButton(button, playing, playing
                ? t('voice.candidate.stop-aria', 'Stop candidate {candidate}', {candidate: button.dataset.label})
                : t('voice.candidate.play-aria', 'Play candidate {candidate}', {candidate: button.dataset.label}), 'primary');
        }

        // One voice preview plays at a time on the Voices tab: a saved
        // candidate or a voice card's reference recording (#1933). Pressing the
        // playing button stops it, pressing another stops it and starts that
        // one, and the end of the audio turns the button back to Play.
        // getUrl runs after any stop; render(button, playing) draws the button.
        window.toggleVoicePreviewPlayback = async function toggleVoicePreviewPlayback(button, getUrl, render, failureMessage) {
            const current = window._voicePreviewPlayback;
            if (current) {
                stopVoicePreviewPlayback(current);
                if (current.button === button) {
                    return;
                }
            }
            const url = getUrl();
            if (!url) {
                return;
            }
            const audio = new Audio(url);
            const playback = {audio, button, render, stopped: false};
            window._voicePreviewPlayback = playback;
            render(button, true);
            const finish = () => {
                if (window._voicePreviewPlayback === playback) {
                    window._voicePreviewPlayback = null;
                    render(button, false);
                }
            };
            audio.addEventListener('ended', finish);
            try {
                await audio.play();
            } catch (error) {
                finish();
                // Stop pressed before the audio started aborts play(); that is
                // the user's choice, not a failure to report.
                if (!playback.stopped) {
                    showToast(failureMessage, 'warning');
                }
            }
        };

        function stopVoicePreviewPlayback(playback) {
            playback.stopped = true;
            playback.audio.pause();
            playback.render(playback.button, false);
            window._voicePreviewPlayback = null;
        }

        // A redrawn voice list or a cleared reference removes or hides the
        // playing button; stop its audio rather than leave it with no Stop.
        window.stopOrphanedVoicePreview = function stopOrphanedVoicePreview() {
            const current = window._voicePreviewPlayback;
            if (current && (!current.button.isConnected || current.button.style.display === 'none')) {
                stopVoicePreviewPlayback(current);
            }
        };

        window.toggleCandidatePlayback = function toggleCandidatePlayback(button, candidateId) {
            return window.toggleVoicePreviewPlayback(button, () => {
                const card = button.closest('.voice-card');
                const candidate = (getVoiceCardMetadata(card).candidates || [])
                    .find(item => item && item.candidate_id === candidateId);
                const url = candidate ? getCandidateAudioUrl(candidate) : null;
                if (!url) {
                    showToast(t('voice.candidate.no-audio', 'This candidate has no audio to play.'), 'warning');
                }
                return url;
            }, setCandidatePlayButton,
            t('voice.candidate.play-failed', 'Could not play this candidate. Check that Alexandria is running, then try Play again.'));
        };

        // Gender/age per line (#653): one tag per character - the most common
        // values, "ageless" when marked, and any big change in order (a time
        // skip, a gender change). Model text, so every value is escaped.
        function getTraitBadgeHtml(traits) {
            if (!traits) { return ''; }
            const label = (state) => [state.gender, state.age_group]
                .filter(value => value && value !== 'unknown').map(value => value.replace('_', ' ')).join(' · ');
            const states = (traits.states || []).map(label).filter(text => text);
            const text = states.length ? states.join(' → ') : label(traits);
            if (!text && !traits.ageless) { return ''; }
            const shown = [text, traits.ageless ? t('voice.trait.ageless', 'ageless') : ''].filter(part => part).join(' · ');
            return `<span class="badge bg-light text-dark border ms-2" title="${escapeHtml(t('voice.trait.title', 'Model-inferred from {lines} script lines; review against the source', {lines: Number(traits.lines) || 0}))}">${escapeHtml(t('voice.trait.label', 'Script estimate: {traits}', {traits: shown}))}</span>`;
        }


        function getVoiceCardMetadata(card) {
            const base = window._voicesByName?.[card.dataset.voice]?.config || {};
            return card.dataset.version ? (base.versions?.[card.dataset.version] || {}) : base;
        }

        function getVoiceCardKey(card) {
            return card.dataset.voice + (card.dataset.version ? '::' + card.dataset.version : '');
        }

        function getVoiceCardDescription(card) {
            const type = card.querySelector('.voice-type:checked')?.value || 'design';
            const field = type === 'design' ? '.design-description' : type === 'clone' ? '.persona-description' : null;
            return (field ? card.querySelector(field)?.value : null) ?? getVoiceCardMetadata(card).description ?? '';
        }

        // The one check before any state-card request: pending saves are
        // flushed, and the book and card are still the ones the user acted on
        // (the token is read when the action starts). Never a silent return.
        async function ensureStateCardCurrent(card, token = _voiceCardsBookToken) {
            await flushVoiceSaves();
            if (!token || token !== _voiceSaveSnapshot?.book_token || card?.isConnected === false) {
                throw new Error('The book or state card changed. Reload Voices before trying again.');
            }
            return token;
        }

        async function sendVoiceTarget(method, control, path, payload = {}) {
            const card = control.closest('.voice-card');
            if (!card?.dataset.version) { return method === 'del' ? API.del(path) : API.post(path, payload); }
            const token = await ensureStateCardCurrent(card);
            if (method === 'del') {
                return API.del(`${path}?version_id=${encodeURIComponent(card.dataset.version)}&book_token=${encodeURIComponent(token)}`);
            }
            return API.post(path, {...payload, version_id: card.dataset.version, book_token: token});
        }

        async function postVoiceTarget(control, path, payload = {}) { return sendVoiceTarget('post', control, path, payload); }

        async function deleteVoiceTarget(control, path) { return sendVoiceTarget('del', control, path); }

        // Stale or pending state cards keep only the controls marked
        // data-stale-allowed (generate / recover); a marker, not handler names.
        function disableStaleCardControls(markup) {
            return markup.replace(/<(input|select|textarea|button)\b([^>]*)>/g, (tag, kind, attributes) =>
                (/\sdata-stale-allowed(\s|=|$)/.test(attributes) ? tag : `<${kind}${attributes} disabled>`));
        }

        function getStateVoiceCardsMarkup(voices, bookId = window._voiceRosterBookToken || '') {
            let index = 0;
            return voices.map(voice => {
                const base = createVoiceCard(voice, index++, bookId);
                if (!voice.persona_states?.length) { return base; }
                const states = voice.persona_states.map(state => {
                    const config = voice.config?.versions?.[state.version_id] || {};
                    const label = t('voice.state.card-label', '{name} ({gender} · {age}) — state {number}', {name: voice.name, gender: state.gender, age: state.age_group.replaceAll('_', ' '), number: state.state_number});
                    const stale = state.current !== true;   // the server's rule (#1040 review C37)
                    const markup = createVoiceCard({...voice, version_id: state.version_id, display_name: label,
                        config, state_stale: stale, state_line_count: state.line_count, traits: null, persona_states: voice.persona_states}, index++, bookId);
                    // Generate the persona first; pending/stale forms cannot publish invented versions.
                    return stale ? disableStaleCardControls(markup) : markup;
                }).join('');
                return `<div class="voice-character-group" data-voice="${escapeHtml(voice.name)}"><details class="mb-3 voice-base-details"><summary>${escapeHtml(t('voice.state.base-summary', '{name}: base voice and manual versions', {name: voice.name}))}</summary>${base}</details>${states}</div>`;
            }).join('');
        }


        function setVoiceReviewVisibility(shown, persist = true) {
            document.getElementById('voices-tab')?.classList.toggle('voice-reviews-hidden', !shown);
            const toggle = document.getElementById('voices-show-reviews');
            if (toggle) { toggle.checked = shown; }
            if (persist) {
                try { localStorage.setItem('alex-voice-reviews-shown', String(shown)); } catch (error) {}
            }
        }

        function restoreVoiceReviewVisibility() {
            let shown = true;
            try { shown = localStorage.getItem('alex-voice-reviews-shown') !== 'false'; } catch (error) {}
            setVoiceReviewVisibility(shown, false);
        }

        function getVoiceReviewButtonsMarkup(config) {
            const actions = [
                ['approved', uiMessageMarkup('voice.card.approve-persona', 'Approve persona'), uiMessageMarkup('voice.card.approve-voice', 'Approve voice'), uiMessageMarkup('voice.card.persona-approved', 'Persona approved'), uiMessageMarkup('voice.card.voice-approved', 'Voice approved')],
                ['reviewed', uiMessageMarkup('voice.card.review-persona', 'Review persona'), uiMessageMarkup('voice.card.review-voice', 'Review voice'), uiMessageMarkup('voice.card.persona-reviewed', 'Persona reviewed'), uiMessageMarkup('voice.card.voice-reviewed', 'Voice reviewed')],
                ['rejected', uiMessageMarkup('voice.card.reject-persona', 'Reject persona'), uiMessageMarkup('voice.card.reject-voice', 'Reject voice'), uiMessageMarkup('voice.card.persona-rejected', 'Persona rejected'), uiMessageMarkup('voice.card.voice-rejected', 'Voice rejected')],
            ];
            return actions.map(([status, personaLabel, voiceLabel, personaState, voiceState]) =>
                ['persona', 'voice'].map((side, index) => {
                    const pressed = config[`${side}_status`] === status;
                    const label = pressed ? [personaState, voiceState][index] : [personaLabel, voiceLabel][index];
                    return `<button class="btn btn-sm voice-review-button" type="button" data-review-status="${status}" data-review-side="${side}" aria-pressed="${pressed}" onclick="setVoiceApproval(this, '${side}_status', '${status}')">${label}</button>`;
                }).join('')
            ).join('');
        }

        function getVoiceReviewStatusLabel(status) {
            if (status === 'unreviewed') { return t('voice.card.review-unreviewed', 'unreviewed'); }
            if (status === 'unassigned') { return t('voice.card.review-unassigned', 'unassigned'); }
            if (status === 'assigned') { return t('voice.review.assigned', 'assigned'); }
            if (status === 'generated') { return t('voice.review.generated', 'generated'); }
            if (status === 'reviewed') { return t('voice.review.reviewed', 'reviewed'); }
            if (status === 'approved') { return t('voice.review.approved', 'approved'); }
            if (status === 'rejected') { return t('voice.review.rejected', 'rejected'); }
            return t('voice.review.unknown', 'Unknown status');
        }

        function getVoiceReviewText(persona, voice) {
            return t('voice.card.review-line', 'Persona review: {persona} \u00b7 Voice review: {voice}', {
                persona: getVoiceReviewStatusLabel(persona), voice: getVoiceReviewStatusLabel(voice)});
        }

        function getVoiceReviewSupportText(persona, voice) {
            return t('voice.review.saved-values', 'Saved status values: persona={persona}; voice={voice}', {persona, voice});
        }

        function getVoiceLineCountText(count, state) {
            const one = pluralForm(count) === 'one';
            if (state) {
                return {
                    text: one ? t('voice.card.state-lines-one', '{count} line in this state', {count}) : t('voice.card.state-lines', '{count} lines in this state', {count}),
                    title: one ? t('voice.card.state-lines-title-one', '{count} line spoken in this state', {count}) : t('voice.card.state-lines-title', '{count} lines spoken in this state', {count}),
                };
            }
            return {
                text: one ? t('voice.card.lines-one', '{count} line', {count}) : t('voice.card.lines', '{count} lines', {count}),
                title: one ? t('voice.card.lines-title-one', '{count} line in this book', {count}) : t('voice.card.lines-title', '{count} lines in this book', {count}),
            };
        }

        function getVoiceLineCountMarkup(count, state = false) {
            const message = getVoiceLineCountText(count, state);
            return `<span class="badge bg-secondary ms-2 voice-line-count" data-line-count="${count}" data-state-count="${state}" title="${escapeHtml(message.title)}">${escapeHtml(message.text)}</span>`;
        }

        function renderVoiceLocaleChrome() {
            for (const node of document.querySelectorAll('.chunk-status-label')) {
                node.textContent = chunkStatusLabel(node.getAttribute('data-status'));
            }
            for (const node of document.querySelectorAll('.voice-state-needs-generation')) {
                node.textContent = t('voice.card.state-needs-generation', 'State persona needs generation for the current script.');
            }
            for (const node of document.querySelectorAll('.voice-review-actions')) {
                const persona = node.getAttribute('data-persona-status');
                const voice = node.getAttribute('data-voice-status');
                node.setAttribute('aria-label', t('voice.card.approval-group', 'Approval status'));
                node.setAttribute('aria-description', getVoiceReviewText(persona, voice));
                node.title = getVoiceReviewSupportText(persona, voice);
            }
            for (const node of document.querySelectorAll('.voice-line-count')) {
                const message = getVoiceLineCountText(Number(node.getAttribute('data-line-count')), node.getAttribute('data-state-count') === 'true');
                node.textContent = message.text;
                node.title = message.title;
            }
            for (const node of document.querySelectorAll('.voice-seed-proposal')) {
                node.textContent = t('voice.seed.proposal', '{name}: proposed seed {seed}', {name: node.getAttribute('data-name'), seed: node.getAttribute('data-seed')});
            }
        }

        function getVoiceSectionStorageKey(bookId) {
            return 'alex-voice-sections:' + encodeURIComponent(bookId);
        }

        const VOICE_SECTION_LIMITS = {books: 20, sections: 1000};

        function getVoiceSectionId(speaker, version) {
            return JSON.stringify([speaker, version || '', 'persona-review']);
        }

        function ensureVoiceSectionState(bookId) {
            if (!bookId) { return {sections: {}, updatedAt: 0}; }
            if (!window._voiceSectionStates) { window._voiceSectionStates = new Map(); }
            let state = window._voiceSectionStates.get(bookId);
            if (!state) {
                state = {sections: {}, updatedAt: 0};
                try { const stored = JSON.parse(window.localStorage.getItem(getVoiceSectionStorageKey(bookId)));
                    if (stored?.sections && typeof stored.sections === 'object' && !Array.isArray(stored.sections)) {
                        state.sections = Object.fromEntries(Object.entries(stored.sections)
                            .filter(([, open]) => typeof open === 'boolean').slice(-VOICE_SECTION_LIMITS.sections));
                    }
                } catch (error) { console.warn?.('Could not read voice section state.', error); }
            }
            window._voiceSectionStates.delete(bookId);
            window._voiceSectionStates.set(bookId, state);
            while (window._voiceSectionStates.size > VOICE_SECTION_LIMITS.books) {
                window._voiceSectionStates.delete(window._voiceSectionStates.keys().next().value);
            }
            return state;
        }

        function isVoiceSectionOpen(bookId, speaker, version) {
            return window._voiceSectionStates?.get(bookId)?.sections[getVoiceSectionId(speaker, version)] ?? true;
        }

        function saveVoiceSectionStates(bookId, sections) {
            if (!bookId) { return; }
            const state = ensureVoiceSectionState(bookId);
            state.sections = Object.fromEntries(Object.entries(sections)
                .filter(([, open]) => typeof open === 'boolean').slice(-VOICE_SECTION_LIMITS.sections));
            state.updatedAt = Date.now();
            let keys = [];
            let migrated = false;
            try { keys = Array.from({length: window.localStorage.length}, (_, index) => window.localStorage.key(index)); migrated = window.localStorage.getItem('alex-voice-sections-migrated') === 'true';
            } catch (error) { console.warn?.('Could not persist voice section state.', error); return; }
            if (!migrated) {
                for (const key of keys) {
                    if (!key?.startsWith('alex-voice-section-collapsed-')) { continue; }
                    try { window.localStorage.removeItem(key); } catch (error) { console.warn?.('Could not persist voice section state.', error); return; }
                }
                try { window.localStorage.setItem('alex-voice-sections-migrated', 'true'); } catch (error) { console.warn?.('Could not persist voice section state.', error); return; }
            }
            const currentKey = getVoiceSectionStorageKey(bookId);
            const books = [];
            for (const key of keys) {
                if (!key?.startsWith('alex-voice-sections:') || key === currentKey) { continue; }
                let updatedAt = 0;
                try { updatedAt = Number(JSON.parse(window.localStorage.getItem(key))?.updatedAt) || 0; } catch (error) { }
                books.push({key, updatedAt});
            }
            books.sort((left, right) => right.updatedAt - left.updatedAt);
            for (const book of books.slice(VOICE_SECTION_LIMITS.books - 1)) {
                try { window.localStorage.removeItem(book.key); } catch (error) { console.warn?.('Could not persist voice section state.', error); return; }
            }
            try { window.localStorage.setItem(currentKey, JSON.stringify(state)); } catch (error) { console.warn?.('Could not persist voice section state.', error); }
        }

        function pruneVoiceSectionStates(bookId, voices) {
            const live = new Set();
            for (const voice of voices) {
                live.add(getVoiceSectionId(voice.name, voice.version_id));
                for (const state of voice.persona_states || []) { live.add(getVoiceSectionId(voice.name, state.version_id)); }
            }
            const state = ensureVoiceSectionState(bookId);
            saveVoiceSectionStates(bookId, Object.fromEntries(Object.entries(state.sections).filter(([key]) => live.has(key))));
        }

        function saveVoiceSectionState(details) {
            if (!details.isConnected) { return; }
            const card = details.closest('.voice-card');
            details.querySelector('summary').setAttribute('aria-expanded', String(details.open));
            const bookId = card?.dataset.voiceSectionBook;
            if (!bookId) { return; }
            const state = ensureVoiceSectionState(bookId);
            const key = getVoiceSectionId(card.dataset.voice, card.dataset.version);
            if ((state.sections[key] ?? true) === details.open) { return; }
            delete state.sections[key];
            state.sections[key] = details.open;
            saveVoiceSectionStates(bookId, state.sections);
        }

        function setVoiceSectionsOpen(open) {
            for (const details of document.querySelectorAll('#voices-list .voice-card-advanced')) {
                details.open = open;
                saveVoiceSectionState(details);
            }
        }

        function createVoiceCard(voice, index, bookId = window._voiceRosterBookToken || '') {
            const roster = ensureVoiceRosterCache();
            const config = voice.config || {};
            // Saved changes outlive the detected states when the script changes, and
            // this panel is the only place to clear them (#3413).
            const states = voice.traits?.states || [];
            const savedChanges = config.version_timeline ?? [];
            // A damaged value has nothing to count, but only this panel can clear it (#3950).
            const damagedChanges = !voice.version_id && (!Array.isArray(savedChanges) || window.hasDamagedVoiceTimelines?.(config));
            const changeCount = states.length > 1 ? states.length - 1
                : Math.max(Array.isArray(savedChanges) ? savedChanges.length : 0, damagedChanges ? 1 : 0);
            const label = voice.display_name || voice.name;
            const voiceType = (config.type === undefined || config.type === null || config.type === '') ? 'custom' : config.type;
            const unknownType = typeof voiceType !== 'string' ? JSON.stringify(voiceType)
                : /^(?:custom|builtin_lora|clone|lora|design|ensemble)$/.test(voiceType) ? null : voiceType;
            const reference = getLibraryVoiceReference(config.ref_audio);
            const customVoices = config.voice && !AVAILABLE_VOICES.includes(config.voice)
                ? [config.voice, ...AVAILABLE_VOICES] : AVAILABLE_VOICES;

            const ready = !!config.ready;
            ensureVoiceSectionState(bookId);
            const sectionOpen = isVoiceSectionOpen(bookId, voice.name, voice.version_id);
            return `
                <div class="card voice-card mb-3${ready ? ' border-success' : ''}" data-voice="${escapeHtml(voice.name)}" data-version="${escapeHtml(voice.version_id || '')}" data-voice-section-book="${escapeHtml(bookId)}" data-has-states="${voice.persona_states?.length ? '1' : '0'}" data-ready="${ready ? '1' : '0'}">
                    <div class="card-body">
                        <div class="row">
                            <div class="col-md-3">
                                <h5 class="card-title">${escapeHtml(label)} ${voice.reserved_role === 'system' ? `<span class="badge bg-secondary ms-2" title="${escapeHtml(getFieldHelpText(FIELD_HELP['tp-bracket-roles'], 'tp-bracket-roles'))}">${uiMessageMarkup('voice.card.system-role', 'System voice')}</span>` : ''}${getEffectiveVoiceAlias(config) ? `<span class="badge bg-info ms-2" title="${escapeHtml(t('voice.card.alias-of', 'Alias of {alias}', {alias: getEffectiveVoiceAlias(config)}))}">${escapeHtml(getEffectiveVoiceAlias(config))}</span>` : ''}${(!voice.version_id && window._lineCounts && window._lineCounts[voice.name] != null) ? getVoiceLineCountMarkup(window._lineCounts[voice.name]) : ''}${(voice.version_id && Number.isInteger(voice.state_line_count)) ? getVoiceLineCountMarkup(voice.state_line_count, true) : ''}${getTraitBadgeHtml(voice.traits)}</h5>
                                <div class="form-check form-switch small">
                                    <input class="form-check-input voice-ready" aria-label="${escapeHtml(t('voice.card.ready-aria', 'Ready for audio generation for {name}', {name: label}))}" type="checkbox" id="voice-ready-${index}" ${ready ? 'checked' : ''} onchange="onVoiceReadyChange(this)">
                                    <label class="form-check-label" for="voice-ready-${index}">${uiMessageMarkup('voice.card.ready', 'Ready')}</label>
                                </div>
                                <p class="small voice-next-step">${config.ready ? uiMessageMarkup('voices.essential.ready', 'Ready is explicitly selected. Review persona and voice approvals separately.') : uiMessageMarkup('voices.essential.next', 'Next: pick a voice, listen, then mark Ready.')}</p>
                                <details class="voice-card-advanced workflow-disclosure" ${sectionOpen ? 'open' : ''} ontoggle="saveVoiceSectionState(this)">
                                    <summary data-voice-focus-key="persona-review" aria-expanded="${sectionOpen}">${uiMessageMarkup('voices.card.advanced', 'Persona review, versions, design and aliases')}</summary>
                                <button class="btn btn-sm btn-outline-primary mt-1" type="button" data-stale-allowed aria-label="${escapeHtml(t('voice.card.regenerate-aria', 'Regenerate persona for {name}', {name: label}))}" onclick="regeneratePersona(this)"><i class="fas fa-rotate me-1"></i>${uiMessageMarkup('voice.card.regenerate', 'Regenerate persona')}</button>
                                <button class="btn btn-sm btn-outline-primary mt-1" type="button" aria-label="${escapeHtml(t('voice.card.age-version-aria', 'Generate age version for {name}', {name: label}))}" onclick="generateAgeVersion(this)" ${voice.version_id ? 'hidden' : ''}><i class="fas fa-person-circle-plus me-1"></i>${uiMessageMarkup('voice.card.age-version', 'Generate age version')}</button>
                                <div class="input-group input-group-sm mt-1">
                                    <select class="form-select design-line-select" aria-label="${escapeHtml(t('voice.card.design-line-aria', 'Line to design the voice of {name} from', {name: label}))}" onfocus="loadDesignLines(this)"><option value="" data-i18n="voice.card.design-line-empty" data-i18n-source="Design from one of their lines…">${t('voice.card.design-line-empty', 'Design from one of their lines…')}</option></select>
                                    <input type="number" class="form-control design-count" min="1" max="100" value="1" style="max-width: 4.5rem;" title="${escapeHtml(t('voice.card.design-count-title', 'How many voices to design from the line; each is saved under Saved candidates'))}" aria-label="${escapeHtml(t('voice.card.design-count-aria', 'How many voices to design for {name}', {name: label}))}">
                                    <button class="btn btn-outline-primary" type="button" aria-label="${escapeHtml(t('voice.card.design-aria', 'Design the voice of {name} from the chosen line', {name: label}))}" onclick="designFromChosenLine(this)">${uiMessageMarkup('voice.card.design', 'Design')}</button>
                                </div>
                                ${voice.version_id ? `<button class="btn btn-sm btn-outline-secondary mt-1" type="button" data-stale-allowed aria-label="${escapeHtml(t('voice.card.recover-aria', 'Recover persona for {name}', {name: label}))}" onclick="openStatePersonaRecovery(this)">${uiMessageMarkup('voice.card.recover', 'Recover persona')}</button>` : ''}
                                ${voice.version_id ? `<button class="btn btn-sm btn-outline-danger mt-1" type="button"${config.persona_state ? ' data-stale-allowed' : ''} aria-label="${escapeHtml(t('voice.card.remove-state-aria', 'Remove saved state persona for {name}', {name: label}))}" onclick="removeStatePersona(this)">${uiMessageMarkup('voice.card.remove-state', 'Remove saved state persona')}</button>` : ''}
                                ${voice.version_id && voice.state_stale ? `<div class="small text-muted voice-state-needs-generation">${uiMessageMarkup('voice.card.state-needs-generation', 'State persona needs generation for the current script.')}</div>` : ''}
                                ${config.persona_voice_audit ? `<div class="small text-muted" title="${escapeHtml(config.persona_voice_audit.suggestion_reason || '')}">${uiMessageMarkup('voice.card.audit', 'Persona-to-voice audit: {adapter} · {persona}', {adapter: config.persona_voice_audit.voice_adapter_id || t('voice.card.audit-manual', 'manual'), persona: config.persona_voice_audit.persona_ref || t('voice.card.audit-inline', 'inline persona')})} <button class="btn btn-sm btn-link p-0" type="button" aria-label="${escapeHtml(t('voice.card.audit-edit-aria', 'Edit persona-to-voice audit for {name}', {name: label}))}" onclick="editPersonaVoiceAudit(this)">${uiMessageMarkup('voice.card.audit-edit', 'Edit')}</button></div>` : ''}
                                <div class="voice-review-actions mt-1 mb-2" data-persona-status="${escapeHtml(config.persona_status || 'unreviewed')}" data-voice-status="${escapeHtml(config.voice_status || 'unassigned')}" role="group" aria-label="${escapeHtml(t('voice.card.approval-group', 'Approval status'))}" aria-describedby="voice-approval-help" aria-description="${escapeHtml(getVoiceReviewText(config.persona_status || 'unreviewed', config.voice_status || 'unassigned'))}" title="${escapeHtml(getVoiceReviewSupportText(config.persona_status || 'unreviewed', config.voice_status || 'unassigned'))}">${getVoiceReviewButtonsMarkup(config)}</div>
                                <div class="input-group input-group-sm mt-2" ${voice.version_id ? 'hidden' : ''}>
                                    <select class="form-select voice-version-select" aria-label="${escapeHtml(t('voice.card.version-aria', 'Voice version for {name}', {name: label}))}" onchange="selectVoiceVersion(this)">
                                        <option value="" disabled data-i18n="voice.card.version-empty" data-i18n-source="Choose a saved version">${t('voice.card.version-empty', 'Choose a saved version')}</option>
                                        ${Object.entries(config.versions || {}).map(([id, version]) => `<option value="${escapeHtml(id)}" ${config.active_version === id ? 'selected' : ''}>${escapeHtml(id)}${version.age_group ? ` · ${escapeHtml(version.age_group)}` : ''}</option>`).join('')}
                                    </select>
                                    <button class="btn btn-outline-secondary" type="button" aria-label="${escapeHtml(t('voice.card.add-version-aria', 'Add voice version for {name}', {name: label}))}" onclick="addVoiceVersion(this)">${uiMessageMarkup('voice.card.add-version', 'Version')}</button>
                                </div>
                                <div class="form-text" ${voice.version_id ? 'hidden' : ''}>${uiMessageMarkup('voice.card.version-help', 'Selecting a saved version replaces the current voice settings. Save the current settings as a version first if you want to return to them later.')}</div>
                                ${changeCount ? `<div class="voice-states mt-1"><button class="btn btn-sm btn-outline-primary" type="button" aria-label="${escapeHtml(t('voice.card.voice-changes-aria', 'Load voice changes for {name}', {name: label}))}" onclick="openVoiceStates(this)"><i class="fas fa-user-clock me-1"></i>${escapeHtml(changeCount === 1 ? t('voice.card.voice-changes.one', 'Voice changes ({count} change)', {count: 1}) : t('voice.card.voice-changes.many', 'Voice changes ({count} changes)', {count: changeCount}))}</button><div class="form-text">${uiMessageMarkup('voice.card.voice-changes-help', 'Review which voice is used before and after each change.')}</div><div class="voice-state-rows"></div></div>` : ''}
                                <button class="btn btn-sm btn-outline-secondary mt-1" type="button" aria-label="${escapeHtml(t('voice.card.more-candidates-aria', 'Generate more voice candidates for {name}', {name: label}))}" onclick="suggestMoreVoices(this)"><i class="fas fa-wand-magic-sparkles me-1"></i>${uiMessageMarkup('voice.card.more-candidates', 'Generate more candidates')}</button>
                                <div class="saved-voice-candidates">${getVoiceCandidateMarkup(config.candidates, config.active_candidate)}</div>
                                ${voice.version_id ? `<label class="form-label small mt-1">${uiMessageMarkup('voice.card.state-seed', 'State seed')}<input class="form-control form-control-sm voice-seed" type="number" min="-1" max="4294967295" aria-label="${escapeHtml(t('voice.card.seed-aria', 'Seed for {name}', {name: label}))}" value="${escapeHtml(String(config.seed ?? '-1'))}"></label>` : ''}
                                <div class="form-text small text-muted mt-1">${uiMessageMarkup('voice.card.alias-label', 'Alias of:')}</div>
                                <select class="form-select form-select-sm alias-select mt-1" data-voice-roster="alias" data-roster-book="${escapeHtml(roster.book)}" ${voice.version_id ? 'disabled' : ''} aria-label="${escapeHtml(t('voice.card.alias-target-aria', 'Alias target for {name}', {name: label}))}">
                                    <option value="" data-i18n="voice.card.alias-none" data-i18n-source="-- None --">${t('voice.card.alias-none', '-- None --')}</option>
                                    ${renderInitialAliasOptions(voice)}
                                </select>
                                </details>
                            </div>
                            <div class="col-md-9">
                                <div class="mb-2">
                                    <div class="form-check form-check-inline">
                                        <input class="form-check-input voice-type" type="radio" name="type_${index}" value="custom" id="voice-type-${index}-custom" aria-label="${escapeHtml(t('voice.card.type.custom-aria', 'Custom voice for {name}', {name: label}))}" ${voiceType === 'custom' ? 'checked' : ''} onchange="toggleVoiceType(this)">
                                        <label class="form-check-label" for="voice-type-${index}-custom">${uiMessageMarkup('voice.card.type.custom', 'Custom voice')}</label>
                                    </div>
                                    <div class="form-check form-check-inline">
                                        <input class="form-check-input voice-type" type="radio" name="type_${index}" value="builtin_lora" id="voice-type-${index}-builtin_lora" aria-label="${escapeHtml(t('voice.card.type.builtin-lora-aria', 'Built-in LoRA voice for {name}', {name: label}))}" ${voiceType === 'builtin_lora' ? 'checked' : ''} onchange="toggleVoiceType(this)">
                                        <label class="form-check-label" for="voice-type-${index}-builtin_lora">${uiMessageMarkup('voice.card.type.builtin-lora', 'Built-in LoRA voice')}</label>
                                    </div>
                                    <div class="form-check form-check-inline">
                                        <input class="form-check-input voice-type" type="radio" name="type_${index}" value="clone" id="voice-type-${index}-clone" aria-label="${escapeHtml(t('voice.card.type.clone-aria', 'Clone voice for {name}', {name: label}))}" ${voiceType === 'clone' ? 'checked' : ''} onchange="toggleVoiceType(this)">
                                        <label class="form-check-label" for="voice-type-${index}-clone">${uiMessageMarkup('voice.card.type.clone', 'Clone voice')}</label>
                                    </div>
                                    <div class="form-check form-check-inline">
                                        <input class="form-check-input voice-type" type="radio" name="type_${index}" value="lora" id="voice-type-${index}-lora" aria-label="${escapeHtml(t('voice.card.type.lora-aria', 'LoRA voice for {name}', {name: label}))}" ${voiceType === 'lora' ? 'checked' : ''} onchange="toggleVoiceType(this)">
                                        <label class="form-check-label" for="voice-type-${index}-lora">${uiMessageMarkup('voice.card.type.lora', 'LoRA voice')}</label>
                                    </div>
                                    <div class="form-check form-check-inline">
                                        <input class="form-check-input voice-type" type="radio" name="type_${index}" value="design" id="voice-type-${index}-design" aria-label="${escapeHtml(t('voice.card.type.design-aria', 'Voice Design for {name}', {name: label}))}" ${voiceType === 'design' ? 'checked' : ''} onchange="toggleVoiceType(this)">
                                        <label class="form-check-label" for="voice-type-${index}-design">${uiMessageMarkup('voice.card.type.design', 'Voice Design')}</label>
                                    </div>
                                    <div class="form-check form-check-inline">
                                        <input class="form-check-input voice-type" type="radio" name="type_${index}" value="ensemble" id="voice-type-${index}-ensemble" aria-label="${escapeHtml(t('voice.card.type.ensemble-aria', 'Character ensemble for {name}', {name: label}))}" ${voiceType === 'ensemble' ? 'checked' : ''} onchange="toggleVoiceType(this)">
                                        <label class="form-check-label" for="voice-type-${index}-ensemble">${uiMessageMarkup('voice.card.type.ensemble', 'Character ensemble')}</label>
                                    </div>
                                </div>
                                <div class="small text-warning mb-2 voice-type-unknown" role="status" ${unknownType === null ? 'hidden' : ''}>${uiMessageMarkup('voice.card.type.unknown', 'Unknown voice type "{type}". The saved voice stays as it is until you choose a voice type here.', {type: unknownType ?? ''})}</div>

                                <!-- Custom Options -->
                                <div class="custom-opts" style="display: ${voiceType === 'custom' ? 'block' : 'none'}">
                                    <div class="row g-2">
                                        <div class="col-md-6">
                                            <select class="form-select voice-select" aria-label="${escapeHtml(t('voice.card.type.custom-aria', 'Custom voice for {name}', {name: label}))}">
                                                ${customVoices.map(v => `<option value="${escapeHtml(v)}" ${config.voice === v ? 'selected' : ''}>${escapeHtml(v)}</option>`).join('')}
                                            </select>
                                        </div>
                                        <div class="col-md-6">
                                            <input type="text" class="form-control character-style" aria-label="${escapeHtml(t('voice.card.custom-style-aria', 'Custom voice style for {name}', {name: label}))}" placeholder="${escapeHtml(t('voice.card.style-placeholder', 'Character style (e.g. refined aristocratic tone, heavy Scottish accent)'))}" value="${escapeHtml(config.character_style || config.default_style || '')}">
                                            ${renderStyleTimeline(voice.name, config)}
                                        </div>
                                    </div>
                                </div>

                                <!-- Built-in LoRA Options -->
                                <div class="builtin-lora-opts" style="display: ${voiceType === 'builtin_lora' ? 'block' : 'none'}">
                                    <div class="row g-2">
                                        <div class="col-md-6">
                                            <select class="form-select builtin-lora-select" aria-label="${escapeHtml(t('voice.card.type.builtin-lora-aria', 'Built-in LoRA voice for {name}', {name: label}))}">
                                                <option value="">${t('voice.card.builtin-empty', '-- Select built-in voice --')}</option>
                                                ${(() => {
                                                    const models = (window._loraModelsCache || []).filter(m => m.builtin);
                                                    const males = models.filter(m => m.gender === 'male');
                                                    const females = models.filter(m => m.gender === 'female');
                                                    const others = models.filter(m => m.gender !== 'male' && m.gender !== 'female');
                                                    const renderOption = m => `<option value="${escapeHtml(m.id)}" ${config.adapter_id === m.id ? 'selected' : ''} ${m.downloaded === false ? 'disabled' : ''}>${m.favorite ? '★ ' : ''}${escapeHtml(m.name)}${m.downloaded === false ? ' ' + escapeHtml(t('voice.card.not-downloaded', '(not downloaded)')) : ''} — ${escapeHtml(m.description || '')}</option>`;
                                                    let html = '';
                                                    if (males.length) {
                                                        html += '<optgroup label="' + escapeHtml(t('voice.card.builtin-male', 'Male')) + '">';
                                                        html += males.map(renderOption).join('');
                                                        html += '</optgroup>';
                                                    }
                                                    if (females.length) {
                                                        html += '<optgroup label="' + escapeHtml(t('voice.card.builtin-female', 'Female')) + '">';
                                                        html += females.map(renderOption).join('');
                                                        html += '</optgroup>';
                                                    }
                                                    if (others.length) {
                                                        html += '<optgroup label="' + escapeHtml(t('voice.card.builtin-other', 'Other')) + '">';
                                                        html += others.map(renderOption).join('');
                                                        html += '</optgroup>';
                                                    }
                                                    return html + getSavedAdapterOption(voiceType === 'builtin_lora' ? config.adapter_id : '', models);
                                                })()}
                                            </select>
                                        </div>
                                        <div class="col-md-6">
                                            <input type="text" class="form-control builtin-lora-style" aria-label="${escapeHtml(t('voice.card.builtin-style-aria', 'Built-in LoRA voice style for {name}', {name: label}))}" placeholder="Character style (e.g. refined aristocratic tone, heavy Scottish accent)" value="${escapeHtml(voiceType === 'builtin_lora' ? (config.character_style || '') : '')}">
                                        </div>
                                    </div>
                                    <small class="text-muted mt-1 d-block">${uiMessageMarkup('voice.card.builtin-download-hint', 'Grayed-out voices need to be downloaded first. Download them from the Training tab.')}</small>
                                </div>

                                <!-- Clone Options -->
                                <div class="clone-opts" style="display: ${voiceType === 'clone' ? 'block' : 'none'}">
                                    ${(typeof getTtsExternalCloneDeliveryMode === 'function' && getTtsExternalCloneDeliveryMode() === 'supported') ? '' : `<div class="form-text clone-delivery-note">${typeof getCloneDeliveryNoteMarkup === 'function' ? getCloneDeliveryNoteMarkup() : uiMessageMarkup('voice.card.clone-delivery-note', 'Clone voices ignore per-line delivery instructions.')}</div>`}
                                    <div class="row g-2 mb-2 align-items-center">
                                        <div class="col">
                                            <select class="form-select designed-voice-select" aria-label="${escapeHtml(t('voice.card.clone-reference-aria', 'Reference voice for {name}', {name: label}))}" onchange="onDesignedVoiceSelect(this)">
                                                <option value="">${t('voice.card.clone-empty', '-- Select voice or enter path manually --')}</option>
                                                ${(window._cloneVoicesCache || []).length ? `<optgroup label="${escapeHtml(t('voice.card.clone-uploaded-group', 'Uploaded Voices'))}">
                                                    ${(window._cloneVoicesCache || []).map(v => `<option value="clone:${escapeHtml(v.id)}" ${reference?.type === 'clone' && reference.id === v.id ? 'selected' : ''}>${escapeHtml(v.name)}</option>`).join('')}
                                                </optgroup>` : ''}
                                                ${(window._designedVoicesCache || []).length ? `<optgroup label="${escapeHtml(t('voice.card.clone-designed-group', 'Designed Voices'))}">
                                                    ${(window._designedVoicesCache || []).map(v => `<option value="design:${escapeHtml(v.id)}" ${reference?.type === 'design' && reference.id === v.id ? 'selected' : ''}>${escapeHtml(v.name)}</option>`).join('')}
                                                </optgroup>` : ''}
                                                <option value="__manual__" ${config.ref_audio && !reference ? 'selected' : ''}>${t('voice.card.clone-manual', 'Custom path...')}</option>
                                            </select>
                                        </div>
                                        <div class="col-auto">
                                            <button class="btn btn-sm btn-outline-primary" aria-label="${escapeHtml(t('voice.card.clone-upload-aria', 'Upload reference audio for {name}', {name: label}))}" onclick="uploadCloneVoice(this)" title="${escapeHtml(t('voice.card.clone-upload-title', 'Upload audio file'))}"><i class="fas fa-upload"></i> ${uiMessageMarkup('voice.card.clone-upload', 'Upload')}</button>
                                            <input type="file" class="clone-voice-file-input" aria-label="${escapeHtml(t('voice.card.clone-upload-aria', 'Upload reference audio for {name}', {name: label}))}" accept=".wav,.mp3,.flac,.ogg" style="display:none" onchange="handleCloneVoiceUpload(this)">
                                        </div>
                                    </div>
                                    <input type="text" class="form-control ref-text mb-2" aria-label="${escapeHtml(t('voice.card.clone-transcript-aria', 'Reference transcript for {name}', {name: label}))}" placeholder="${escapeHtml(t('voice.card.clone-transcript-placeholder', 'Reference Text'))}" value="${escapeHtml(config.ref_text || '')}">
                                    <label class="form-label small d-block w-100">${uiMessageMarkup('voice.card.clone-persona-label', 'Persona description')}<textarea class="form-control persona-description" aria-label="${escapeHtml(t('voice.card.clone-persona-aria', 'Persona description for {name}', {name: label}))}">${escapeHtml(config.description || '')}</textarea></label>
                                    <div class="input-group">
                                        <input type="text" class="form-control ref-audio" aria-label="${escapeHtml(t('voice.card.clone-path-aria', 'Reference audio path for {name}', {name: label}))}" placeholder="${escapeHtml(t('voice.card.clone-path-placeholder', 'Path to audio file'))}" value="${escapeHtml(config.ref_audio || '')}" ${reference ? 'readonly' : ''}>
                                        <button class="btn btn-sm btn-outline-secondary clone-play-btn" data-label="${escapeHtml(label)}" aria-label="${escapeHtml(t('voice.card.clone-play-aria', 'Play reference audio for {name}', {name: label}))}" onclick="playCloneVoice(this)" title="${escapeHtml(t('voice.card.clone-play-title', 'Play or stop reference audio'))}" style="display:${config.ref_audio ? 'inline-block' : 'none'}"><i class="fas fa-play"></i></button>
                                        <button class="btn btn-sm btn-outline-danger clone-delete-btn" aria-label="${escapeHtml(t('voice.card.clone-delete-aria', 'Delete uploaded reference voice for {name}', {name: label}))}" onclick="deleteCloneVoice(this)" title="${escapeHtml(t('voice.card.clone-delete-title', 'Delete uploaded voice'))}" style="display:${reference?.type === 'clone' ? 'inline-block' : 'none'}"><i class="fas fa-trash"></i></button>
                                    </div>
                                </div>

                                <!-- LoRA Options -->
                                <div class="lora-opts" style="display: ${voiceType === 'lora' ? 'block' : 'none'}">
                                    <div class="row g-2">
                                        <div class="col-md-6">
                                            <select class="form-select lora-adapter-select" aria-label="${escapeHtml(t('voice.card.lora-adapter-aria', 'Trained LoRA voice for {name}', {name: label}))}">
                                                <option value="">${t('voice.card.lora-adapter-empty', '-- Select trained adapter --')}</option>
                                                ${getSavedAdapterOption(voiceType === 'lora' ? config.adapter_id : '', window._loraModelsCache || [])}
                                                ${(window._loraModelsCache || []).map(m => `<option value="${escapeHtml(m.id)}" ${config.adapter_id === m.id ? 'selected' : ''}>${m.favorite ? '★ ' : ''}${escapeHtml(m.name)}</option>`).join('')}
                                            </select>
                                        </div>
                                        <div class="col-md-6">
                                            <input type="text" class="form-control lora-character-style" aria-label="${escapeHtml(t('voice.card.lora-style-aria', 'LoRA voice style for {name}', {name: label}))}" placeholder="${escapeHtml(t('voice.card.style-placeholder', 'Character style (e.g. refined aristocratic tone, heavy Scottish accent)'))}" value="${escapeHtml(voiceType === 'lora' ? (config.character_style || '') : '')}">
                                        </div>
                                    </div>
                                </div>

                                <div class="mb-2">
                                    <label class="form-label small" for="voice-presentation-${index}">${uiMessageMarkup('voice.card.presentation-label', 'Voice presentation (optional, user confirmed)')}</label>
                                    <input type="text" class="form-control form-control-sm voice-presentation" id="voice-presentation-${index}" maxlength="500" aria-label="${escapeHtml(t('voice.card.presentation-aria', 'Voice presentation for {name}', {name: label}))}" placeholder="${escapeHtml(t('voice.card.presentation-placeholder', 'e.g. lower, resonant female voice; soft, light male voice'))}" value="${escapeHtml(config.voice_presentation || '')}">
                                    <div class="form-text">${uiMessageMarkup('voice.card.presentation-help', 'Describe how this character should sound, separately from gender or appearance. Used by model-based voice suggestions; saving this hint does not change the assigned voice or rendered audio.')}</div>
                                </div>

                                <!-- Voice Design Options -->
                                <div class="design-opts" style="display: ${voiceType === 'design' ? 'block' : 'none'}">
                                    <input type="text" class="form-control design-description mb-1" aria-label="${escapeHtml(t('voice.card.design-description-aria', 'Base voice description for {name}', {name: label}))}" placeholder="${escapeHtml(t('voice.card.design-description-placeholder', 'Base voice description (e.g. Young strong soldier)'))}" value="${escapeHtml(config.description || '')}">
                                    <span class="text-muted small">${uiMessageMarkup('voice.card.design-instruct-note', 'Per-line instruct is appended to this description as delivery/emotion direction')}</span>
                                    <div class="mt-2">
                                        <button type="button" class="btn btn-sm btn-outline-primary" aria-label="${escapeHtml(t('voice.card.redesign-aria', 'Re-design voice for {name}', {name: label}))}" onclick="openVoiceDesignEditor(this)">
                                            <i class="fas fa-wand-magic-sparkles me-1"></i>${uiMessageMarkup('voice.card.redesign', 'Re-design Voice')}
                                        </button>
                                    </div>
                                </div>

                                <!-- Ensemble Options -->
                                <div class="ensemble-opts" style="display: ${voiceType === 'ensemble' ? 'block' : 'none'}">
                                    <div class="ensemble-members small">${ensembleMembersMarkup(voice.name, config.members)}</div>
                                    <span class="text-muted small">${uiMessageMarkup('voice.card.ensemble-help', 'Each character is voiced with whatever voice it already has, then mixed together. Clips are aligned to the longest, so this sounds like a chorus rather than exact unison.')}</span>
                                </div>
                            </div>
                        </div>
                    </div>
                </div>
            `;
        }

        // Suggest members for a compound name like "Petra and Subaru" or
        // "GOD/BUDDHA/OD LAGNA": keep the parts that are real characters.
        function suggestEnsembleMembers(name) {
            const names = window._voicesNames || [];
            const lower = new Map(names.map(n => [n.toLowerCase(), n]));
            return name.split(/\s+&\s+|\s+and\s+|\/|\s*\+\s*/i)
                .map(part => lower.get(part.trim().toLowerCase()))
                .filter(n => n && n !== name);
        }

        function ensembleMembersMarkup(name, members) {
            const names = (window._voicesNames || []).filter(n => n !== name);
            if (names.length === 0) {
                return `<div class="text-muted">${t('voice.ensemble.none', 'No other characters to combine.')}</div>`;
            }
            // Only prefill when nothing is saved yet — never override a choice.
            const selected = new Set(Array.isArray(members) ? members : suggestEnsembleMembers(name));
            return names.map(n => `
                <div class="form-check form-check-inline">
                    <input class="form-check-input ensemble-member" aria-label="${escapeHtml(t('voice.ensemble.include-aria', 'Include {member} in voices together for {name}', {member: n, name}))}" type="checkbox" value="${escapeHtml(n)}" ${selected.has(n) ? 'checked' : ''} onchange="saveVoicesDebounced()">
                    <label class="form-check-label">${escapeHtml(n)}</label>
                </div>
            `).join('');
        }

        function getSavedAdapterOption(adapterId, models) {
            if (!adapterId || models.some(model => model.id === adapterId)) { return ''; }
            return `<option value="${escapeHtml(adapterId)}" selected>${escapeHtml(t('voice.card.adapter-saved-missing', '{name} (saved, not in the current list)', {name: adapterId}))}</option>`;
        }

        function showVoiceTypeOptions(radio) {
            const card = radio.closest('.card-body');
            card.querySelector('.custom-opts').style.display = radio.value === 'custom' ? 'block' : 'none';
            card.querySelector('.builtin-lora-opts').style.display = radio.value === 'builtin_lora' ? 'block' : 'none';
            card.querySelector('.clone-opts').style.display = radio.value === 'clone' ? 'block' : 'none';
            card.querySelector('.lora-opts').style.display = radio.value === 'lora' ? 'block' : 'none';
            card.querySelector('.design-opts').style.display = radio.value === 'design' ? 'block' : 'none';
            card.querySelector('.ensemble-opts').style.display = radio.value === 'ensemble' ? 'block' : 'none';
            const unknownType = card.querySelector('.voice-type-unknown');
            if (unknownType) { unknownType.hidden = true; }
            window.applyTtsCapabilityGuidance?.();
        }

        window.toggleVoiceType = (radio) => {
            showVoiceTypeOptions(radio);
            saveVoicesDebounced();
        };

        async function refreshVoiceMetadata() {
            const opts = (arguments[0] && typeof arguments[0] === 'object') ? arguments[0] : {};
            const expectedSelection = opts.expectedSelection || null;
            const expectedIdentityToken = opts.expectedIdentityToken || null;
            const selectionEpoch = window._bookSelectionEpoch;
            // Local context captured BEFORE any fetch (DS3074): unscoped
            // reads bind to this, never to the adopted snapshot itself.
            const capturedSelection = window._selectedUploadIdentity || null;
            const capturedPrevToken = (typeof _voiceSaveSnapshot !== 'undefined' && _voiceSaveSnapshot)
                ? _voiceSaveSnapshot.book_identity_token : null;
            const capturedFilename = currentBookFilename;
            // flushVoiceSaves refuses an ambiguous outcome at the
            // canonical queue seam (DS3014) before any read is sent.
            await flushVoiceSaves();
            const localRevision = voiceSaveQueue.getRevision();
            // CRM1402: bind this read to the snapshot/write provenance
            // captured after the flush and BEFORE the GET. A narrator
            // ACK (or a newer refresh publication) during the GET
            // replaces the global snapshot; the held response must
            // then be rejected BEFORE it can overwrite that newer
            // global. Existing snapshot/queue provenance only — no
            // new counter or controller.
            const snapshotAtReadStart = (typeof _voiceSaveSnapshot !== 'undefined' && _voiceSaveSnapshot)
                ? _voiceSaveSnapshot : null;
            const revisionAtReadStart = snapshotAtReadStart?.revision;
            const bookTokenAtReadStart = snapshotAtReadStart?.book_token;
            const rosterFilename = currentBookFilename;
            // Read deadline (DS3024): a hung snapshot GET must not leave
            // callers such as the single-voice preview busy forever. Reuses
            // the shared API._withDeadline seam; no extra controllers.
            const snapshot = await API.get('/api/voice_config/snapshot',
                {timeoutMs: 60000, timeoutMessage: t('safety.voice.snapshot_timeout', 'The voice snapshot timed out. Your voice edits are retained; try again.')});
            // CRM1401 shared local rule (ONE branch for every binding,
            // BEFORE both the generic queue guard and any server token
            // comparison): provable local epoch/filename/selection
            // supersession — including a real A->B switch, which changes
            // filename AND epoch — is classified marked-obsolete, never
            // as a visible queue/server error.
            if (window._bookSelectionEpoch !== selectionEpoch
                    || rosterFilename !== currentBookFilename
                    || (expectedSelection && window._selectedUploadIdentity !== expectedSelection)
                    || (expectedSelection && window._existingUploadSelectionPending)) {
                throw obsoleteVoiceLoadError(t('safety.voice.book_changed_refresh', 'Active book changed while refreshing voices; existing edits were preserved. Load the book again from Scripts or re-upload its source to recover.'));
            }
            // Genuine queue errors stay visible when the local context
            // is stable (filename is owned by the local rule above).
            if (voiceSaveQueue.isDirty() || window._voiceCollectError || localRevision !== voiceSaveQueue.getRevision()) {
                throw new Error(t('safety.voice.edits_changed_refresh', 'Voice edits changed while refreshing. Your edits are still pending; try again.'));
            }
            // CRM1402 stale-read check: a newer ACK/refresh intervened
            // during the GET (global snapshot object or its revision /
            // book-token primitives moved since the read started).
            // Reject before any global replacement below.
            if (_voiceSaveSnapshot !== snapshotAtReadStart
                    || _voiceSaveSnapshot?.revision !== revisionAtReadStart
                    || _voiceSaveSnapshot?.book_token !== bookTokenAtReadStart) {
                throw obsoleteVoiceLoadError(t('safety.voice.save_superseded', 'A newer voice save superseded this refresh; existing edits were preserved.'));
            }
            if (expectedSelection && snapshot.book_identity_token !== expectedSelection.token) {
                // Server identity mismatch (another tab switched the
                // server book; local context unchanged): visible, never
                // silenced as obsolete.
                throw new Error(t('safety.voice.book_changed_refresh', 'Active book changed while refreshing voices; existing edits were preserved. Load the book again from Scripts or re-upload its source to recover.'));
            }
            if (expectedIdentityToken && snapshot.book_identity_token !== expectedIdentityToken) {
                throw new Error(t('safety.voice.book_changed_refresh', 'Active book changed while refreshing voices; existing edits were preserved. Load the book again from Scripts or re-upload its source to recover.'));
            }
            // Unscoped binding (DS3074): with no explicit expected
            // identity, the snapshot must match the authoritative local
            // context captured before the fetch — the local selection
            // token when this tab selected a book, otherwise the
            // previously published snapshot token. Another tab's book
            // switch changes neither, so its snapshot is refused here
            // instead of silently replacing this tab's globals/cards.
            // First load (no local context) accepts, as before.
            if (!expectedSelection && !expectedIdentityToken) {
                if (capturedSelection && capturedSelection.filename === capturedFilename) {
                    if (snapshot.book_identity_token !== capturedSelection.token) {
                        throw new Error(t('safety.voice.book_changed_refresh', 'Active book changed while refreshing voices; existing edits were preserved. Load the book again from Scripts or re-upload its source to recover.'));
                    }
                } else if (capturedPrevToken) {
                    if (snapshot.book_identity_token !== capturedPrevToken) {
                        throw new Error(t('safety.voice.book_changed_refresh', 'Active book changed while refreshing voices; existing edits were preserved. Load the book again from Scripts or re-upload its source to recover.'));
                    }
                }
            }
            if (!Array.isArray(snapshot.voices) || !/^[0-9a-f]{64}$/.test(snapshot.revision) || !/^[0-9a-f]{64}$/.test(snapshot.book_token)) {
                throw new Error(t('safety.voice.invalid_snapshot', 'Invalid voice snapshot; your voice settings were not replaced.'));
            }
            // Owner fencing (CR2005/2007): a stale refresh must never
            // publish metadata after a newer loadVoices request or a
            // same-name generation switch. Local book/epoch supersession
            // is already classified by the shared local rule above.
            if (opts.ownerGeneration !== undefined && loadVoices.generation !== opts.ownerGeneration) {
                throw obsoleteVoiceLoadError(t('safety.voice.load_superseded', 'A newer voice load superseded this refresh; existing edits were preserved.'));
            }
            const voices = snapshot.voices;
            if (!opts.deferPublication) {
                // A metadata-only read (including Suggest) can also pick up
                // another tab's edits. Never pair those values with old inputs.
                const redraw = typeof _voiceCardsBookToken !== 'undefined' && _voiceCardsBookToken
                    && !isVoiceSnapshotDisplayed(snapshot);
                applyVoiceSnapshot(snapshot, rosterFilename, {redraw, skipDefaultSave: true, refreshNarrator: opts.refreshNarrator});
            }
            // Carry the exact snapshot with the returned rows: the
            // loader must never re-sample the mutable global after an
            // await to label these rows. Non-enumerable, so iteration,
            // JSON and every other caller are unaffected. The snapshot
            // primitives are copied NOW (synchronously with the rows)
            // so a later in-place writer cannot relabel them.
            Object.defineProperty(voices, 'snapshot', {value: snapshot, enumerable: false, configurable: true, writable: true});
            Object.defineProperty(voices, 'snapshotRevision', {value: snapshot.revision, enumerable: false, configurable: true, writable: true});
            Object.defineProperty(voices, 'snapshotBookToken', {value: snapshot.book_token, enumerable: false, configurable: true, writable: true});
            return voices;
        }

        // A save can change the inputs without redrawing. If another tab
        // restores the last rendered revision, those inputs are stale too.
        function isVoiceSnapshotDisplayed(snapshot) {
            return _voiceCardsBookToken === snapshot.book_token && _voiceCardsRevision === snapshot.revision
                && _voiceSaveSnapshot?.book_token === snapshot.book_token && _voiceSaveSnapshot.revision === snapshot.revision;
        }

        // Install the controls and their save baseline in the same turn. Build
        // the markup first: if rendering fails, the old cards must still save
        // against their old revision and metadata.
        function applyVoiceSnapshot(ownSnapshot, rosterFilename, {redraw, skipDefaultSave, publishMetadata = true, refreshNarrator = false}) {
            const {voices, revision: ownRevision, book_token: ownBookToken} = ownSnapshot;
            const previous = _voiceSaveSnapshot;
            if (publishMetadata) {
                window._voicesNames = voices.map(v => v.name);
                window._voiceRosterBookToken = ownBookToken;
                window._voiceRosterFilename = rosterFilename;
                ensureVoiceRosterCache();
            }
            const container = redraw && document.getElementById('voices-list');
            let focus, panels, previousCards;
            if (redraw) {
                for (const details of container.querySelectorAll?.('.voice-card-advanced') || []) {
                    saveVoiceSectionState(details);
                }
                pruneVoiceSectionStates(ownBookToken, voices);
                focus = getVoiceListFocusSnapshot(container, _voiceCardsBookToken);
                panels = getVoicePanelSnapshot(container, _voiceCardsBookToken);
                previousCards = _voiceCardsBookToken === ownBookToken
                    ? [...(container.querySelectorAll?.('.voice-card') || [])] : [];
                container.innerHTML = voices.length
                    ? getStateVoiceCardsMarkup(voices, ownBookToken) + getVoiceSeedRepairMarkup(ownSnapshot)
                    : `<div class="alert alert-info">${escapeHtml(t('voice.list.empty', 'No voices found. Generate a script first.'))}</div>`;
                _voiceCardsRevision = ownRevision;
                _voiceCardsBookToken = ownBookToken;
                _voiceSeedRepairBannerRevision = null;
                _voiceSeedRepairBannerBookToken = null;
            }
            if (publishMetadata) {
                _voiceSaveSnapshot = ownSnapshot;
                window._voicesByName = Object.create(null);
                for (const voice of voices) { window._voicesByName[voice.name] = voice; }
                // The library can finish before this snapshot makes a book change visible.
                if (previous?.book_token !== ownBookToken && typeof dismissStaleCastApplyView === 'function') { dismissStaleCastApplyView(); }
                if (previous && ownRevision !== previous.revision) {
                    window.refreshEditorForVoiceChange?.();
                }
                renderVoiceDrafts();
                if (typeof refreshSingleVoiceSpeakers === 'function') { refreshSingleVoiceSpeakers(); }
            }
            if (redraw) { refreshVoicesScope(); }
            if (!redraw && !refreshNarrator) { return; }
            const narrator = window._voicesByName.NARRATOR || window._voicesByName.Narrator
                || voices.find(v => (v.name || '').trim().toLowerCase() === 'narrator');
            const narratorSelect = document.getElementById('narrator-strategy');
            const narratorRequest = window._narratorStrategyRequest;
            const narratorSavePending = window._narratorStrategySave
                && narratorRequest?.bookToken === ownBookToken;
            if (narratorSelect) {
                if (narratorSavePending) {
                    narratorRequest.refreshSkipped = true;
                } else {
                    narratorSelect.value = narrator?.config?.narrator_strategy || 'global';
                }
            }
            updateNarratorPreviewFields();
            if (!redraw || !voices.length) { return; }
            window.stopOrphanedVoicePreview?.();
            window.applyTtsCapabilityGuidance?.();
            if (typeof renderPersonaRecoveryTargets === 'function') { renderPersonaRecoveryTargets(); }
            renderReadyCount();
            onToggleHideReady();

            // If any voice has no saved config, save defaults immediately.
            // Read-only navigations (task guides) pass skipDefaultSave
            // so opening Voices never implicitly publishes defaults for
            // unconfigured speakers; ordinary navigation is unchanged.
            if (!skipDefaultSave && !_voiceRecoveryDrafts.some(record => record.book_token === ownBookToken) && voices.some(v => !v.config || Object.keys(v.config).length === 0)) {
                saveVoicesDebounced();
            }

            // Restore any pending voice suggestions onto the freshly rendered cards
            if (window._voiceSuggestions && Object.keys(window._voiceSuggestions).length) {
                renderVoiceSuggestions();
            }
            restoreVoicePanels(container, panels, _voiceCardsBookToken);
            restoreVoiceDesignInputs(container, previousCards);
            restoreVoiceListFocus(container, focus, _voiceCardsBookToken);
        }

        function restoreVoiceDesignInputs(container, previousCards) {
            if (!previousCards.length) { return; }
            const key = card => JSON.stringify([card.dataset.voice, card.dataset.version || '']);
            const previousByKey = new Map(previousCards.map(card => [key(card), card]));
            for (const card of container.querySelectorAll('.voice-card')) {
                const previous = previousByKey.get(key(card));
                if (!previous) { continue; }
                // These inputs belong to the current design action, not the
                // saved voice. Keep their choices and any pending line lookup.
                for (const selector of ['.design-line-select', '.design-count']) {
                    const oldInput = previous.querySelector(selector);
                    const newInput = card.querySelector(selector);
                    if (oldInput && newInput && oldInput.disabled === newInput.disabled) {
                        newInput.replaceWith(oldInput);
                    }
                }
            }
        }

        // Explicit local-obsolete classification: ONLY errors produced
        // by provable local ownership/epoch supersession carry this
        // marker. A server book-identity mismatch (another tab
        // switched the server book while this tab's context is
        // unchanged) must stay visible and is never marked.
        function obsoleteVoiceLoadError(message) {
            const error = new Error(message);
            error.voiceLoadObsolete = true;
            return error;
        }

        let _voiceResourcesRefreshedAt = -Infinity;
        let _voiceCardsRevision = null;
        let _voiceCardsBookToken = null;
        let _voiceSeedRepairBannerRevision = null;
        let _voiceSeedRepairBannerBookToken = null;

        let _voiceSeedRepairPending = false;

        function getVoiceSeedRepairMarkup(snapshot) {
            const changes = snapshot?.seed_changes || [];
            if (!changes.length) { return ''; }
            const rows = changes.map(change => `<li class="voice-seed-proposal" data-name="${escapeHtml(change.name)}" data-seed="${escapeHtml(change.seed)}">${uiMessageMarkup('voice.seed.proposal', '{name}: proposed seed {seed}', {name: change.name, seed: change.seed})}</li>`).join('');
            return `<div class="alert alert-warning" data-voice-seed-repair="1"><strong>${t('safety.voice.seed_title', '{count} unseeded voice settings', {count: changes.length})}</strong>
                <ul>${rows}</ul><p>${t('safety.voice.seed_body', 'An original-file backup will be saved. Existing rendered audio is kept. Regenerated audio may sound different. Individual and fast-batch rendering use saved character seeds; a nonnegative batch seed overrides them.')}</p>
                <button type="button" class="btn btn-sm btn-outline-warning" onclick="applyStableVoiceSeeds()" ${_voiceSeedRepairPending ? 'disabled' : ''}>${uiMessageMarkup('voice.seed_apply', 'Apply stable seeds to unseeded entries only')}</button></div>`;
        }

        function renderVoiceSeedRepairBanner(snapshot) {
            const container = document.getElementById('voices-list');
            if (!container || typeof container.querySelector !== 'function') { return false; }
            const existing = container.querySelector('[data-voice-seed-repair="1"]');
            const markup = getVoiceSeedRepairMarkup(snapshot);
            if (existing) {
                if (markup) {
                    existing.outerHTML = markup;
                } else {
                    existing.remove();
                }
            } else if (markup && typeof container.insertAdjacentHTML === 'function') {
                container.insertAdjacentHTML('beforeend', markup);
            } else if (markup) {
                return false;
            }
            return true;
        }

        function syncVoiceSaveSeedRepair(prevRevision, bookToken, result) {
            const hasSeedChanges = Array.isArray(result.seed_changes);
            _voiceSaveSnapshot = {
                ..._voiceSaveSnapshot,
                revision: result.revision,
                ...(hasSeedChanges ? { seed_changes: result.seed_changes } : {}),
            };
            if (_voiceCardsBookToken === bookToken
                    && (_voiceCardsRevision === prevRevision
                        || (_voiceSeedRepairBannerBookToken === bookToken && _voiceSeedRepairBannerRevision === prevRevision))
                    && (hasSeedChanges || result.revision === prevRevision)) {
                const bannerUpdated = !hasSeedChanges || renderVoiceSeedRepairBanner(_voiceSaveSnapshot);
                if (bannerUpdated) {
                    _voiceSeedRepairBannerRevision = result.revision;
                    _voiceSeedRepairBannerBookToken = bookToken;
                }
            }
        }

        window.applyStableVoiceSeeds = async function applyStableVoiceSeeds() {
            if (_voiceSeedRepairPending) { return; }
            _voiceSeedRepairPending = true;
            try {
                const shownSeedChanges = JSON.stringify(_voiceSaveSnapshot?.seed_changes || []);
                await flushVoiceSaves();
                if (window._narratorStrategySave) { await window._narratorStrategySave; }
                const snapshot = _voiceSaveSnapshot;
                const changes = snapshot.seed_changes || [];
                if (!changes.length) { return; }
                const displayedSeedRevision = (_voiceSeedRepairBannerBookToken === snapshot.book_token
                        && _voiceSeedRepairBannerRevision)
                    ? _voiceSeedRepairBannerRevision : _voiceCardsRevision;
                if (voiceSaveQueue.isDirty() || window._voiceCollectError || snapshot.revision !== displayedSeedRevision
                        || snapshot.book_token !== _voiceCardsBookToken
                        || JSON.stringify(changes) !== shownSeedChanges) {
                    throw new Error(t('safety.voice.seed_changed', 'Voice settings changed; reload voices to review the new seed suggestions.'));
                }
                const result = await API.post('/api/voice_config/seed_unseeded', {
                    revision: snapshot.revision, book_token: snapshot.book_token,
                });
                // The seed write committed: a later refresh failure must
                // report saved-but-unrefreshed, not a failed repair.
                let refreshed = true;
                try { await loadVoices(false); }
                catch (refreshError) {
                    refreshed = false;
                    if (isLocalVoiceLoadObsolete(refreshError)) {
                        // Known-committed caller: keep the saved context
                        // the generic neutral warning would drop, without
                        // claiming a failed mutation or retrying the POST.
                        showToast(t('safety.voice.seed_refresh_superseded', 'Stable seeds saved, but the Voices display refresh was superseded by a newer local change. Reload Voices to see them before applying again.'), 'warning', 10000);
                    } else {
                        showActionError(t('voice.seed_refresh_failed', 'Stable seeds saved, but Voices could not be refreshed'), refreshError, t('safety.voice.seed_recovery', 'The seeds were saved. Reload Voices to see them before applying again.'));
                    }
                }
                if (refreshed) { showToast(t('voice.seed_applied', 'Applied {count} stable seeds.{backup} Existing audio was kept.', {count: result.changes.length, backup: result.backup ? ' ' + t('voice.seed_backup', 'Backup: {path}', {path: result.backup}) : ''}), 'success', 8000); }
            } catch (e) {
                showActionError(t('voice.seed_failed', 'Stable seed repair failed'), e, t('safety.voice.seed_failed_recovery', 'Reload Voices and review the current seed suggestions before applying again; the book or voice settings may have changed.'));
            } finally {
                _voiceSeedRepairPending = false;
                if (_voiceSaveSnapshot && _voiceSaveSnapshot.book_token === _voiceCardsBookToken) {
                    const container = document.getElementById('voices-list');
                    if (container && typeof container.querySelector === 'function'
                            && container.querySelector('[data-voice-seed-repair="1"]')) {
                        renderVoiceSeedRepairBanner(_voiceSaveSnapshot);
                    }
                }
            }
        };

        function getVoicePanelSnapshot(container, bookToken) {
            const panels = [...(container.querySelectorAll?.('.voice-card') || [])].map(card => {
                const panel = card.querySelector('.voice-state-rows');
                if (!panel || !panel.innerHTML.trim()
                    || (typeof pendingVoiceStateLoads !== 'undefined' && pendingVoiceStateLoads.has(panel))
                    || (typeof pendingVoiceStateSaves !== 'undefined'
                        && pendingVoiceStateSaves.has(`${currentBookFilename}\0${card.dataset.voice}`))) { return null; }
                return {speaker: card.dataset.voice, panel};
            }).filter(Boolean);
            return {bookToken, panels};
        }

        function restoreVoicePanels(container, snapshot, bookToken) {
            if (snapshot.bookToken !== bookToken) { return; }
            for (const {speaker, panel} of snapshot.panels) {
                const card = [...(container.querySelectorAll?.('.voice-card') || [])]
                    .find(row => row.dataset.voice === speaker);
                const replacement = card?.querySelector('.voice-state-rows');
                if (replacement) { replacement.replaceWith(panel); }
            }
        }

        function getVoiceListFocusSnapshot(container, bookToken) {
            const control = document.activeElement;
            if (!control || !container.contains(control)) { return null; }
            const card = control.closest('.voice-card');
            if (!card) { return null; }
            return {control, bookToken, speaker: card.dataset.voice, version: card.dataset.version || '', tag: control.tagName,
                key: control.getAttribute('data-voice-focus-key'), label: control.getAttribute('aria-label'),
                action: control.getAttribute('onclick') || control.getAttribute('onchange'),
                selectionStart: control.selectionStart, selectionEnd: control.selectionEnd,
                selectionDirection: control.selectionDirection};
        }

        function restoreVoiceListFocus(container, snapshot, bookToken) {
            if (!snapshot || snapshot.bookToken !== bookToken
                || (document.activeElement !== document.body && document.activeElement !== snapshot.control)) { return; }
            const card = Array.from(container.querySelectorAll('.voice-card')).find(row => row.dataset.voice === snapshot.speaker && (row.dataset.version || '') === (snapshot.version || ''));
            if (!card) { return; }
            const controls = Array.from(card.querySelectorAll('button,input,select,textarea,summary'));
            const control = controls.includes(snapshot.control) ? snapshot.control : controls.find(field => field.tagName === snapshot.tag
                && (snapshot.key ? field.getAttribute('data-voice-focus-key') === snapshot.key
                    : snapshot.label ? field.getAttribute('aria-label') === snapshot.label
                        : snapshot.action && (field.getAttribute('onclick') || field.getAttribute('onchange')) === snapshot.action));
            const target = control && !control.disabled && control.getClientRects().length ? control : card.querySelector('h5');
            if (!target || !target.getClientRects().length) { return; }
            if (target !== control) { target.tabIndex = -1; }
            target.focus({preventScroll: true});
            if (target === control && typeof snapshot.selectionStart === 'number' && target.setSelectionRange) {
                target.setSelectionRange(snapshot.selectionStart, snapshot.selectionEnd, snapshot.selectionDirection);
            }
        }

        async function loadVoices(refreshResources = true, options = null) {
            // Release a retained stale-card fence (DS3075) only after a
            // successful CURRENT canonical reload/rerender in this load.
            // Nested so sliced test harnesses carry it with loadVoices.
            // The owning apply marked it stale; a book switch already
            // cleared the flag via resetSingleVoiceBook, and a newer apply
            // owns a different object, so only the exact stale owner whose
            // generation is still current is released here.
            function releaseStaleSingleVoiceFenceLocal() {
                const owner = window._singleVoiceApplying;
                if (!owner || !owner.stale) { return; }
                if (typeof _singleVoiceGeneration !== 'undefined'
                        && owner.generation !== _singleVoiceGeneration) { return; }
                window._singleVoiceApplying = false;
                owner.controls.forEach(({control, wasDisabled}) => { control.disabled = wasDisabled; });
            }
            const opts = (options && typeof options === 'object') ? options : {};
            const expectedSelection = opts.expectedSelection || null;
            const expectedIdentityToken = opts.expectedIdentityToken || (expectedSelection ? expectedSelection.token : null);
            const selectionEpoch = window._bookSelectionEpoch;
            const rosterFilename = currentBookFilename;
            const identityKey = expectedSelection ? `sel:${expectedSelection.token}`
                : (expectedIdentityToken ? `id:${expectedIdentityToken}`
                // Legacy unscoped callers bind to the CURRENT book context
                // (filename+epoch+selection), never a wildcard: a pending
                // load for book A must not be reused or rendered for B.
                // A restored tab with NO local selection object still
                // binds to its already-known logical identity: the
                // previous snapshot fallback token (DS3045 restored-book
                // case), never a wildcard another load could self-adopt.
                // A selected object is authoritative even when its token
                // is null/unavailable: the older snapshot must never
                // override it (same conditional authority as
                // singleVoiceCaptureIdentity).
                : `ctx:${rosterFilename}:${selectionEpoch}:${
                    window._selectedUploadIdentity
                        ? (window._selectedUploadIdentity.token || '')
                        : ((typeof _voiceSaveSnapshot !== 'undefined' && _voiceSaveSnapshot)
                            ? _voiceSaveSnapshot.book_identity_token : '')}`);
            // Single provenance rule for "a confirmed write made the
            // pending load obsolete" (11015/11019): dirty queue, queue
            // revision moved since the pending load started, or its own
            // snapshot is no longer the global snapshot. Both pending
            // adoption sites below use this one predicate.
            function isPendingWriteStale() {
                return voiceSaveQueue.isDirty()
                    || !!window._voiceCollectError
                    || (loadVoices.pendingQueueRevision !== undefined
                        && voiceSaveQueue.getRevision() !== loadVoices.pendingQueueRevision)
                    || (loadVoices.pendingOwnRevision !== undefined
                        && (_voiceSaveSnapshot?.revision !== loadVoices.pendingOwnRevision
                            || _voiceSaveSnapshot?.book_token !== loadVoices.pendingOwnBookToken));
            }
            if (!refreshResources && loadVoices.pending) {
                // Never adopt a pending request that a confirmed write
                // has already made obsolete (11015/11019 freshness):
                // compare captured primitive write/snapshot provenance
                // (existing queue + snapshot fields only — never a
                // mutable old snapshot reference). A stale pending
                // settles through the waiter/fresh-load logic below;
                // the fresh read then fetches the saved rows instead
                // of rejecting with the pre-write promise.
                const pendingWriteStale = isPendingWriteStale();
                if (loadVoices.pendingIdentity === identityKey && !!loadVoices.pendingSkipDefault === !!opts.skipDefaultSave && !pendingWriteStale) { return loadVoices.pending; }
                // Never reuse another identity's pending render: wait for it
                // to settle, then fall through to a fresh load for this identity.
                // Capture the generation/context BEFORE waiting: if a newer
                // forced request claims ownership (or the book/epoch changes)
                // during the wait, this waiter is obsolete and must abort
                // WITHOUT incrementing generation or publishing anything —
                // otherwise a stale waiter resuming after its await would
                // supersede the truly newer load.
                const generationAtWait = loadVoices.generation || 0;
                // Supersession is publication, not a bare counter bump
                // (DS3082): a newer load that fails renders nothing, so
                // waiting for it and then claiming a fresh load is the
                // correct recovery. A newer load for the same logical
                // book coalesces (DS3045); a live newer load for another
                // book still supersedes this waiter.
                const publishedAtWait = loadVoices.publishedGeneration || 0;
                const waitedPending = loadVoices.pending;
                try { await waitedPending; } catch (e) { /* fall through to fresh load */ }
                if (rosterFilename !== currentBookFilename || selectionEpoch !== window._bookSelectionEpoch
                        || (expectedSelection && window._selectedUploadIdentity !== expectedSelection)) {
                    throw obsoleteVoiceLoadError('Active book changed while loading voices; voice edits were preserved.');
                }
                // Compatible coalescing (DS3045): a newer load for the
                // SAME logical book satisfies this waiter — reuse its
                // pending promise or its published result instead of a
                // false supersede. Sameness is the identity key, or the
                // same book-identity token carried in either key form
                // (sel:<token> vs ctx:...:<token>).
                const waiterToken = expectedIdentityToken || expectedSelection?.token || null;
                const sameLogicalBook = key => key === identityKey
                    || (!!waiterToken && String(key || '').split(':').pop() === waiterToken);
                // Reuse cannot span a newer write (published snapshot no
                // longer the current global snapshot) or an incompatible
                // skipDefaultSave policy (read-only guide vs ordinary).
                const publishedStillCurrent = loadVoices.publishedSnapshot === _voiceSaveSnapshot
                    && !voiceSaveQueue.isDirty() && !window._voiceCollectError;
                const publishedPolicyMatches = !!loadVoices.publishedSkipDefault === !!opts.skipDefaultSave;
                // The secondary pending return must apply the SAME
                // write-provenance check as the early return above: a
                // pending load started before a confirmed write (its
                // captured queue revision no longer current, its own
                // snapshot no longer the global, or edits are dirty)
                // must never be adopted as this waiter's result.
                const pendingNow = loadVoices.pending;
                const pendingNowStale = pendingNow ? isPendingWriteStale() : false;
                if (pendingNow && sameLogicalBook(loadVoices.pendingIdentity)
                        && !!loadVoices.pendingSkipDefault === !!opts.skipDefaultSave && !pendingNowStale) { return pendingNow; }
                if ((loadVoices.publishedGeneration || 0) > publishedAtWait) {
                    if (sameLogicalBook(loadVoices.publishedIdentity) && publishedStillCurrent && publishedPolicyMatches) { return loadVoices.publishedResult; }
                    if (sameLogicalBook(loadVoices.publishedIdentity)) {
                        // Same book but a newer write/policy intervened:
                        // fall through to a fresh load for this identity
                        // instead of reusing the stale publication.
                    } else {
                        throw obsoleteVoiceLoadError('A newer voice load superseded this request; existing edits were preserved.');
                    }
                }
                if ((loadVoices.generation || 0) !== generationAtWait
                        && loadVoices.pending && loadVoices.pending !== waitedPending
                        && !(pendingNowStale && loadVoices.pending
                            && sameLogicalBook(loadVoices.pendingIdentity))) {
                    // A live newer load for another logical book owns
                    // the UI: this waiter is obsolete. A newer load
                    // that settled FAILED (nothing pending, nothing
                    // published) falls through to a fresh load (DS3082).
                    throw obsoleteVoiceLoadError('A newer voice load superseded this request; existing edits were preserved.');
                }
            }
            // Request ownership: a forced/newer load increments the
            // generation and fences every older load's side effects
            // (snapshot, resource caches, cards), even if the older load's
            // network responses arrive last.
            const generation = (loadVoices.generation || 0) + 1;
            loadVoices.generation = generation;
            const isOwner = () => generation === loadVoices.generation
                && rosterFilename === currentBookFilename
                && selectionEpoch === window._bookSelectionEpoch
                && (!expectedSelection || window._selectedUploadIdentity === expectedSelection);
            const loading = (async () => {
                await flushVoiceSaves();
                const reuseResources = !refreshResources && performance.now() - _voiceResourcesRefreshedAt < 10000;
                let resourcesComplete = true;
                const refreshedResources = [];
                const failedResources = [];
                if (!reuseResources) { _voiceResourcesRefreshedAt = -Infinity; }
                // Keep the old save baseline while its cards are editable.
                // On first load there are no cards yet, so other controls
                // can still use metadata as soon as the GET finishes.
                const deferPublication = _voiceCardsBookToken !== null;
                const prior = _voiceSaveSnapshot;
                const priorRevision = prior?.revision;
                const priorBookToken = prior?.book_token;
                const queueRevision = voiceSaveQueue.getRevision();
                const refreshPromise = refreshVoiceMetadata({expectedSelection, expectedIdentityToken: expectedIdentityToken || undefined,
                    ownerGeneration: generation, deferPublication});
                const stagedResources = [];
                const resources = reuseResources ? [] : [
                    ['_designedVoicesCache', '/api/voice_design/list', 'designed-voices'],
                    ['_cloneVoicesCache', '/api/clone_voices/list', 'clone-voices'],
                    ['_loraModelsCache', '/api/lora/models', 'lora-models'],
                ].map(async ([key, path, label]) => {
                    try {
                        const list = await API.get(path);
                        if (!Array.isArray(list)) { throw new Error('Voice resource list is malformed'); }
                        stagedResources.push([key, list, path]);
                    }
                    catch (e) { resourcesComplete = false; failedResources.push(path); console.debug(`${label} cache refresh failed`, e); }
                });
                const resourcesPromise = Promise.all([
                    ...resources,
                    ...(reuseResources ? [] : [loadCastLibrary().catch(e => { resourcesComplete = false; failedResources.push('/api/voice_library'); console.debug('cast library refresh failed', e); })]),
                ]);
                const voices = await refreshPromise;
                // Immutable provenance from the refresh result itself
                // (attached synchronously inside refresh), never the
                // mutable global sampled in this later continuation. A
                // result without its own binding fails closed: no render,
                // no stamping — never guess the current global.
                const ownSnapshot = voices.snapshot;
                const ownRevision = voices.snapshotRevision;
                const ownBookToken = voices.snapshotBookToken;
                if (!ownSnapshot || typeof ownRevision !== 'string' || typeof ownBookToken !== 'string') {
                    throw obsoleteVoiceLoadError('A newer voice load superseded this request; existing edits were preserved.');
                }
                // A staged read still belongs to the previous save baseline
                // until all resources settle. An ACK or another refresh can
                // replace that baseline even without a new queue entry.
                const expectedSnapshot = deferPublication ? prior : ownSnapshot;
                const expectedRevision = deferPublication ? priorRevision : ownRevision;
                const expectedBookToken = deferPublication ? priorBookToken : ownBookToken;
                if (loadVoices.generation === generation) {
                    loadVoices.pendingOwnRevision = expectedRevision;
                    loadVoices.pendingOwnBookToken = expectedBookToken;
                }
                await resourcesPromise;
                if (_voiceSaveSnapshot !== expectedSnapshot
                        || _voiceSaveSnapshot?.revision !== expectedRevision
                        || _voiceSaveSnapshot?.book_token !== expectedBookToken
                        || ownSnapshot.revision !== ownRevision || ownSnapshot.book_token !== ownBookToken
                        || voiceSaveQueue.isDirty() || window._voiceCollectError || voiceSaveQueue.getRevision() !== queueRevision) {
                    throw obsoleteVoiceLoadError('A newer voice load superseded this request; existing edits were preserved.');
                }
                if (!isOwner()) {
                    throw obsoleteVoiceLoadError('Active book changed while loading voices; voice edits were preserved.');
                }
                stagedResources.forEach(([key, list, path]) => {
                    window[key] = list;
                    refreshedResources.push(path);
                });
                if (expectedSelection && (window._selectedUploadIdentity !== expectedSelection
                        || window._bookSelectionEpoch !== selectionEpoch)) {
                    throw obsoleteVoiceLoadError('Active book changed while loading voices; voice edits were preserved.');
                }
                if (expectedSelection && ownSnapshot.book_identity_token !== expectedSelection.token) {
                    throw new Error('Active book changed while loading voices; voice edits were preserved.');
                }
                if (expectedIdentityToken && (window._bookSelectionEpoch !== selectionEpoch
                        || rosterFilename !== currentBookFilename)) {
                    throw obsoleteVoiceLoadError('Active book changed while loading voices; voice edits were preserved.');
                }
                if (expectedIdentityToken && ownSnapshot.book_identity_token !== expectedIdentityToken) {
                    throw new Error('Active book changed while loading voices; voice edits were preserved.');
                }
                if (!isOwner()) {
                    throw obsoleteVoiceLoadError('Active book changed while loading voices; voice edits were preserved.');
                }
                if (!reuseResources) {
                    _voiceResourcesRefreshedAt = resourcesComplete ? performance.now() : -Infinity;
                }
                const redraw = !reuseResources || !isVoiceSnapshotDisplayed(ownSnapshot);
                applyVoiceSnapshot(ownSnapshot, rosterFilename, {
                    redraw, skipDefaultSave: opts.skipDefaultSave, publishMetadata: deferPublication,
                });
                loadVoices.publishedGeneration = generation;
                loadVoices.publishedIdentity = identityKey;
                loadVoices.publishedSnapshot = ownSnapshot;
                loadVoices.publishedSkipDefault = !!opts.skipDefaultSave;
                loadVoices.publishedResult = {refreshedResources, failedResources};
                releaseStaleSingleVoiceFenceLocal();
                return loadVoices.publishedResult;
            })();
            loadVoices.pending = loading;
            loadVoices.pendingIdentity = identityKey;
            loadVoices.pendingSkipDefault = !!opts.skipDefaultSave;
            loadVoices.pendingQueueRevision = voiceSaveQueue.getRevision();
            // CRM1402 pending freshness (#11015): bind the EXISTING
            // pending provenance fields to the known snapshot's
            // revision/book-token at pending-load creation, BEFORE
            // metadata resolves. A narrator ACK during the GET moves
            // the global revision without bumping the queue revision
            // and before pendingOwnRevision could be set from the
            // response, so an undefined binding would let an early
            // same-key reuse adopt a provably obsolete pending. The
            // own-response binding below replaces these once this
            // load's metadata actually resolves.
            loadVoices.pendingOwnRevision = _voiceSaveSnapshot?.revision;
            loadVoices.pendingOwnBookToken = _voiceSaveSnapshot?.book_token;
            try { return await loading; }
            finally { if (loadVoices.pending === loading) { loadVoices.pending = null; loadVoices.pendingIdentity = null; } }
        }

