        // --- Auto-suggest best LoRA voice per character ---
        // Character names such as toString and __proto__ are ordinary keys.
        window._voiceSuggestions = Object.create(null);
        window._voiceStateSuggestions = Object.create(null);

        function getLoraModelsById() {
            const models = new Map();
            for (const model of window._loraModelsCache || []) {
                if (!models.has(model.id)) { models.set(model.id, model); }
            }
            return models;
        }

        // One suggestion -> saved candidate conversion for base and state cards
        // (#1040 review C40): an unknown adapter path stays null, never guessed.
        // Trained catalog rows carry no path field (#3678), so a known trained
        // LoRA entry resolves to lora_models/<id> while unknown adapters stay null.
        function getSuggestionCandidateConfig(suggestion, adapterId, rank, modelsById = getLoraModelsById()) {
            const entry = modelsById.get(adapterId);
            const model = entry || {};
            const type = model.builtin ? 'builtin_lora' : (suggestion.type || 'lora');
            return {
                type,
                adapter_id: adapterId,
                adapter_path: model.path || model.adapter_path || (entry && !model.builtin && type === 'lora' && adapterId ? `lora_models/${adapterId}` : null),
                description: model.description || '',
                age_group: model.age_group || suggestion.voice_age_group || 'unknown',
                gender: model.gender || suggestion.voice_gender || 'unknown',
                rank: rank + 1,
                source: 'auto_suggest',
            };
        }

        async function suggestVoices(characterNames = null, initiatingButton = null) {
            if (!claimTaskStart('voices', initiatingButton)) { return; }
            const status = document.getElementById('suggest-status');
            const book = currentBookFilename;
            const cast = window._selectedCast || null;
            const generation = window._voiceSuggestionGeneration || 0;
            const context = {isCurrent: () => book === currentBookFilename
                && cast === (window._selectedCast || null)
                && generation === (window._voiceSuggestionGeneration || 0)};
            try {
                if (!(await confirmIfRemote(t('core.remote.task.voice-suggestion', 'this voice suggestion'), true))) { return; }
                if (!context.isCurrent()) { return; }
                const onlyUnset = characterNames ? false : voicesScopeIsNew();
                if (!characterNames && !onlyUnset && !(await keepCurrentVoicesIfAsked())) { return; }
                if (!context.isCurrent()) { return; }
                status.innerHTML = '<i class="fas fa-spinner fa-spin me-1"></i>' + escapeHtml(t('voice.suggest.analyzing', 'Analyzing characters and matching voices...'));
                // Make sure lora caches are fresh so we can resolve suggested adapters in the dropdowns
                const catalogStatus = document.getElementById('suggest-catalog-status');
                try {
                    const models = await API.get('/api/lora/models');
                    if (!Array.isArray(models)) { throw new Error(t('voice.suggest.invalid_catalog', 'Invalid voice catalog response')); }
                    window._loraModelsCache = models;
                    catalogStatus.textContent = '';
                } catch (e) {
                    catalogStatus.textContent = t('safety.voice.catalog_refresh_failed', 'The downloaded voice list could not be refreshed. Suggestions may have incomplete voice type and download details. Check the app connection and run Suggest LoRA Voices again.');
                    console.debug('lora-models cache refresh failed', e);
                }
                if (!context.isCurrent()) { return; }
                const res = await API.post('/api/suggest_voices', {
                    only_unset: onlyUnset,
                    cast,
                    characters: characterNames,
                });
                if (!context.isCurrent()) { return; }
                window._voiceSuggestionContext = context;
                window._voiceSuggestions = Object.assign(Object.create(null), res.suggestions);
                const n = Object.keys(window._voiceSuggestions).length;
                // Preserve the full ranked pool produced by auto-suggest so users
                // can compare alternatives later without a second suggestion UI.
                const modelsById = getLoraModelsById();
                const candidates = [];
                for (const [name, suggestion] of Object.entries(window._voiceSuggestions)) {
                    const ranked = suggestion.ranked_adapter_ids || [suggestion.adapter_id];
                    ranked.filter(Boolean).forEach((adapterId, rank) => {
                        candidates.push({ name, suggestion, adapterId, rank });
                    });
                }
                let nextCandidate = 0;
                const failedCandidateSaves = [];
                const saveCandidates = async () => {
                    while (context.isCurrent() && nextCandidate < candidates.length) {
                        const { name, suggestion, adapterId, rank } = candidates[nextCandidate++];
                        try {
                            await API.post(`/api/voices/${encodeURIComponent(name)}/candidates`, {
                                candidate_id: adapterId,
                                config: getSuggestionCandidateConfig(suggestion, adapterId, rank, modelsById),
                            });
                        } catch (e) {
                            failedCandidateSaves.push({ name, adapterId });
                            console.debug(`candidate save failed for ${name}/${adapterId}`, e);
                        }
                    }
                };
                await Promise.all(Array.from({ length: Math.min(4, candidates.length) }, saveCandidates));
                if (!context.isCurrent()) { return; }
                // Read the final pool after all writes. The refresh also
                // reconciles the cards if the saved revision changed.
                await refreshVoiceMetadata();
                if (!context.isCurrent()) { return; }
                document.querySelectorAll('.voice-card').forEach(card => {
                    const list = card.querySelector('.saved-voice-candidates');
                    if (list) {
                        const metadata = getVoiceCardMetadata(card);
                        list.innerHTML = getVoiceCandidateMarkup(metadata.candidates, metadata.active_candidate);
                    }
                });
                if (n === 0) {
                    status.textContent = res.message || t('voice.suggest.none', 'No suggestions available.');
                    document.getElementById('btn-apply-all-suggestions').style.display = 'none';
                    document.getElementById('btn-clear-suggestions').style.display = 'none';
                } else {
                    const methodLabel = res.method === 'llm' ? t('voice.suggest.method.llm', 'LLM') : res.method === 'mixed' ? t('voice.suggest.method.mixed', 'LLM + heuristic') : t('voice.suggest.method.heuristic', 'heuristic');
                    status.innerHTML = `<i class="fas fa-check text-success me-1"></i>${escapeHtml(n === 1 ? t('voice.suggest.done.one', 'Suggested {count} voice ({method}). Review and apply below.', {count: n, method: methodLabel}) : t('voice.suggest.done.many', 'Suggested {count} voices ({method}). Review and apply below.', {count: n, method: methodLabel}))}`;
                    document.getElementById('btn-apply-all-suggestions').style.display = 'inline-block';
                    document.getElementById('btn-clear-suggestions').style.display = 'inline-block';
                }
                if (res.llm_warning) {
                    status.innerHTML += `<div class="text-warning small mt-1"><i class="fas fa-exclamation-triangle me-1"></i>${escapeHtml(res.llm_warning)}</div>`;
                }
                if (failedCandidateSaves.length) {
                    const message = failedCandidateSaves.length === 1 ? t('safety.voice.candidates_unsaved.one', '{count} candidate could not be saved. Check the saved pool before applying a voice.', {count: failedCandidateSaves.length}) : t('safety.voice.candidates_unsaved.many', '{count} candidates could not be saved. Check the saved pool before applying a voice.', {count: failedCandidateSaves.length});
                    status.innerHTML += `<div class="text-warning small mt-1">${escapeHtml(message)}</div>`;
                    showToast(message, 'warning');
                }
                renderVoiceSuggestions();
            } catch (e) {
                if (!context.isCurrent()) { return; }
                status.innerHTML = `<i class="fas fa-times text-danger me-1"></i>${escapeHtml(getActionErrorMessage(t('safety.voice.suggest_failed', 'Voice suggestions failed'), e, t('safety.voice.suggest_recovery', 'Use Setup → Test Connection and check the selected model. Review the saved candidate pool before requesting more suggestions.')))}`;
            } finally {
                releaseTaskStart('voices');
            }
        }

        window.suggestMoreVoices = async function suggestMoreVoices(button) {
            const speaker = button.closest('.voice-card')?.dataset.voice;
            const card = button.closest('.voice-card');
            if (!card?.dataset.version) { await suggestVoices(speaker ? [speaker] : null, button); return; }
            if (button.disabled) { return; }
            if (!claimTaskStart('voices', button)) { return; }
            button.disabled = true;
            const token = _voiceCardsBookToken;
            try {
                await flushVoiceSaves();
                if (!(await confirmIfRemote(t('core.remote.task.state-voice-suggestions', 'these state voice suggestions'), true))) { return; }
                await ensureStateCardCurrent(card, token);
                const result = await API.post('/api/suggest_voices', {characters: [speaker],
                    state_version: card.dataset.version, book_token: token});
                await ensureStateCardCurrent(card, token);
                const suggestion = result.suggestions?.[speaker];
                const ranked = (suggestion?.ranked_adapter_ids || [suggestion?.adapter_id]).filter(Boolean);
                if (!ranked.length) {
                    showToast(result.message || t('voice.suggest.none_state', 'No state voice candidates found.'), 'warning');
                    return;
                }
                const modelsById = getLoraModelsById();
                for (const [rank, adapterId] of ranked.entries()) {
                    const config = {...getSuggestionCandidateConfig(suggestion, adapterId, rank, modelsById),
                        character_style: suggestion.character_style || ''};
                    await API.post(`/api/voices/${encodeURIComponent(speaker)}/candidates`,
                        {candidate_id: adapterId, config, version_id: card.dataset.version, book_token: token});
                }
                await loadVoices(false);
                showToast(t('voice.suggest.state_saved', 'State voice candidates saved. Review and select one on that state card.'), 'success');
            } catch (error) { showActionError(t('safety.voice.state_suggest_failed', 'State voice suggestions failed'), error, t('safety.voice.state_suggest_recovery', 'Reload Voices and check this state’s candidate pool.')); }
            finally { button.disabled = false; releaseTaskStart('voices'); }
        };

        function renderVoiceSuggestions() {
            const container = document.getElementById('voices-list');
            const focusSnapshot = getVoiceListFocusSnapshot(container, currentBookFilename);
            document.querySelectorAll('.voice-card').forEach(card => {
                if (card.dataset.version) { return; }
                const name = card.dataset.voice;
                const body = card.querySelector('.card-body');
                let banner = card.querySelector('.voice-suggestion');
                const sugg = window._voiceSuggestions[name];
                if (!sugg) {
                    if (banner) { banner.remove(); }
                    return;
                }
                if (!banner) {
                    banner = document.createElement('div');
                    banner.className = 'voice-suggestion alert alert-success d-flex align-items-center justify-content-between py-2 px-3 mt-2 mb-0';
                    body.appendChild(banner);
                }
                const typeLabel = sugg.type === 'builtin_lora' ? t('voice.suggest.type.builtin', 'Built-in') : t('voice.suggest.type.lora', 'LoRA');
                const reuseText = sugg.reused
                    ? (sugg.reuse_count_before === 1 ? t('voice.suggest.reused.one', 'Reused by {count} existing cast character', {count: sugg.reuse_count_before}) : t('voice.suggest.reused.many', 'Reused by {count} existing cast characters', {count: sugg.reuse_count_before}))
                    : t('voice.suggest.unused', 'Unused in this series cast');
                const traitText = `${(sugg.character_gender || 'unknown').replace('_', ' ')} · ${(sugg.character_age_group || 'unknown').replace('_', ' ')} → ${(sugg.voice_gender || 'unknown').replace('_', ' ')} · ${(sugg.voice_age_group || 'unknown').replace('_', ' ')}`;
                const traitWarning = sugg.gender_fallback
                    ? t('safety.voice.gender_fallback', 'No downloaded voice matched the known gender; fallback used.')
                    : (sugg.existing_trait_mismatch ? t('safety.voice.trait_mismatch', 'Existing recurring voice retained despite a trait mismatch.') : '');
                banner.innerHTML = `
                    <div class="me-2 small">
                        <i class="fas fa-wand-magic-sparkles me-1"></i>
                        <span class="badge ${sugg.priority === 'major' ? 'bg-primary' : 'bg-secondary'} me-1">${escapeHtml((sugg.priority || 'minor').toUpperCase())}</span>
                        <strong>${escapeHtml(t('voice.suggest.lines', '{count} lines · Suggested {type} voice:', {count: sugg.line_count || 0, type: typeLabel}))}</strong> ${escapeHtml(sugg.adapter_name)}
                        <span class="d-block"><strong>${escapeHtml(t('voice.suggest.style', 'Style:'))}</strong> ${escapeHtml(sugg.character_style || '')}</span>
                        <span class="d-block"><strong>${escapeHtml(t('voice.suggest.trait_match', 'Trait match:'))}</strong> ${escapeHtml(traitText)} <span class="text-muted">${escapeHtml(t('voice.suggest.confidence', '(gender {gender}, age {age})', {gender: sugg.gender_confidence || 'unknown', age: sugg.age_confidence || 'unknown'}))}</span></span>
                        ${sugg.trait_evidence ? `<span class="text-muted d-block">${escapeHtml(sugg.trait_evidence)}</span>` : ''}
                        ${traitWarning ? `<span class="text-warning d-block">${escapeHtml(traitWarning)}</span>` : ''}
                        <span class="d-block ${sugg.reused ? 'text-warning' : 'text-success'}">${escapeHtml(joinUiSentences([reuseText, sugg.forced_reuse ? t('voice.suggest.exhausted', '(candidate pool exhausted)') : '']))}</span>
                        ${sugg.reason ? `<span class="text-muted d-block">${escapeHtml(sugg.reason)}</span>` : ''}
                    </div>
                    <button class="btn btn-sm btn-success flex-shrink-0" data-voice="${escapeHtml(name)}" onclick="applyVoiceSuggestion(this.dataset.voice)"><i class="fas fa-check me-1"></i>${escapeHtml(t('voice.suggest.apply', 'Apply'))}</button>
                `;
            });
            Array.from(new Set(Array.from(container.querySelectorAll('.voice-card'))
                .map(card => card.closest?.('.voice-character-group') || card)))
                .sort((a, b) => (window._voiceSuggestions[b.dataset.voice]?.line_count || window._lineCounts[b.dataset.voice] || 0)
                               - (window._voiceSuggestions[a.dataset.voice]?.line_count || window._lineCounts[a.dataset.voice] || 0))
                .forEach(card => container.appendChild(card));
            restoreVoiceListFocus(container, focusSnapshot, currentBookFilename);
        }

        function applySuggestionToCard(name, sugg = window._voiceSuggestions[name]) {
            if (!sugg) { return false; }
            const card = document.querySelector(`.voice-card[data-voice="${CSS.escape(name)}"]`);
            if (!card) { return false; }
            const body = card.querySelector('.card-body');

            // Select the correct voice type radio and reveal its options
            const radio = body.querySelector(`.voice-type[value="${sugg.type}"]`);
            if (radio) {
                radio.checked = true;
                showVoiceTypeOptions(radio);
            }

            // Set the suggested adapter in the matching dropdown
            const selectClass = sugg.type === 'builtin_lora' ? '.builtin-lora-select' : '.lora-adapter-select';
            const select = body.querySelector(selectClass);
            if (select) {
                select.value = sugg.adapter_id;
                // If the option isn't present (cache mismatch), add it so the value sticks
                if (select.value !== sugg.adapter_id) {
                    const opt = new Option(sugg.adapter_name, sugg.adapter_id, true, true);
                    select.add(opt);
                    select.value = sugg.adapter_id;
                }
            }

            const styleInput = body.querySelector(sugg.type === 'builtin_lora'
                ? '.builtin-lora-style' : '.lora-character-style');
            if (styleInput) { styleInput.value = sugg.character_style || ''; }

            // Remove the banner and clear from pending suggestions
            const banner = card.querySelector('.voice-suggestion');
            if (banner) { banner.remove(); }
            delete window._voiceSuggestions[name];
            updateSuggestionToolbar();
            return true;
        }

        function getSuggestionApplySnapshot(name, suggestion) {
            const card = document.querySelector(`.voice-card[data-voice="${CSS.escape(name)}"]`);
            const getForm = () => card ? JSON.stringify(Array.from(card.querySelectorAll('input, select, textarea'),
                field => [field.value, field.checked])) : null;
            const form = getForm();
            const book = currentBookFilename;
            const cast = window._selectedCast || null;
            const original = suggestion;
            const submitted = JSON.parse(JSON.stringify(suggestion));
            return {submitted, reconcile: () => {
                if (book !== currentBookFilename || cast !== (window._selectedCast || null)
                    || document.querySelector(`.voice-card[data-voice="${CSS.escape(name)}"]`) !== card) { return; }
                const pending = window._voiceSuggestions[name];
                if (getForm() !== form || (pending && (pending !== original || JSON.stringify(pending) !== JSON.stringify(submitted)))) {
                    showToast(t('safety.voice.suggestion_reconcile', 'Earlier voice suggestion applied on the server. Your newer edits and suggestions are kept; review before saving.'), 'warning');
                    return;
                }
                applySuggestionToCard(name, submitted);
            }};
        }

        // An alias, voice timeline or narrator strategy would keep another voice
        // in effect (#1800, #2015): the server refuses with the overrides; ask,
        // then retry clearing them.
        // -> the response, or null when the user keeps the overrides.
        async function postVoiceSuggestionApply(url, body) {
            try {
                return await API.post(url, body);
            } catch (e) {
                if (e.status !== 409 || !e.detail || e.detail.code !== 'voice_overrides') { throw e; }
                const found = (e.detail.overrides || []).flatMap(o => {
                    const parts = [];
                    if (o.alias_of) { parts.push(t('voice.suggest.override_alias', '{character} speaks as {alias} (alias)', {character: o.character, alias: o.alias_of})); }
                    if (o.version_timeline) { parts.push(t('voice.suggest.override_timeline', '{character} follows a voice timeline', {character: o.character})); }
                    if (o.narrator_strategy) { parts.push(t('voice.suggest.override_narrator', "{character} narrates with the '{strategy}' narrator strategy", {character: o.character, strategy: o.narrator_strategy})); }
                    return parts;
                });
                const ok = await showConfirm(formatUiSafetyText('safety.voice.clear_overrides', '{overrides}. Clear these so the suggested voice is used? Saved voice versions are kept.', {overrides: found.join('; ')}),
                    {title: t('voice.clear_overrides.title', 'Clear voice overrides?'), actionLabel: t('voice.clear_overrides.action', 'Clear and apply')});
                if (!ok) { return null; }
                return await API.post(url, {...body, clear_overrides: true});
            }
        }

        // Apply All overlaps every individual apply. Different cards can still run together.
        const pendingSuggestionApplies = new Set();
        const disabledBySuggestionApply = new WeakSet();
        let applyingAllSuggestions = false;
        function syncSuggestionApplyButtons() {
            const all = document.getElementById('btn-apply-all-suggestions');
            const buttons = Array.from(document.querySelectorAll('.voice-suggestion button[data-voice]'));
            if (all) { buttons.push(all); }
            for (const button of buttons) {
                const busy = applyingAllSuggestions || (button === all
                    ? pendingSuggestionApplies.size > 0 : pendingSuggestionApplies.has(button.dataset.voice));
                if (busy && !button.disabled) {
                    disabledBySuggestionApply.add(button);
                    button.disabled = true;
                } else if (!busy && disabledBySuggestionApply.delete(button)) {
                    button.disabled = false;
                }
            }
        }

        async function applyVoiceSuggestion(name) {
            if (applyingAllSuggestions || pendingSuggestionApplies.has(name)) { return; }
            if (window._voiceSuggestionContext && !window._voiceSuggestionContext.isCurrent()) {
                showToast(t('safety.voice.suggestion_stale', 'The cast or book changed. Request current voice suggestions before applying.'), 'warning');
                return;
            }
            const sugg = window._voiceSuggestions[name];
            if (!sugg) { return; }
            const snapshot = getSuggestionApplySnapshot(name, sugg);
            pendingSuggestionApplies.add(name);
            try {
                syncSuggestionApplyButtons();
                const result = await postVoiceSuggestionApply('/api/suggest_voices/apply', {
                    character: name, cast: window._selectedCast || null, suggestion: snapshot.submitted,
                });
                if (!result) { return; }
                snapshot.reconcile();
                await loadCastLibrary();
                await loadVoices();
            } catch (e) {
                showActionError(t('safety.voice.apply_failed', 'Failed to apply suggestion'), e, t('safety.voice.apply_failed_recovery', 'Check the current character voice and cast library before applying the suggestion again.'));
            } finally {
                pendingSuggestionApplies.delete(name);
                syncSuggestionApplyButtons();
            }
        }

        async function applyAllVoiceSuggestions() {
            if (applyingAllSuggestions || pendingSuggestionApplies.size) { return; }
            if (window._voiceSuggestionContext && !window._voiceSuggestionContext.isCurrent()) {
                showToast(t('safety.voice.suggestion_stale', 'The cast or book changed. Request current voice suggestions before applying.'), 'warning');
                return;
            }
            const snapshots = Object.fromEntries(Object.entries(window._voiceSuggestions)
                .map(([name, suggestion]) => [name, getSuggestionApplySnapshot(name, suggestion)]));
            const pending = Object.fromEntries(Object.entries(snapshots).map(([name, snapshot]) => [name, snapshot.submitted]));
            if (!Object.keys(pending).length) { return; }
            applyingAllSuggestions = true;
            try {
                syncSuggestionApplyButtons();
                const result = await postVoiceSuggestionApply('/api/suggest_voices/apply_bulk', {
                    cast: window._selectedCast || null, suggestions: pending,
                });
                if (!result) { return; }
                (result.warnings || []).forEach(warning => showToast(warning, 'warning', 10000));
                Object.entries(snapshots).forEach(([name, snapshot]) => {
                    if (!result.applied || result.applied.includes(name)) { snapshot.reconcile(); }
                });
                await loadCastLibrary();
                await loadVoices();
            } catch (e) {
                showActionError(t('safety.voice.apply_all_failed', 'Failed to apply suggestions'), e, t('safety.voice.apply_all_failed_recovery', 'Check the current character voices and cast library before applying the suggestions again.'));
            } finally {
                applyingAllSuggestions = false;
                syncSuggestionApplyButtons();
            }
        }

        function clearVoiceSuggestions() {
            window._voiceSuggestionGeneration = (window._voiceSuggestionGeneration || 0) + 1;
            window._voiceSuggestionContext = null;
            window._voiceSuggestions = Object.create(null);
            document.querySelectorAll('.voice-suggestion').forEach(b => b.remove());
            updateSuggestionToolbar();
            document.getElementById('suggest-status').textContent = '';
        }

        function updateSuggestionToolbar() {
            const remaining = Object.keys(window._voiceSuggestions).length;
            const show = remaining > 0 ? 'inline-block' : 'none';
            document.getElementById('btn-apply-all-suggestions').style.display = show;
            document.getElementById('btn-clear-suggestions').style.display = show;
            if (remaining === 0) {
                document.getElementById('suggest-status').innerHTML = '<i class="fas fa-check text-success me-1"></i>' + escapeHtml(t('voice.suggest.all_applied', 'All suggestions applied.'));
            }
        }

