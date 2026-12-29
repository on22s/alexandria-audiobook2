        function collectVoiceConfig() {
            const cards = document.querySelectorAll('.voice-card');
            // Null-prototype maps: a script-supplied speaker named
            // "__proto__" (or constructor/toString/...) must become an OWN
            // serialized entry, not invoke the Object.prototype __proto__
            // setter and silently drop the assignment.
            const config = Object.create(null);
            const skippedDamaged = new Set();
            const editedCards = new Set();
            const modelsById = getLoraModelsById();
            const isLoRA = t => t === 'lora' || t === 'builtin_lora';

            cards.forEach(card => {
                const name = getVoiceCardKey(card);
                const metadata = getVoiceCardMetadata(card);
                const alias = card.querySelector('.alias-select') ? card.querySelector('.alias-select').value : '';
                const type = card.querySelector('.voice-type:checked')?.value;

                if (type === 'ensemble') {
                    config[name] = {
                        type: 'ensemble',
                        members: Array.from(card.querySelectorAll('.ensemble-member:checked')).map(cb => cb.value),
                        seed: "-1"
                    };
                } else if (type === 'custom') {
                    config[name] = {
                        type: 'custom',
                        voice: card.querySelector('.voice-select').value,
                        character_style: card.querySelector('.character-style').value,
                        seed: "-1"
                    };
                } else if (type === 'clone') {
                    config[name] = {
                        type: 'clone',
                        ref_text: card.querySelector('.ref-text').value,
                        ref_audio: card.querySelector('.ref-audio').value,
                        character_style: metadata.type === 'clone' ? (metadata.character_style || '') : '',
                        default_style: metadata.type === 'clone' ? (metadata.default_style || '') : '',
                        description: getVoiceCardDescription(card),
                        seed: "-1"
                    };
                } else if (type === 'builtin_lora') {
                    const adapterId = card.querySelector('.builtin-lora-select').value;
                    const adapterEntry = modelsById.get(adapterId);
                    // Preserve the stored path for the SAME asset when
                    // the catalog is unavailable/missing the entry
                    // (DS3002): an empty path would make the speaker
                    // unrenderable after any autosave. A real adapter
                    // replacement never inherits the old path.
                    const storedPath = (metadata.type === 'builtin_lora'
                        && (metadata.adapter_id || '') === adapterId
                        && typeof metadata.adapter_path === 'string') ? metadata.adapter_path : '';
                    config[name] = {
                        type: 'builtin_lora',
                        adapter_id: adapterId,
                        adapter_path: adapterEntry?.adapter_path || adapterEntry?.path || storedPath,
                        character_style: card.querySelector('.builtin-lora-style').value,
                        seed: "-1"
                    };
                } else if (type === 'lora') {
                    const adapterId = card.querySelector('.lora-adapter-select').value;
                    const adapterEntry = modelsById.get(adapterId);
                    const storedPath = (metadata.type === 'lora'
                        && (metadata.adapter_id || '') === adapterId
                        && typeof metadata.adapter_path === 'string') ? metadata.adapter_path : '';
                    config[name] = {
                        type: 'lora',
                        adapter_id: adapterId,
                        adapter_path: adapterEntry?.adapter_path || adapterEntry?.path || storedPath || (adapterId ? `lora_models/${adapterId}` : ''),
                        character_style: card.querySelector('.lora-character-style').value,
                        seed: "-1"
                    };
                } else if (type === 'design') {
                    config[name] = {
                        type: 'design',
                        description: card.querySelector('.design-description').value,
                        seed: "-1"
                    };
                } else {
                    // The page doesn't know the saved type, so the voice stays as it is saved (#3947).
                    config[name] = {...Object.fromEntries(getVoiceFormKeys('design').map(key => [key, metadata[key]])), seed: "-1"};
                }
                const presentation = card.querySelector('.voice-presentation');
                if (presentation) { config[name].voice_presentation = presentation.value.trim(); }
                // Explicitly clear aliases; omitted fields retain their saved values.
                config[name].alias_of = alias || null;
                const readyBox = card.querySelector('.voice-ready');
                if (readyBox) {
                    config[name].ready = !!readyBox.checked;
                }
                const preserved = { ...metadata };
                // Form fields describe the selected voice type; retain all
                // other server metadata without copying inactive voice inputs.
                // The narrator strategy is owned by its dedicated
                // endpoint (saveNarratorStrategy -> /api/narrator/strategy):
                // ordinary card saves must OMIT it so the guarded save's
                // exclude-unset merge preserves the server-acknowledged
                // value. Preserving it from _voicesByName here would
                // re-send the pre-ACK value (including drafts captured
                // while the strategy POST was in flight) and silently
                // revert the acknowledged strategy.
                for (const key of [...getVoiceFormKeys('design'), 'alias_of', 'ready', 'narrator_strategy']) {
                    delete preserved[key];
                }
                config[name] = { ...preserved, ...config[name], seed: String(card.querySelector('.voice-seed')?.value ?? metadata.seed ?? config[name].seed).trim() || "-1" };
                // Adapter pin seam (DS3047): on an apparent type/id
                // change, OMIT the pin entirely so the guarded save's
                // canonical omitted-pin helper (manifest-resolved
                // identity) decides preserve-vs-clear. Sending an
                // explicit null here would bypass that decision and
                // unpin a renamed same-asset adapter. The preserved
                // metadata P must not be sent on a true replacement
                // either, hence the delete (not a null assignment).
                // Same type+id keeps the preserved pin byte-identically.
                const oldType = (metadata.type === undefined || metadata.type === null || metadata.type === '') ? 'custom' : metadata.type;
                const newType = config[name].type || '';
                if ((isLoRA(oldType) || isLoRA(newType)) && (oldType !== newType || (metadata.adapter_id || '') !== (config[name].adapter_id || ''))) {
                    delete config[name].adapter_generation_sha256;
                }
                // A voice that nobody edited stays as it is saved. The page writes some values in another
                // form (seed 7 as "7", no style as ""), and that alone would reset the finished audio
                // (#3674). After an edit the page's values count until the next redraw, because an edit
                // that was saved and then undone has to be saved again.
                // The server refuses every save of a character with damaged saved data, so there
                // an undone edit was never saved.
                const base = window._voicesByName?.[card.dataset.voice]?.config;
                const refused = isVoiceSaveRefused(base);
                const old = metadata.default_style;
                const hasOldStyle = old || base?.default_style;
                const hiddenStyle = type === 'lora' && !refused && !config[name].character_style.trim();
                // A card with an unknown type shows no voice, only the seed of a state version.
                const shown = type ? config[name] : card.querySelector('.voice-seed') ? {seed: config[name].seed} : {};
                const voiceUnedited = (refused || !card.dataset.voiceEdited) && isSavedVoiceShown(metadata, shown);
                if (voiceUnedited) {
                    for (const key of getVoiceFormKeys(type)) {
                        delete config[name][key];
                        // A save replaces a whole state version, so that one carries its saved values.
                        if (card.dataset.version) { config[name][key] = metadata[key]; }
                    }
                } else {
                    card.dataset.voiceEdited = '1';
                    // An older book has a preset's style in default_style, and the renderer uses that while
                    // character_style is empty. The server keeps a field that the page doesn't send, so an
                    // emptied style empties the old one too (#3948). A state also gets its character's.
                    if (type === 'custom') {
                        if (!config[name].character_style.trim()) {
                            if (hasOldStyle) { config[name].default_style = ''; }
                        } else if (typeof old === 'string' && (!card.dataset.version || oldType === 'custom')) {
                            // A retyped preset keeps its own fallback, even in a whole state replacement (#4484).
                            config[name].default_style = old;
                        }
                    }
                }
                // A LoRA edit uses only the visible style. Also repair a trained voice saved with a
                // hidden fallback, without rewriting its seed or other untouched fields (#4460).
                if (hasOldStyle && (hiddenStyle || (!voiceUnedited && isLoRA(type)))) {
                    config[name].default_style = '';
                }
                const detailsUnedited = (refused || !card.dataset.detailsEdited)
                    && isCardNonVoiceUnchanged(card, metadata, alias, presentation, readyBox);
                if (!detailsUnedited) { card.dataset.detailsEdited = '1'; }
                const cardUnedited = voiceUnedited && detailsUnedited;
                if (!cardUnedited) { editedCards.add(name); }
                if (cardUnedited) {
                    if (!Object.prototype.hasOwnProperty.call(metadata, 'voice_presentation')) {
                        delete config[name].voice_presentation;
                    }
                    if (!card.dataset.version
                            && !Object.prototype.hasOwnProperty.call(metadata, 'alias_of')
                            && !Object.prototype.hasOwnProperty.call(metadata, 'alias')) {
                        delete config[name].alias_of;
                    }
                    if (!Object.prototype.hasOwnProperty.call(metadata, 'ready')) {
                        delete config[name].ready;
                    }
                }
                // A state version is saved as a whole, whatever its saved voices look like.
                if (card.dataset.version) { return; }
                if (cardUnedited && !isCardMetadataSendable(metadata)) {
                    skippedDamaged.add(name);
                } else {
                    config[name] = getSendableVoiceEntry(config[name]);
                }
            });
            const merged = Object.create(null);
            cards.forEach(card => {
                const name = card.dataset.voice;
                if (!card.dataset.version) {
                    const key = getVoiceCardKey(card);
                    if (skippedDamaged.has(key)) { return; }
                    merged[name] = config[key];
                }
            });
            cards.forEach(card => {
                if (!card.dataset.version) { return; }
                const name = card.dataset.voice;
                const key = getVoiceCardKey(card);
                const fields = config[key];
                fields.description ??= getVoiceCardDescription(card);
                delete fields.alias_of;
                const metadata = getVoiceCardMetadata(card);
                // Pending cards must not become generated voices merely by rendering.
                const source = window._voicesByName?.[name]?.persona_states?.find(state => state.version_id === card.dataset.version);
                if (!metadata.persona_state || (source && source.current !== true)) { return; }
                if (!merged[name]) {
                    if (skippedDamaged.has(name) && !editedCards.has(key)) { return; }
                    merged[name] = getSendableVoiceEntry({...(window._voicesByName?.[name]?.config || {})});
                }
                merged[name].versions = {...(merged[name].versions || {}), [card.dataset.version]: fields};
            });
            return merged;
        }

        function isPlainVoiceObject(value) {
            return !!value && typeof value === 'object' && !Array.isArray(value);
        }

        function hasUnsendableVoiceCandidates(metadata) {
            if (!metadata || !Object.prototype.hasOwnProperty.call(metadata, 'candidates') || metadata.candidates === undefined) {
                return false;
            }
            if (!Array.isArray(metadata.candidates)) {
                return true;
            }
            return metadata.candidates.some(item => !isPlainVoiceObject(item));
        }

        // The rule of _has_damaged_candidates in routers/voices.py.
        function hasDamagedVoiceCandidates(entry) {
            const saved = entry?.candidates;
            return !!saved && !Array.isArray(saved) && (typeof saved !== 'object' || Object.keys(saved).length > 0);
        }

        // The save route takes a list of objects only. An empty list for damaged saved voices makes it
        // refuse the save and name the character (#3866). A list with a bad row is left out and stays as saved.
        // So does a timeline or a voice type that the route can't take. The route itself refuses an edit of a
        // character with a damaged timeline, and names the character (#3949).
        function getSendableVoiceEntry(entry) {
            const sent = {...entry};
            if (hasUnsendableVoiceCandidates(entry)) {
                delete sent.candidates;
                if (hasDamagedVoiceCandidates(entry)) { sent.candidates = []; }
            }
            for (const key of Object.keys(getVoiceTimelineRules())) {
                if (!isVoiceTimelineSendable(entry, key)) { delete sent[key]; }
            }
            if (typeof entry.type !== 'string') { delete sent.type; }
            return sent;
        }

        // Damaged saved voices, a damaged timeline or another damaged field. A list of saved voices with a
        // bad row can be saved, and so can a card whose timeline or type is only left out of the save.
        function isVoiceSaveRefused(entry) {
            const {candidates, style_timeline, version_timeline, ...rest} = entry || {};
            return hasDamagedVoiceCandidates(entry) || hasDamagedVoiceTimelines(entry) || !isCardMetadataSendable(rest);
        }

        // The field that each kind of change sets. The save route limits the length of a version_id.
        function getVoiceTimelineRules() {
            return {style_timeline: {field: 'character_style'}, version_timeline: {field: 'version_id', limit: 80}};
        }

        function hasDamagedVoiceTimelines(entry) {
            return Object.keys(getVoiceTimelineRules()).some(key => hasDamagedVoiceTimeline(entry, key));
        }

        // Damage that no edit can read: the rule of _get_stored_timeline in rudeus_voice_timeline.py.
        // Python's int() reads the line numbers there. It takes U+0085 as a space but not U+FEFF, and
        // 4300 digits at most.
        function hasDamagedVoiceTimeline(entry, key) {
            const points = entry?.[key] ?? [];
            const {field} = getVoiceTimelineRules()[key];
            // Unicode lists the ten digits of a script in a row and starts with the zero.
            const isZeroDigit = digit => {
                let before = 0;
                while (/\p{Nd}/u.test(String.fromCodePoint(digit.codePointAt(0) - before - 1))) { before += 1; }
                return before % 10 === 0;
            };
            const isLineNumber = value => {
                if (typeof value !== 'string') { return Number.isInteger(value) && value >= 0; }
                const [, sign, number] = /^(?:[^\S\ufeff]|\x85)*([+-]?)(\p{Nd}+(?:_\p{Nd}+)*)(?:[^\S\ufeff]|\x85)*$/u.exec(value) ?? [];
                const digits = Array.from((number ?? '').replaceAll('_', ''));
                return digits.length > 0 && digits.length <= 4300 && (sign !== '-' || digits.every(isZeroDigit));
            };
            return !Array.isArray(points) || points.some(point => point !== null
                && (typeof point !== 'object' || Array.isArray(point) || typeof (point[field] ?? '') !== 'string'
                    || !isLineNumber(point.from_index === undefined ? 0 : point.from_index)));
        }

        // The route also refuses these in a request: VoiceVersionPoint in rudeus_voice_schemas.py and
        // normalize_anchor_uid in timeline_anchors.py, whose str.strip() also drops U+001C to U+001F.
        // A card that is saved with them is not damaged.
        function isVoiceTimelineSendable(entry, key) {
            const {field, limit} = getVoiceTimelineRules()[key];
            const isText = (value, most) => typeof value === 'string' && value !== '' && Array.from(value).length <= most;
            return !hasDamagedVoiceTimeline(entry, key) && (entry?.[key] ?? []).every(point => {
                const {[field]: value, from_uid: uid} = point ?? {};
                return (!limit || (value ?? null) === null || isText(value, limit))
                    && ((uid ?? null) === null || (isText(uid, 128) && !/^(?:[^\S\ufeff]|[\x1c-\x1f\x85])|(?:[^\S\ufeff]|[\x1c-\x1f\x85])$/.test(uid)));
            });
        }

        function isCardMetadataSendable(metadata) {
            if (hasUnsendableVoiceCandidates(metadata)) {
                return false;
            }
            if (Object.prototype.hasOwnProperty.call(metadata, 'versions') && metadata.versions !== undefined) {
                if (!isPlainVoiceObject(metadata.versions) || Object.values(metadata.versions).some(v => !isPlainVoiceObject(v))) {
                    return false;
                }
            }
            for (const key of Object.keys(getVoiceTimelineRules())) {
                if (!isVoiceTimelineSendable(metadata, key)) { return false; }
            }
            if (Object.prototype.hasOwnProperty.call(metadata, 'adapter_generation_sha256')
                    && metadata.adapter_generation_sha256 !== null && metadata.adapter_generation_sha256 !== undefined) {
                if (typeof metadata.adapter_generation_sha256 !== 'string' || !/^[0-9a-f]{64}$/.test(metadata.adapter_generation_sha256)) {
                    return false;
                }
            }
            for (const key of ['persona_status', 'voice_status']) {
                if (Object.prototype.hasOwnProperty.call(metadata, key) && metadata[key] !== undefined && typeof metadata[key] !== 'string') {
                    return false;
                }
            }
            for (const key of ['active_version', 'active_candidate', 'age_group']) {
                if (Object.prototype.hasOwnProperty.call(metadata, key) && metadata[key] !== null && metadata[key] !== undefined && typeof metadata[key] !== 'string') {
                    return false;
                }
            }
            return true;
        }

        function isCardNonVoiceUnchanged(card, metadata, alias, presentation, readyBox) {
            if (presentation) {
                // As the one-line box shows it: no line breaks, and a number as text.
                const savedPresentation = String(metadata.voice_presentation || '').replace(/[\r\n]/g, '').trim();
                if (presentation.value.trim() !== savedPresentation) {
                    return false;
                }
            }
            if (!card.dataset.version && card.querySelector('.alias-select')) {
                const rawAlias = metadata.alias_of || metadata.alias || '';
                const savedAlias = (typeof rawAlias === 'string' && rawAlias.trim()) ? rawAlias : '';
                if ((alias || '') !== savedAlias) {
                    return false;
                }
            }
            if (readyBox && !!readyBox.checked !== !!metadata.ready) {
                return false;
            }
            const persona = card.querySelector('.voice-type:checked')?.value === 'clone' ? card.querySelector('.persona-description') : null;
            const getLines = value => String(value ?? '').replace(/\r\n?/g, '\n').replace(/^\n/, '');
            if (persona && getLines(persona.value) !== getLines(metadata.description)) {
                return false;
            }
            return true;
        }

        // The fields that make a card's voice. Only Voice Design speaks its description.
        function getVoiceFormKeys(type) {
            return ['type', 'voice', 'character_style', 'default_style', 'seed', 'ref_audio', 'ref_text',
                'adapter_id', 'adapter_path', 'members', ...(type === 'design' ? ['description'] : [])];
        }

        // Does the card show the voice that is saved? The page shows no value as '' (no seed as -1), a
        // number as text, two lines as one, a preset's old default_style as its style, and ensemble
        // members in script order. A saved value that cannot be rendered or shown (an empty seed or
        // adapter path, no preset name, a member who left the book) is not the one on the card.
        function isSavedVoiceShown(saved, shown) {
            const getText = value => String(value ?? '').replace(/[\r\n]/g, '');
            const getMembers = value => JSON.stringify([...new Set(value)].sort());
            const voice = {...saved, type: (saved.type === undefined || saved.type === null || saved.type === '') ? 'custom' : saved.type};
            if (voice.type === 'custom') { voice.character_style ||= voice.default_style; }
            return getVoiceFormKeys(shown.type).filter(key => key in shown).every(key => {
                if (key === 'seed') { return String(voice.seed === undefined ? -1 : voice.seed) === shown.seed; }
                if (key === 'members') { return Array.isArray(voice.members) && getMembers(voice.members) === getMembers(shown.members); }
                return getText(voice[key]) === getText(shown[key]);
            });
        }

        function onVoiceReadyChange(box) {
            const card = box.closest('.voice-card');
            if (card) {
                card.dataset.ready = box.checked ? '1' : '0';
                card.classList.toggle('border-success', box.checked);
                const summary = card.querySelector?.('.voice-next-step');
                if (summary) {
                    if (box.checked) { setUiMessage(summary, 'voices.essential.ready', 'Ready is explicitly selected. Review persona and voice approvals separately.'); }
                    else { setUiMessage(summary, 'voices.essential.next', 'Next: pick a voice, listen, then mark Ready.'); }
                }
            }
            renderReadyCount();
            onToggleHideReady();
        }

        function renderReadyCount() {
            const el = document.getElementById('voices-ready-count');
            if (!el) {
                return;
            }
            const cards = document.querySelectorAll('.voice-card');
            const ready = Array.from(cards).filter(c => c.dataset.ready === '1').length;
            el.textContent = cards.length ? t('voice.ready.count', '{ready} / {total} ready', {ready, total: cards.length}) : '';
        }

        function onToggleHideReady() {
            const hide = !!document.getElementById('voices-hide-ready')?.checked;
            const filter = document.getElementById('voices-state-filter')?.value || 'all';
            document.querySelectorAll('.voice-card').forEach(card => {
                const states = card.dataset.hasStates === '1';
                const filtered = (filter === 'states' && !states) || (filter === 'single' && states);
                card.style.display = filtered || (hide && card.dataset.ready === '1') ? 'none' : '';
            });
            const groups = new Set(Array.from(document.querySelectorAll('.voice-card'))
                .map(card => card.closest?.('.voice-character-group')).filter(Boolean));
            groups.forEach(group => {
                group.style.display = Array.from(group.querySelectorAll('.voice-card')).every(card => card.style.display === 'none') ? 'none' : '';
            });
        }

        let _voiceStatusClearTimer = null;
        const voiceDraftPrefix = 'alexandria.voice-draft.v1.';
        let _voiceDraftRecord = null;
        let _voiceDraftStorageError = null;
        let _voiceRecoveryDrafts = [];

        function saveVoiceDraftRecord(record) {
            try {
                const value = JSON.stringify(record);
                window.localStorage.setItem(record.key, value);
                if (window.localStorage.getItem(record.key) !== value) { throw new Error(t('safety.voice.draft_storage', 'Draft storage did not retain the edit.')); }
                _voiceDraftStorageError = null;
                return true;
            } catch (error) {
                _voiceDraftStorageError = error;
                return false;
            }
        }

        function removeVoiceDraftRecord(record) {
            try {
                // Another tab may have recovered this draft; only remove our exact version.
                if (window.localStorage.getItem(record.key) === JSON.stringify(record)) {
                    window.localStorage.removeItem(record.key);
                }
            } catch (error) {
                _voiceDraftStorageError = error;
            }
        }

        function enqueueVoiceDraft(voices, recovered = null) {
            const key = _voiceDraftRecord?.key || voiceDraftPrefix +
                (window.crypto?.randomUUID?.() || Date.now() + '-' + Math.random().toString(36).slice(2));
            const record = { version: 1, key, book_token: _voiceSaveSnapshot.book_token,
                revision: _voiceSaveSnapshot.revision, book_id: _voiceSaveSnapshot.book_id || '',
                generation: (_voiceDraftRecord?.generation || 0) + 1,
                voices: JSON.parse(JSON.stringify(voices)), updated: new Date().toISOString() };
            _voiceDraftRecord = record;
            // Synchronous storage precedes the debounce timer and any network request.
            saveVoiceDraftRecord(record);
            voiceSaveQueue.enqueue({ book_token: record.book_token, voices: record.voices,
                draft_generation: record.generation, recovered });
        }

        function renderVoiceDrafts() {
            const panel = document.getElementById('voice-save-drafts');
            if (!panel) { return; }
            _voiceRecoveryDrafts = [];
            let invalid = false;
            try {
                const storage = window.localStorage;
                for (let index = 0; index < storage.length; index++) {
                    const key = storage.key(index);
                    if (!key?.startsWith(voiceDraftPrefix) || key === _voiceDraftRecord?.key) { continue; }
                    try {
                        const record = JSON.parse(storage.getItem(key));
                        if (record.version !== 1 || record.key !== key || !/^[0-9a-f]{64}$/.test(record.book_token) ||
                            !/^[0-9a-f]{64}$/.test(record.revision) || !record.voices || Array.isArray(record.voices) ||
                            typeof record.voices !== 'object') { throw new Error(t('safety.voice.draft_invalid', 'Invalid saved voice draft')); }
                        _voiceRecoveryDrafts.push(record);
                    } catch (error) { invalid = true; }
                }
                panel.innerHTML = _voiceRecoveryDrafts.map((record, index) => {
                    const matches = record.book_token === _voiceSaveSnapshot?.book_token;
                    return `<div class="alert alert-warning"><strong>${escapeHtml(t('voice.draft.title', 'Unsaved voice draft'))}</strong> ${escapeHtml(record.book_id || t('voice.draft.unnamed-book', 'unnamed book'))} · ${escapeHtml(record.updated || '')}
                        <details><summary>${escapeHtml(t('voice.draft.view-edits', 'View saved edits'))}</summary><pre class="text-wrap">${escapeHtml(JSON.stringify(record.voices, null, 2))}</pre></details>
                        ${matches ? `<button type="button" class="btn btn-sm btn-warning" onclick="recoverVoiceDraft(${index})">${escapeHtml(t('voice.draft.recover', 'Recover edits'))}</button>` : escapeHtml(t('voice.draft.load-original', 'Load the original book version to recover this draft.'))}
                        <button type="button" class="btn btn-sm btn-link" onclick="discardStoredVoiceDraft(${index})">${escapeHtml(t('voice.draft.discard', 'Discard draft'))}</button></div>`;
                }).join('') + (invalid ? '<div class="alert alert-danger">' + escapeHtml(t('safety.voice.draft_unreadable', 'A saved voice draft could not be read. It has been retained in browser storage.')) + '</div>' : '');
            } catch (error) {
                _voiceDraftStorageError = error;
                panel.textContent = t('safety.voice.draft_storage_unavailable', 'Browser draft storage is unavailable. Keep this tab open until voice edits are saved.');
            }
        }

        async function recoverVoiceDraft(index) {
            const record = _voiceRecoveryDrafts[index];
            if (!record || voiceSaveQueue.isDirty() || window._voiceCollectError) { showToast(t('voice.draft.save-first', 'Save or discard current edits before recovering a draft.'), 'warning'); return; }
            const localRevision = voiceSaveQueue.getRevision();
            const snapshot = _voiceSaveSnapshot;
            if (!snapshot || record.book_token !== snapshot.book_token) { showToast(t('voice.draft.load-before', 'Load the original book version before recovering these edits.'), 'warning'); return; }
            if (record.revision !== snapshot.revision) {
                showToast(t('safety.voice.draft_changed', 'Saved voices have changed since this draft. View the saved edits and copy the changes you want into the current voices; the draft has been retained.'), 'warning');
                return;
            }
            if (!await showConfirm(t('safety.voice.draft_recover_title', 'Recover these voice edits?{content}', {content: '\n' + JSON.stringify(record.voices, null, 2)}), {title: t('voice.draft.recover.title', 'Recover saved voice draft?'), actionLabel: t('voice.draft.recover.action', 'Recover edits'), danger: false})) { return; }
            if (voiceSaveQueue.getRevision() !== localRevision || _voiceSaveSnapshot !== snapshot) {
                showToast(t('safety.voice.draft_voices_changed', 'Voices changed during recovery. The draft has been retained.'), 'warning'); return;
            }
            // This page put damaged timelines in its drafts before #3949, and the save route takes none.
            const voices = JSON.parse(JSON.stringify(record.voices));
            for (const entry of Object.values(voices)) {
                for (const key of Object.keys(entry ?? {}).filter(name => /^(?:style|version)_timeline$/.test(name))) {
                    if (!isVoiceTimelineSendable(entry, key)) { delete entry[key]; }
                }
            }
            enqueueVoiceDraft(voices, record);
            try { await flushVoiceSaves(); await loadVoices(); }
            catch (error) { showActionError(t('safety.voice.draft_recovery_failed', 'Voice draft recovery failed'), error, t('safety.voice.draft_recovery_recovery', 'The draft is retained. Check the current book and saved voices before recovering the draft again.'), 'warning'); }
        }

        async function discardStoredVoiceDraft(index) {
            const record = _voiceRecoveryDrafts[index];
            if (!record || !await showConfirm(formatUiSafetyText('safety.voice.draft_discard_title', 'Discard this saved voice draft?{content}', {content: '\n' + JSON.stringify(record.voices, null, 2)}), {title: t('voice.draft.discard.title', 'Discard saved voice draft?'), actionLabel: t('voice.draft.discard.action', 'Discard draft'), danger: true})) { return; }
            removeVoiceDraftRecord(record);
            renderVoiceDrafts();
        }

        const voiceSaveQueue = createSerializedSaveQueue({
            delay: 800,
            guardAmbiguous: true,
            write: async draft => {
                // Owned pre-send binding guard: provably no request is
                // sent, so mark it definitely-not-sent (never a server
                // refusal or an unknown outcome). The generic queue
                // classification honors only this explicit marker.
                if (!_voiceSaveSnapshot || _voiceSaveSnapshot.book_token !== draft.book_token) {
                    const presend = new Error(t('safety.voice.presend_changed', 'The active book changed before this voice save was sent. Nothing was sent; your unsaved voice edits were retained.'));
                    presend.voiceSaveNotSent = true;
                    throw presend;
                }
                const result = await API.post('/api/voice_config/save', {
                    revision: _voiceSaveSnapshot.revision,
                    book_token: draft.book_token,
                    voices: draft.voices,
                }, {timeoutMs: 60000});
                if (result.book_token !== draft.book_token || !/^[0-9a-f]{64}$/.test(result.revision)) {
                    throw new Error(t('safety.voice.save_unconfirmed', 'The voice save could not be confirmed. Your edits were retained.'));
                }
                const prevRevision = _voiceSaveSnapshot.revision;
                syncVoiceSaveSeedRepair(prevRevision, draft.book_token, result);
                window.refreshEditorForVoiceChange?.();
                if (draft.recovered) { removeVoiceDraftRecord(draft.recovered); }
                if (_voiceDraftRecord?.generation === draft.draft_generation) {
                    removeVoiceDraftRecord(_voiceDraftRecord);
                    _voiceDraftRecord = null;
                } else if (_voiceDraftRecord) {
                    _voiceDraftRecord = { ..._voiceDraftRecord, revision: result.revision };
                    saveVoiceDraftRecord(_voiceDraftRecord);
                }
            },
            onDirty: () => {
                clearTimeout(_voiceStatusClearTimer);
                const statusEl = document.getElementById('voice-save-status');
                if (statusEl) { statusEl.textContent = _voiceDraftStorageError ? t('voice.save.unsaved_no_storage', 'unsaved — browser draft unavailable; keep this tab open') : t('voice.save.unsaved', 'unsaved — draft retained in this browser'); }
            },
            onSaved: () => {
                if (window._voiceCollectError) { return; }  // the latest edits are not in this save
                const statusEl = document.getElementById('voice-save-status');
                if (statusEl) {
                    statusEl.innerHTML = _voiceDraftStorageError ? escapeHtml(t('voice.save.draft_cleanup_failed', 'saved — browser draft cleanup failed')) : '<i class="fas fa-check text-success me-1"></i>' + escapeHtml(t('voice.save.saved', 'saved'));
                    if (!_voiceDraftStorageError) { _voiceStatusClearTimer = setTimeout(() => { statusEl.innerHTML = ''; }, 4000); }
                }
            },
            onError: error => {
                if (window._voiceCollectError) { return; }  // keep the no-draft collect failure visible
                showVoiceSaveFailure(error, t('safety.voice.save_recovery', 'Your edits are retained in this browser. Use Discard edits and reload in Voices to reconcile; do not retry blindly.'));
            },
        });

        function showVoiceSaveFailure(error, recovery) {
            console.error('Failed to save voice config:', error);
            const statusEl = document.getElementById('voice-save-status');
            if (statusEl) {
                // Surface the specific blocked-unknown / not-sent /
                // retained-draft reason through the existing
                // action/error formatter (original detail and cause
                // preserved); unknown vs no-write distinctions stay
                // in the underlying error itself. If the formatter
                // is unavailable in this slice context, fall back to
                // the raw detail rather than replacing the error.
                let detail;
                try {
                    detail = getActionErrorMessage(t('voice.save.failed', 'Voice save failed'), error, recovery);
                } catch (_formatterError) {
                    detail = t('safety.voice.save_failed_fallback', 'Voice save failed. Details: {detail} Your edits retained in this browser; use Discard edits and reload in Voices to reconcile.', {detail: (error && (error.message || error.detail)) || t('voice.save.failed', 'Voice save failed')});
                }
                let escaped;
                try {
                    escaped = escapeHtml(detail);
                } catch (_escapeError) {
                    escaped = String(detail).replaceAll('&', '&amp;').replaceAll('<', '&lt;');
                }
                statusEl.innerHTML = `<i class="fas fa-times text-danger me-1"></i>${escaped} <button type="button" class="btn btn-link btn-sm" onclick="discardVoiceEditsAndReload()">${escapeHtml(t('voice.discard.button', 'Discard edits and reload'))}</button>`;
            }
        }

        function saveVoicesDebounced() {
            if (window._singleVoiceApplying) {
                showToast(t('safety.voice.single_applying', 'A book-wide voice change is being saved; card edits are paused until Voices refreshes.'), 'warning');
                return;
            }
            if (document.querySelectorAll('.voice-card').length === 0) { return; }
            if (!_voiceSaveSnapshot) {
                showToast(t('safety.voice.wait_load', 'Wait for voices to finish loading before editing them.'), 'warning');
                return;
            }
            let voices;
            // While the cards can't be read, no save and no draft holds the latest edits, so a flush
            // refuses, as after a save that failed (#3947).
            try {
                voices = collectVoiceConfig();
                window._voiceCollectError = null;
            } catch (error) {
                window._voiceCollectError = error;
                clearTimeout(_voiceStatusClearTimer);
                showVoiceSaveFailure(error, t('safety.voice.collect_recovery', 'Your latest edits are not saved, and no draft holds them. Copy the text that you want to keep, then use Discard edits and reload.'));
                return;
            }
            enqueueVoiceDraft(voices);
        }

        // Ordinary implicit flushes refuse an ambiguous outcome at the
        // queue seam (DS3014); only an explicit retry reconciles it,
        // alongside the existing Discard-edits-and-reload recovery.
        async function flushVoiceSaves(options = {}) {
            await voiceSaveQueue.flush(options);
            if (window._voiceCollectError) { throw window._voiceCollectError; }
        }

        async function discardVoiceEditsAndReload() {
            if (!await showConfirm(formatUiSafetyText('safety.voice.discard_all', 'Discard all unsaved voice edits and reload the saved voices?'), {title: t('voice.discard.title', 'Discard unsaved voice edits?'), actionLabel: t('voice.discard.action', 'Discard edits'), danger: true})) { return; }
            try {
                await voiceSaveQueue.discard();
                window._voiceCollectError = null;
                if (_voiceDraftRecord) { removeVoiceDraftRecord(_voiceDraftRecord); _voiceDraftRecord = null; }
                await loadVoices();
            } catch (error) {
                showActionError(t('voice.reload_failed', 'Voice reload failed'), error, t('safety.voice.reload_recovery', 'Check the current book and saved voices before retrying. Review any unsaved edits shown in Voices.'), 'warning');
            }
        }

        // pagehide is best-effort; the synchronous draft is the reload/closure safety net.
        window.addEventListener('pagehide', () => { flushVoiceSaves().catch(error => { reportBrowserFailure('save_pagehide', error); }); });
        window.addEventListener('beforeunload', event => {
            if (voiceSaveQueue.isDirty() || window._voiceCollectError) { event.preventDefault(); event.returnValue = ''; }
        });

        // Auto-save on any change inside the voices list
        document.getElementById('voices-list').addEventListener('change', () => {
            saveVoicesDebounced();
        });
        document.getElementById('voices-list').addEventListener('input', () => {
            saveVoicesDebounced();
        });

        restoreVoiceReviewVisibility();

        // Defer early navigation and model-picker listeners until classic
        // scripts finish loading so slow networks cannot trigger activateTab()
        // or refreshLlmModels() before later core or sibling bindings exist.
        function _runWhenScriptsReady(fn) {
            if (typeof document !== 'undefined' && document.readyState === 'loading'
                    && typeof document.addEventListener === 'function') {
                document.addEventListener('DOMContentLoaded', fn, { once: true });
                return;
            }
            fn();
        }
        _runWhenScriptsReady(bindTabNavigationListeners);
        _runWhenScriptsReady(bindLlmModelPickerListeners);

