        // Voice roster dropdowns: options are materialized only on interaction.
        const emptyVoiceRoster = [];
        let voiceRosterCache = null;
        let voiceRosterGeneration = 0;

        function ensureVoiceRosterCache() {
            const names = Array.isArray(window._voicesNames) ? window._voicesNames : emptyVoiceRoster;
            const book = window._voiceRosterBookToken || '';
            if (voiceRosterCache?.source === names && voiceRosterCache.book === book) { return voiceRosterCache; }
            const editorNames = [...new Set(names.map(name => (name || '').trim()).filter(Boolean))].sort((a, b) => a.localeCompare(b));
            voiceRosterCache = {source: names, names, nameSet: new Set(names), editorNames,
                editorSet: new Set(editorNames), book, generation: ++voiceRosterGeneration};
            return voiceRosterCache;
        }

        // One effective-alias rule for rendering: alias_of wins, legacy
        // alias is the fallback. Do not spread `alias_of || alias` elsewhere.
        // Canonical nonblank-string rule (DS3039): whitespace/non-string
        // values are ignored by the runtime, so they display as no alias.
        // Stored names/bytes are never normalized on read. A nonblank
        // self-alias is NOT ignored: get_resolved_speaker raises a cycle
        // ValueError for it, and that truth is preserved here.
        function getEffectiveVoiceAlias(config) {
            const alias = config?.alias_of || config?.alias || '';
            return (typeof alias === 'string' && alias.trim()) ? alias : '';
        }

        function renderInitialAliasOptions(voice) {
            const alias = getEffectiveVoiceAlias(voice.config);
            // Preserve a saved alias even when its target is no longer
            // an active roster speaker (DS3001): the select cannot
            // represent it from the roster alone, and omitting it would
            // make every unrelated autosave clear both alias keys.
            // A stored self-alias is likewise preserved visibly as a
            // selected invalid option (runtime cycle truth); normal
            // choices still exclude creating a new self-alias, and the
            // user clears it explicitly via None. Explicit None in the
            // collector still clears both keys.
            if (!(typeof alias === 'string' && alias.trim())) { return ''; }
            if (alias === voice.name) {
                return `<option value="${escapeHtml(alias)}" selected>${escapeHtml(t('voice.card.alias-invalid-self', '{name} (invalid self-alias)', {name: alias}))}</option>`;
            }
            return `<option value="${escapeHtml(alias)}" selected>${escapeHtml(alias)}</option>`;
        }

        function ensureVoiceRosterOptions(select) {
            const kind = select?.dataset?.voiceRoster;
            if (kind !== 'speaker' && kind !== 'alias') { return true; }
            const roster = ensureVoiceRosterCache();
            if (select.dataset.rosterBook !== roster.book
                    || (typeof currentBookFilename !== 'undefined' && currentBookFilename !== (window._voiceRosterFilename || ''))) { return false; }
            if (select.dataset.rosterGeneration === String(roster.generation)) { return true; }
            const self = kind === 'alias' ? select.closest('.voice-card')?.dataset.voice : null;
            const names = kind === 'alias' ? roster.names.filter(name => name !== self) : roster.editorNames;
            // A stored self-alias remains selected (invalid/stale
            // option) until explicitly cleared; it is never rewritten
            // to empty here. New choices still exclude self.
            const rawCurrent = select.value;
            const current = rawCurrent;
            const fragment = document.createDocumentFragment();
            const append = (value, label) => {
                const option = document.createElement('option');
                option.value = value; option.textContent = label; fragment.appendChild(option);
            };
            if (kind === 'alias') { append('', t('voice.card.alias-none', '-- None --')); }
            if (kind === 'speaker' && !current) { append('', t('core.editor.no-speaker-selected', '-- No speaker selected --')); }
            if (current && !names.includes(current)) {
                append(current, current === self
                    ? t('voice.card.alias-invalid-self', '{name} (invalid self-alias)', {name: current})
                    : t('core.editor.speaker-custom', '{name} (custom)', {name: current}));
            }
            for (const name of names) { append(name, name); }
            select.replaceChildren(fragment);
            select.value = current;
            select.dataset.rosterGeneration = String(roster.generation);
            return true;
        }

        function onVoiceRosterInteraction(event) {
            const select = event.target.closest?.('select[data-voice-roster]');
            if (!select || select.disabled) { return; }
            if (!ensureVoiceRosterOptions(select)) { event.preventDefault(); }
        }

        for (const id of ['voices-list', 'chunks-table-body']) {
            const container = document.getElementById(id);
            if (container && container.dataset.voiceRosterHandlers !== 'true') {
                for (const type of ['pointerdown', 'focusin', 'keydown']) {
                    container.addEventListener(type, onVoiceRosterInteraction);
                }
                container.dataset.voiceRosterHandlers = 'true';
            }
        }
        // End voice roster dropdowns.
