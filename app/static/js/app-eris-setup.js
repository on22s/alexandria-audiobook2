        // --- Setup Tab ---

        // --- LLM model picker: ask the Base URL what it serves ---
        let llmModelRequestSequence = 0;
        async function refreshLlmModels() {
            const hint = document.getElementById('llm-model-hint');
            const list = document.getElementById('llm-model-options');
            const baseUrl = document.getElementById('llm-url').value.trim();
            const sequence = ++llmModelRequestSequence;
            const mode = currentLlmMode;
            let profile;
            const isCurrent = () => {
                if (sequence !== llmModelRequestSequence || mode !== currentLlmMode) { return false; }
                try { return !profile || JSON.stringify(profile) === JSON.stringify(getEditedLlmProfile()); }
                catch (e) { return false; }
            };
            if (!baseUrl) { hint.textContent = t('setup.llm.models.base-url-first', 'Set the Base URL first.'); return; }
            hint.textContent = t('setup.llm.models.fetching', 'Fetching model list...');
            try {
                profile = getEditedLlmProfile();
                const r = await API.post('/api/llm/models', profile);
                if (!isCurrent()) { return; }
                list.innerHTML = '';
                (r.models || []).forEach(id => {
                    const opt = document.createElement('option');
                    opt.value = id;
                    list.appendChild(opt);
                });
                if (r.error) {
                    hint.textContent = t('setup.llm.models.error', 'Could not list models: {error}', {error: r.error});
                } else if (pluralForm(r.models.length) === 'one') {
                    hint.textContent = t('setup.llm.models.available-one', '{count} model available - start typing to pick one.', {count: r.models.length});
                } else if (r.models.length) {
                    hint.textContent = t('setup.llm.models.available', '{count} models available - start typing to pick one.', {count: r.models.length});
                } else {
                    hint.textContent = t('setup.llm.models.none', 'Server reports no models loaded.');
                }
            } catch (e) {
                if (isCurrent()) { hint.textContent = t('setup.llm.models.error', 'Could not list models: {error}', {error: e.message}); }
            }
        }
        function bindLlmModelPickerListeners() {
            document.getElementById('llm-model-refresh').addEventListener('click', refreshLlmModels);
            document.getElementById('llm-model').addEventListener('focus', () => {
                if (!document.getElementById('llm-model-options').children.length) { refreshLlmModels(); }
            });
        }
        function toggleLlmKeyVisibility() {
            const input = document.getElementById('llm-key');
            const visible = input.type === 'password';
            input.type = visible ? 'text' : 'password';
            llmKeyToggle.textContent = visible ? t('setup.llm.key.hide', 'Hide key') : t('setup.llm.llm-key-toggle.button', 'Show key');
            llmKeyToggle.setAttribute('aria-pressed', String(visible));
        }
        const llmKeyToggle = document.getElementById('llm-key-toggle');
        llmKeyToggle.disabled = false;

        function toggleTTSMode() {
            window.applyTtsCapabilityGuidance?.();
        }

        function toggleSubBatchFields() {
            const enabled = document.getElementById('sub-batch-enabled').checked;
            ['sub-batch-min-group', 'sub-batch-ratio-group', 'sub-batch-max-items-group'].forEach(id => {
                document.getElementById(id).style.display = enabled ? '' : 'none';
            });
        }

        async function autoConfigureSettings() {
            const btn = document.getElementById('btn-auto-configure');
            // The authored icon and the data-i18n span are never replaced: the
            // span's key switches to the busy label and back, so applyUiCatalog
            // can repaint the button in whatever locale is active afterwards
            // (#2016). Same helper every other keyed node uses (Rule 15).
            const label = btn.querySelector('[data-i18n]');
            const icon = btn.querySelector('i');
            // Capture the authored icon once per button: a request that starts
            // while an older one is still detecting would otherwise record the
            // spinner as the class to restore.
            const iconClass = btn._autoConfigureIconClass ?? (btn._autoConfigureIconClass = icon ? icon.className : '');
            const request = {};
            btn._autoConfigureRequest = request;
            const snapshot = getAutoSettingsSnapshot();
            const isCurrent = () => btn._autoConfigureRequest === request;
            btn.disabled = true;
            if (icon) { icon.className = 'fas fa-spinner fa-spin me-1'; }
            if (label) { setUiMessage(label, 'setup.auto-config.detecting', 'Detecting…'); }

            try {
                const stats = await API.get('/api/system/stats');
                if (!isCurrent()) { return; }
                if (getAutoSettingsSnapshot() !== snapshot) {
                    showToast(t('setup.auto-config.settings-changed', 'The TTS settings changed during detection. Your edits were kept; review them before running Auto-Configure again.'), 'warning');
                    return;
                }
                const { settings, summary } = _computeAutoSettings(stats);
                _applyAutoSettings(settings);

                const banner = document.getElementById('auto-config-banner');
                document.getElementById('auto-config-msg').innerHTML =
                    '<i class="fas fa-check-circle me-1 text-success"></i>' + (settings.ttsMode === 'external'
                        ? uiMessageMarkup('setup.auto-config.suggested-external', 'Suggested settings: {summary}. External TTS selected: start a compatible TTS server and enter its URL below before generating audio. Review the TTS settings below, then click Save to apply.', {summary})
                        : uiMessageMarkup('setup.auto-config.suggested', 'Suggested settings: {summary}. Review the TTS settings below, then click Save to apply.', {summary}));
                banner.style.display = '';
                banner.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
            } catch (e) {
                if (isCurrent()) {
                    showActionError(t('setup.auto-config.failed', 'Hardware detection failed'), e,
                        t('setup.auto-config.failed-recovery', 'Review the hardware details and TTS settings before trying Auto-Configure again.'));
                }
            } finally {
                if (isCurrent()) {
                    btn.disabled = false;
                    if (icon) { icon.className = iconClass; }
                    if (label) { setUiMessage(label, 'setup.header.auto-configure', 'Auto-Configure'); }
                }
            }
        }

        function getAutoSettingsFields() {
            return {
                ttsMode: ['tts-mode', 'value'], parallelWorkers: ['parallel-workers', 'value'],
                compileCodec: ['compile-codec', 'checked'], batchGroupByType: ['batch-group-by-type', 'checked'],
                subBatchEnabled: ['sub-batch-enabled', 'checked'], subBatchMinSize: ['sub-batch-min-size', 'value'],
                subBatchRatio: ['sub-batch-ratio', 'value'], subBatchMaxItems: ['sub-batch-max-items', 'value'],
            };
        }

        function getAutoSettingsSnapshot() {
            return JSON.stringify(Object.entries(getAutoSettingsFields()).map(([key, [id, property]]) =>
                [key, document.getElementById(id)[property]]));
        }

        function _computeAutoSettings(stats) {
            // get_gpu_stats() falls back to rocm-smi for VRAM totals even when torch
            // can't use the GPU (gpu_mismatch), so stats.gpu can be populated with a
            // real, large total_gb in exactly the case where generation will actually
            // run on CPU. Treat that the same as "no usable GPU" here - otherwise this
            // confidently configures high parallelism/local mode for a GPU that's
            // sitting there unused, which is worse than the safe CPU-tier defaults.
            const gpuUsable = !!stats.gpu && !stats.gpu_mismatch;
            const vram = gpuUsable ? stats.gpu.total_gb : 0;
            const gpuName = stats.gpu_name || null;
            const ramGb = stats.ram_gb || null;

            let tier, settings;

            // Tier boundaries and maxItems calibrated from tts_vram_benchmark.py on RX 9070 XT (17.1 GB):
            // Model footprint: 4.18 GB. Peak VRAM per batch: 4-item→7.3 GB, 8-item→9.6 GB, 16-item→11.8 GB.
            // RTF: 4→2.3x, 8→3.5x (sweet spot), 12→2.8x, 16→2.9x, 24→2.7x (length-ratio caps at ~13 anyway).
            if (!gpuUsable || vram < 5) {
                // Model alone needs ~4.2 GB; under 5 GB it may not load reliably.
                // Same safe settings whether there's truly no GPU or one that's
                // physically present but unusable by torch (gpu_mismatch) - only
                // the label differs, so the two cases share one branch instead of
                // two copies of an identical settings object.
                tier = stats.gpu_mismatch
                    ? 'GPU detected but unusable by torch (wrong build) - selecting External TTS'
                    : 'No GPU / insufficient VRAM';
                settings = { ttsMode: 'external', parallelWorkers: 1, compileCodec: false,
                    batchGroupByType: false, subBatchEnabled: true, subBatchMinSize: 4,
                    subBatchRatio: 5, subBatchMaxItems: 4 };
            } else if (vram < 8) {
                // 5–8 GB: model fits (~4.2 GB) but headroom is tight; long chunks peak ~7.3 GB total
                tier = `Low VRAM (${vram.toFixed(1)} GB)`;
                settings = { ttsMode: 'local', parallelWorkers: 1, compileCodec: false,
                    batchGroupByType: true, subBatchEnabled: true, subBatchMinSize: 4,
                    subBatchRatio: 5, subBatchMaxItems: 4 };
            } else if (vram < 12) {
                // 8–12 GB: ~4–8 GB headroom; 6-item batches peak ~8 GB total (safe)
                tier = `Mid VRAM (${vram.toFixed(1)} GB)`;
                settings = { ttsMode: 'local', parallelWorkers: 1, compileCodec: false,
                    batchGroupByType: true, subBatchEnabled: true, subBatchMinSize: 4,
                    subBatchRatio: 5, subBatchMaxItems: 6 };
            } else if (vram < 20) {
                // 12–20 GB: 8-item batches peak ~9.6 GB total — best measured RTF (3.5x)
                // parallelWorkers is the fast-batch size in local mode. On the RX 9070 XT
                // (2026-10-12, #1113) 4 rendered a chapter in 502 s vs ~650 s at 2, peak
                // VRAM 76% vs 44%, same Whisper word recall, and passed a listening check.
                tier = `High VRAM (${vram.toFixed(1)} GB)`;
                settings = { ttsMode: 'local', parallelWorkers: 4, compileCodec: false,
                    batchGroupByType: true, subBatchEnabled: true, subBatchMinSize: 4,
                    subBatchRatio: 5, subBatchMaxItems: 8 };
            } else if (vram < 30) {
                // 20–30 GB: 16-item batches peak ~11.8 GB total — comfortable headroom
                tier = `Large VRAM (${vram.toFixed(1)} GB)`;
                settings = { ttsMode: 'local', parallelWorkers: 2, compileCodec: false,
                    batchGroupByType: true, subBatchEnabled: true, subBatchMinSize: 4,
                    subBatchRatio: 5, subBatchMaxItems: 16 };
            } else {
                // 30+ GB: length-ratio splitter will cap practical batch size anyway
                tier = `Enthusiast VRAM (${vram.toFixed(1)} GB)`;
                settings = { ttsMode: 'local', parallelWorkers: 4, compileCodec: false,
                    batchGroupByType: true, subBatchEnabled: true, subBatchMinSize: 4,
                    subBatchRatio: 5, subBatchMaxItems: 24 };
            }

            const parts = [tier];
            if (gpuName) { parts.push(gpuName); }
            if (ramGb) { parts.push(`${Math.round(ramGb)} GB RAM`); }
            if (stats.cpu_count) { parts.push(`${stats.cpu_count} CPU threads`); }
            const summary = parts.join(' · ');

            return { settings, summary };
        }

        function _applyAutoSettings(s) {
            for (const [key, [id, property]] of Object.entries(getAutoSettingsFields())) {
                document.getElementById(id)[property] = s[key];
            }
            toggleTTSMode();
            toggleSubBatchFields();
        }

        // Local/Remote LLM profile state. Each mode keeps its own base_url/key/model
        // so switching the toggle never clobbers the other location's settings.
        let llmProfiles = { local: {base_url:'', api_key:'local', model_name:''},
                            remote: {base_url:'', api_key:'local', model_name:''} };
        let currentLlmMode = 'local';
        let savedLlmMode = 'local';   // last-saved llm_mode; drives the "Active:" badge
        // Server-computed lmstudio_settings.is_active_llm_remote(config)
        // for the ACTIVE (saved) config - reflects llm_mode/base_url drift
        // that a bare `currentLlmMode === 'remote'` check would miss. Updated
        // from /api/config's response on load and after a successful save.
        let currentIsRemote = false;
        let failoverIsRemote = false;   // server-computed: llm_failover on AND the other profile is remote
        // #2119: the server decides whether a saved No removes the GPU lock.
        // Install the notice with the form, before workbench starts its config GET.
        const llmGpuPlacement = {
            endpoints: {}, edits: {local: 0, remote: 0}, baseline: {},
            applySaved(config, baseline) {
                if (baseline) { this.baseline = baseline; }
                this.endpoints = {};
                // A status-only GET may describe another tab's save. Keep just
                // the destinations for which the server actually issued a notice.
                if (config && config.llm_mode === this.baseline.mode) {
                    for (const mode of ['local', 'remote']) {
                        const profile = config['llm_' + mode];
                        if (config.llm_local_address_marked_off_gpu?.[mode] === true
                                && profile?.on_this_gpu === false && (profile.transport ?? 'http') === 'http'
                                && typeof profile.base_url === 'string') {
                            this.endpoints[mode] = getLlmPlacementEndpoint(profile.base_url);
                        }
                    }
                }
                renderLlmGpuPlacementNotice();
            }
        };
        window.llmGpuPlacement = llmGpuPlacement;

        // Save trims HTTP addresses and supplies /v1. Compare destination
        // identity in that form even when the input keeps its original spelling.
        function getLlmPlacementEndpoint(url) {
            // Match Python str.strip() in _normalize_openai_base_url.
            const whitespace = /[\p{White_Space}\u001c-\u001f]/u;
            let start = 0;
            let end = url.length;
            while (start < end && whitespace.test(url[start])) { start++; }
            while (start < end && whitespace.test(url[end - 1])) { end--; }
            const endpoint = url.slice(start, end).replace(/\/+$/, '');
            return endpoint && !endpoint.endsWith('/v1') ? endpoint + '/v1' : endpoint;
        }

        function renderLlmGpuPlacementNotice() {
            const notice = document.querySelector('#llm-gpu-placement-notice');
            if (!notice) { return; }
            const mode = document.querySelector('#llm-mode').value;
            notice.hidden = !(llmGpuPlacement.edits[mode] === llmGpuPlacement.baseline[mode]
                && document.querySelector('#llm-on-this-gpu').value === 'false'
                && document.querySelector('#llm-transport').value === 'http'
                && llmGpuPlacement.endpoints[mode] === getLlmPlacementEndpoint(document.querySelector('#llm-url').value));
        }

        function onLlmGpuPlacementEdit(event) {
            if (event.target.matches('#llm-url, #llm-on-this-gpu, #llm-transport')) {
                llmGpuPlacement.edits[document.querySelector('#llm-mode').value]++;
            }
            renderLlmGpuPlacementNotice();
        }

        document.querySelector('#config-form').addEventListener('input', onLlmGpuPlacementEdit);
        document.querySelector('#config-form').addEventListener('change', onLlmGpuPlacementEdit);

        let promptPresets = [];
        let activePromptPreset = 'michel2_full';
        let configSavePending = false;
        const passPromptPresets = {pass1: [], pass3: [], cast: [], pass1_compact: [], pass3_gaps: [], pass3_directed: [], review: [], persona: [], voice_design: []};
        const activePassPromptPreset = {pass1: 'default', pass3: 'default', cast: 'default', pass1_compact: 'default', pass3_gaps: 'default', pass3_directed: 'default', review: 'default', persona: 'default', voice_design: 'default'};
        const passPromptDefaults = {
            pass1: {system_prompt: '', user_prompt: ''},
            pass3: {system_prompt: '', user_prompt: ''},
            cast: {whole_book_prompt: '', incremental_prompt: ''},
            pass1_compact: {system_prompt: '', user_prompt: ''},
            pass3_gaps: {system_prompt: '', user_prompt: ''},
            pass3_directed: {system_prompt: '', user_prompt: ''},
            review: {system_prompt: '', user_prompt: ''},
            persona: {system_prompt: '', user_prompt: ''},
            voice_design: {system_prompt: '', user_prompt: ''}
        };
        // Runs read these families' texts from prompts.*, not from the selected preset.
        const activePassTextKeys = {
            review: {system_prompt: 'review_system_prompt', user_prompt: 'review_user_prompt'},
            persona: {system_prompt: 'persona_system_prompt', user_prompt: 'persona_user_prompt'},
            voice_design: {system_prompt: 'voice_design_system_prompt', user_prompt: 'persona_advanced_prompt'}
        };

        function promptBoxes() {
            return {
                system_prompt: document.getElementById('system-prompt').value,
                user_prompt: document.getElementById('user-prompt').value,
                example: document.getElementById('prompt-example').value,
            };
        }

        function passPromptFields(pass) {
            if (pass === 'cast') { return {system: 'cast-whole-book-prompt', user: 'cast-incremental-prompt'}; }
            if (pass === 'voice_design') { return {system: 'voice_design-system-prompt', user: 'persona-advanced-prompt'}; }
            return {system: `${pass}-system-prompt`, user: `${pass}-user-prompt`};
        }

        function getPromptEditorBoxes(pass) {
            if (pass === 'attribution') { return promptBoxes(); }
            const fields = passPromptFields(pass);
            if (pass === 'cast') { return {whole_book_prompt: document.getElementById(fields.system).value,
                incremental_prompt: document.getElementById(fields.user).value}; }
            return {system_prompt: document.getElementById(fields.system).value,
                user_prompt: document.getElementById(fields.user).value};
        }

        function setPromptEditorBoxes(pass, boxes) {
            const fields = pass === 'attribution' ? {system: 'system-prompt', user: 'user-prompt'} : passPromptFields(pass);
            document.getElementById(fields.system).value = pass === 'cast' ? boxes.whole_book_prompt : boxes.system_prompt;
            document.getElementById(fields.user).value = pass === 'cast' ? boxes.incremental_prompt : boxes.user_prompt;
            if (pass === 'attribution') { document.getElementById('prompt-example').value = boxes.example; }
        }

        // Active text and its preset can have different line endings. Compare as
        // the textarea displays them, but preserve each saved string separately.
        let savedPromptTexts = {};
        function normalizePromptText(text) {
            return (text ?? '').replace(/\r\n?/g, '\n');
        }

        function getActivePromptText(key, id) {
            const value = document.getElementById(id).value;
            const saved = savedPromptTexts[key];
            return typeof saved === 'string' && normalizePromptText(value) === normalizePromptText(saved) ? saved : value;
        }

        function isPassPromptFieldUnchanged(pass, key, value, preset, defaults) {
            const shown = normalizePromptText(value);
            const saved = normalizePromptText(preset?.[key]);
            if (shown === (saved || normalizePromptText(defaults[key]))) { return true; }
            if (preset && shown === saved) { return true; }
            return !preset && pass === 'voice_design' && key === 'system_prompt' && !value.trim();
        }

        function getPromptPresetEdits(pass, preset, defaults, boxes = getPromptEditorBoxes(pass)) {
            const edits = Object.entries(boxes).filter(([key, value]) =>
                !isPassPromptFieldUnchanged(pass, key, value, preset, defaults));
            if (!edits.length) { return null; }
            // A new copy needs every field. Keep untouched fields of a saved preset verbatim.
            return preset && !preset.builtin ? Object.fromEntries(edits) : boxes;
        }

        function getPresetForSave(pass, current, name, description, submitted) {
            const fields = current && !current.builtin && current.name === name.trim()
                ? {...current, ...getPromptPresetEdits(pass, current, passPromptDefaults[pass] || {}, submitted)}
                : submitted;
            return {...fields, name: name.trim(), description: description.trim()};
        }

        function getPassPromptPresetPayload(pass) {
            const own = passPromptPresets[pass].map(preset => ({...preset}));
            const active = activePassPromptPreset[pass];
            const preset = own.find(item => item.name === active);
            const edits = getPromptPresetEdits(pass, preset, passPromptDefaults[pass]);
            if (!edits) { return {active, own}; }
            const name = preset?.name || 'default (edited)';
            const edited = {...preset, name, ...edits};
            const index = own.findIndex(item => item.name === name);
            if (index >= 0) { own[index] = edited; } else { own.push(edited); }
            return {active: name, own};
        }

        const pendingPromptPresetSwitches = new Set();

        async function onPromptPresetChange(pass, index) {
            const attribution = pass === 'attribution';
            const presets = attribution ? promptPresets : passPromptPresets[pass];
            const active = attribution ? activePromptPreset : activePassPromptPreset[pass];
            const select = document.getElementById(attribution ? 'prompt-preset-select' : `${pass}-prompt-preset-select`);
            const previousIndex = presets.findIndex(preset => preset.name === active);
            select.value = String(previousIndex);
            if (pendingPromptPresetSwitches.has(pass)) { return; }
            if (configSavePending) {
                showToast(t('setup.prompts.save-pending', 'Wait for the configuration save before switching prompt presets.'), 'warning');
                return;
            }
            const target = presets[index];
            if (attribution && !target) { return; }
            const defaults = attribution ? {} : passPromptDefaults[pass];
            const edited = getPromptPresetEdits(pass, presets[previousIndex], defaults);
            pendingPromptPresetSwitches.add(pass);
            try {
                if (edited) {
                    const snapshot = getPromptPresetEditorSnapshot(pass);
                    const defaultSnapshot = JSON.stringify(defaults);
                    if (!await showConfirm(`Switch to prompt preset "${target?.name || 'Default'}"? This replaces the current prompt text. Discard your unsaved prompt edits?`, {title: 'Replace edited prompt?', actionLabel: 'Switch preset', danger: true})) { return; }
                    if (snapshot !== getPromptPresetEditorSnapshot(pass)
                        || defaultSnapshot !== JSON.stringify(attribution ? {} : passPromptDefaults[pass])) {
                        showToast(t('setup.prompts.switch-changed', 'The prompt edits or presets changed. Review them before switching.'), 'warning');
                        return;
                    }
                }
                select.value = String(index);
                if (attribution) { applyPromptPreset(index); }
                else { applyPassPromptPreset(pass, index); }
            } catch (error) {
                console.error('Prompt preset switch failed:', error);
                showToast(t('setup.prompts.switch-unconfirmed', 'Could not confirm the preset switch. Your prompt edits were kept; try again.'), 'error');
            } finally {
                pendingPromptPresetSwitches.delete(pass);
            }
        }

        function renderPassPromptPresets(pass, presets, activeName, keepSavedText = false) {
            const own = Array.isArray(presets) ? presets.map(preset => ({...preset})) : [];
            const savedText = keepSavedText && pass in activePassTextKeys
                && (activeName === 'default' || !own.some(preset => preset.name === activeName)) ? getPromptEditorBoxes(pass) : null;
            const names = new Set(own.map(preset => preset.name));
            for (const preset of own) {
                if (preset.name !== 'default') { continue; }
                let name = 'default (user)';
                let suffix = 2;
                while (names.has(name)) { name = `default (user ${suffix++})`; }
                names.add(name);
                preset.name = name;
                if (activeName === 'default') { activeName = name; }
                showToast(t('setup.prompts.default-renamed', 'The {pass} user preset "default" is now "{name}" to keep it separate from the checked-in prompt. Save configuration to retain this name.', {pass, name}), 'warning');
            }
            passPromptPresets[pass] = own;
            activePassPromptPreset[pass] = activeName || 'default';
            const select = document.getElementById(`${pass}-prompt-preset-select`);
            if (!select) { return; }
            select.replaceChildren();
            const defaultOption = document.createElement('option');
            defaultOption.value = '-1';
            defaultOption.textContent = t('setup.prompts.default-option', 'Default (checked-in prompt)');
            select.appendChild(defaultOption);
            passPromptPresets[pass].forEach((preset, index) => {
                const option = document.createElement('option');
                option.value = String(index);
                option.textContent = preset.name;
                select.appendChild(option);
            });
            select.onchange = () => onPromptPresetChange(pass, Number(select.value));
            const index = passPromptPresets[pass].findIndex(p => p.name === activePassPromptPreset[pass]);
            select.value = index >= 0 ? String(index) : '-1';
            applyPassPromptPreset(pass, index);
            if (savedText) { setPromptEditorBoxes(pass, savedText); }
        }

        function applyPassPromptPreset(pass, index) {
            window.invalidateSetupPreview?.();
            const preset = passPromptPresets[pass][index];
            const defaults = passPromptDefaults[pass];
            setPromptEditorBoxes(pass, Object.fromEntries(Object.keys(defaults).map(key => [key, preset?.[key] || defaults[key]])));
            activePassPromptPreset[pass] = preset?.name || 'default';
        }

        function getPassPromptPresetNameError(name) {
            return name.trim() === 'default' ? t('setup.prompts.reserved-name', 'The name "default" is reserved for the checked-in prompt.') : '';
        }

        window.savePassPromptPreset = async (pass) => {
            const snapshot = getPromptPresetEditorSnapshot(pass);
            const values = await showPresetEditor({title: pass === 'cast'
                    ? t('setup.prompts.save-cast-title', 'Save cast prompt preset') : pass === 'pass1'
                    ? t('setup.prompts.save-pass1-title', 'Save Step 1 prompt preset')
                    : pass === 'pass3' ? t('setup.prompts.save-pass3-title', 'Save Step 3 prompt preset')
                    : pass === 'review' ? t('setup.prompts.save-review-title', 'Save review prompt preset')
                    : pass === 'persona' ? t('setup.prompts.save-persona-title', 'Save persona prompt preset')
                    : pass === 'voice_design' ? t('setup.prompts.save-voice-design-title', 'Save Voice Design prompt preset')
                    : t('setup.prompts.save-experimental-title', 'Save experimental prompt preset'),
                name: activePassPromptPreset[pass] === 'default' ? '' : activePassPromptPreset[pass],
                validateName: getPassPromptPresetNameError});
            if (!values) { return; }
            if (getPromptPresetEditorSnapshot(pass) !== snapshot) {
                showToast(t('setup.prompts.changed', 'The prompt or preset selection changed. Review it before saving a preset.'), 'warning');
                return;
            }
            const {name, description} = values;
            const nameError = getPassPromptPresetNameError(name);
            if (nameError) { showToast(nameError, 'warning'); return; }
            const submitted = getPromptEditorBoxes(pass);
            const current = passPromptPresets[pass].find(item => item.name === activePassPromptPreset[pass]);
            const preset = getPresetForSave(pass, current, name, description, submitted);
            const presets = passPromptPresets[pass].map(item => ({...item}));
            const index = presets.findIndex(p => p.name === preset.name);
            if (index >= 0) { presets[index] = preset; } else { presets.push(preset); }
            try {
                await persistPromptPresets({prompts: {[`${pass}_preset`]: preset.name, [`${pass}_prompt_presets`]: presets}},
                    () => applyPromptPresetSave(pass, presets, preset.name, submitted));
                showToast(pass === 'cast' ? t('setup.prompts.saved-cast', 'Cast prompt preset saved.') : pass === 'pass1'
                    ? t('setup.prompts.saved-pass1', 'Step 1 prompt preset saved.')
                    : pass === 'pass3' ? t('setup.prompts.saved-pass3', 'Step 3 prompt preset saved.')
                    : pass === 'review' ? t('setup.prompts.saved-review', 'Review prompt preset saved.')
                    : pass === 'persona' ? t('setup.prompts.saved-persona', 'Persona prompt preset saved.')
                    : pass === 'voice_design' ? t('setup.prompts.saved-voice-design', 'Voice Design prompt preset saved.')
                    : t('setup.prompts.saved-experimental', 'Experimental prompt preset saved.'), 'success');
            } catch (e) { showActionError(t('setup.prompts.save-error', 'Could not save prompt preset'), e, t('setup.prompts.save-error-recovery', 'Review the preset name and saved preset list before trying Save preset again. Your prompt fields remain available.')); }
        };

        const pendingPromptPresetDeletions = new Set();

        function getPromptPresetEditorSnapshot(pass) {
            const attribution = pass === 'attribution';
            return JSON.stringify({
                selected: attribution ? selectedPromptPreset()?.name : activePassPromptPreset[pass],
                presets: attribution ? promptPresets : passPromptPresets[pass],
                editor: getPromptEditorBoxes(pass),
            });
        }

        async function applyConfirmedPromptPresetDeletion(pass, message, remove) {
            if (pendingPromptPresetDeletions.has(pass)) { return; }
            pendingPromptPresetDeletions.add(pass);
            const snapshot = getPromptPresetEditorSnapshot(pass);
            try {
                if (!await showConfirm(message, {title: 'Delete prompt preset?', actionLabel: 'Delete preset and save Setup', danger: true})) { return; }
                if (getPromptPresetEditorSnapshot(pass) !== snapshot) {
                    showToast(t('setup.prompts.delete-changed', 'The preset selection or prompt edits changed. Review them before deleting.'), 'warning');
                    return;
                }
                await remove();
            } finally {
                pendingPromptPresetDeletions.delete(pass);
            }
        }

        window.deletePassPromptPreset = async (pass) => {
            const presets = passPromptPresets[pass].map(item => ({...item}));
            const index = presets.findIndex(p => p.name === activePassPromptPreset[pass]);
            if (index < 0) { showToast(t('setup.prompts.select-first', 'Select a saved preset first.'), 'warning'); return; }
            try {
                await applyConfirmedPromptPresetDeletion(pass,
                    `Delete preset "${presets[index].name}" and switch the active ${pass} prompt to the checked-in default? This also saves your current Setup settings.`, async () => {
                        presets.splice(index, 1);
                        const submitted = getPromptEditorBoxes(pass);
                        // The boxes still hold the deleted preset's text; send the text they show next.
                        const texts = Object.fromEntries(Object.entries(activePassTextKeys[pass] || {})
                            .map(([key, field]) => [field, passPromptDefaults[pass][key]]));
                        await persistPromptPresets({prompts: {...texts, [`${pass}_preset`]: 'default', [`${pass}_prompt_presets`]: presets}},
                            () => applyPromptPresetSave(pass, presets, 'default', submitted));
                        showToast(t('setup.prompts.deleted', 'Prompt preset deleted.'), 'success');
                    });
            } catch (e) {
                showActionError(t('setup.prompts.delete-failed', 'Could not delete prompt preset'), e, t('setup.prompts.delete-recovery', 'Review the saved preset list to check whether it was deleted before trying Delete again.'));
            }
        };

        function selectedPromptPreset() {
            const select = document.getElementById('prompt-preset-select');
            return promptPresets[Number(select?.value)] || null;
        }

        function renderPromptPresets(presets, activeName) {
            promptPresets = Array.isArray(presets) ? presets : [];
            const select = document.getElementById('prompt-preset-select');
            if (!select) { return; }
            select.replaceChildren();
            const builtins = document.createElement('optgroup');
            builtins.label = 'Built-in (measured; names as in RECIPES.md)';
            const mine = document.createElement('optgroup');
            mine.label = 'Your presets';
            promptPresets.forEach((preset, index) => {
                const option = document.createElement('option');
                option.value = String(index);
                option.textContent = preset.builtin
                    ? `${preset.name} - ${preset.description || ''}`
                    : `${preset.name} (${preset.variant || 'default'})`;
                (preset.builtin ? builtins : mine).appendChild(option);
            });
            select.appendChild(builtins);
            if (mine.childElementCount) { select.appendChild(mine); }
            select.onchange = () => onPromptPresetChange('attribution', Number(select.value));
            let index = promptPresets.findIndex(p => p.name === (activeName || activePromptPreset));
            if (index < 0) { index = promptPresets.findIndex(p => p.name === 'michel2_full'); }
            if (index < 0 && promptPresets.length) { index = 0; }
            if (index >= 0) {
                select.value = String(index);
                applyPromptPreset(index);
            }
        }

        function applyPromptPreset(index) {
            window.invalidateSetupPreview?.();
            const preset = promptPresets[index];
            if (!preset) { return; }
            activePromptPreset = preset.name;
            const variant = preset.variant || 'default';
            document.getElementById('system-prompt').value = preset.system_prompt || '';
            document.getElementById('user-prompt').value = preset.user_prompt || '';
            document.getElementById('prompt-example').value = preset.example || '';
            document.getElementById('prompt-example-block').hidden = variant !== 'michel2_shot';
            document.getElementById('prompt-preset-description').textContent = preset.description || '';
            document.getElementById('prompt-preset-variant-badge').textContent = t('setup.prompts.shape', 'shape: {variant}', {variant});
            const hint = document.getElementById('user-prompt-hint');
            if (['default', 'aliases', 'incremental', 'continuity'].includes(variant)) {
                setUiMessage(hint, 'setup.prompts.user-prompt.template-hint', '(a template: the pipeline fills {roster} and {batch})', {roster: '{roster}', batch: '{batch}'});
            } else {
                setUiMessage(hint, 'setup.prompts.user-prompt.passage-hint', '(the pipeline adds the ROSTER line and the marked PASSAGE around it)');
            }
            document.getElementById('prompt-preview-panel').hidden = true;
        }

        // What the save sends: the active preset by name plus the user's own
        // presets. Editing a built-in's text on screen becomes a new preset
        // "<name> (edited)" so the built-in stays what RECIPES measured.
        function promptPresetPayload() {
            const preset = selectedPromptPreset();
            let active = preset ? preset.name : 'default';
            const own = promptPresets.filter(p => !p.builtin).map(p => ({...p}));
            const edits = preset && getPromptPresetEdits('attribution', preset, {});
            if (edits) {
                if (preset.builtin) {
                    const edited = {name: `${preset.name} (edited)`, description: `Edited copy of ${preset.name}`,
                        variant: preset.variant || 'default', ...edits, builtin: false};
                    const at = own.findIndex(p => p.name === edited.name);
                    if (at >= 0) { own[at] = edited; } else { own.push(edited); }
                    active = edited.name;
                } else {
                    const at = own.findIndex(p => p.name === preset.name);
                    if (at >= 0) { own[at] = {...own[at], ...edits}; }
                }
            }
            return {active, own};
        }

        async function saveConfigPayload(payload, onSaved = null) {
            if (configSavePending) { throw new Error('Wait for the current configuration save to finish.'); }
            window.invalidateSetupPreview?.();
            configSavePending = true;
            const submittedPlacement = {mode: payload.llm_mode, ...window.llmGpuPlacement?.edits};
            const controls = Array.from(document.getElementById('config-form')?.querySelectorAll?.('[data-config-save-action]') || [])
                .map(button => ({button, disabled: button.disabled}));
            controls.forEach(({button}) => { button.disabled = true; });
            const saveButtons = ['config-save-button', 'config-save-button-top']
                .map(id => document.getElementById(id)).filter(Boolean)
                .map(button => ({button, label: button.innerHTML}));
            saveButtons.forEach(({button}) => { button.innerHTML = t('designer.save.saving', 'Saving…'); });
            const status = document.getElementById('config-save-status');
            if (status) { status.textContent = t('setup.config.saving-status', 'Saving configuration…'); }
            try {
                await API.post('/api/config', payload);
                if (payload?.prompts) { savedPromptTexts = payload.prompts; }
                if (payload && payload.tts && typeof payload.tts.mode === 'string') {
                    window.setTtsSavedMode?.(payload.tts.mode);
                }
                if (status) { status.textContent = t('setup.config.saved', 'Configuration saved.'); }
                try {
                    // The mode and edit counts belong to the submitted form.
                    window.llmGpuPlacement?.applySaved(null, submittedPlacement);
                    renderReviewLabelsOnlyPointer();
                    if (onSaved) { await onSaved(); }
                } catch (error) {
                    console.debug('Configuration saved, but saved UI feedback failed', error);
                    if (status) { status.textContent = t('setup.config.saved-status-unavailable', 'Configuration saved, but the saved status could not be displayed completely. Your form fields are kept. Reload to view the saved settings before making further changes.'); }
                }
            } catch (error) {
                if (status) { status.textContent = t('setup.config.save-unconfirmed', 'Save was not confirmed. Your form fields are kept. Review the error and current saved settings before trying again.'); }
                throw error;
            } finally {
                configSavePending = false;
                controls.forEach(({button, disabled}) => { button.disabled = disabled; });
                saveButtons.forEach(({button, label}) => { button.innerHTML = label; });
            }
        }

        function applyPromptPresetSave(pass, presets, active, submitted) {
            const current = getPromptEditorBoxes(pass);
            if (pass === 'attribution') { renderPromptPresets(presets, active); }
            else { renderPassPromptPresets(pass, presets, active); }
            if (JSON.stringify(current) !== JSON.stringify(submitted)) {
                setPromptEditorBoxes(pass, current);
            }
        }

        async function persistPromptPresets(overrides, onSaved) {
            syncCurrentLlmProfile();
            const workers = Math.max(1, parseInt(document.getElementById('parallel-workers').value, 10) || 2);
            const payload = buildConfigPayload(workers);
            payload.prompts = {...payload.prompts, ...overrides.prompts};
            if (overrides.prompt_presets) { payload.prompt_presets = overrides.prompt_presets; }
            await saveConfigPayload(payload, async () => {
                // The preset callback owns the editor. The full Setup payload also
                // saved both LLM profiles, so refresh their server-reported status.
                savedConfigPromptSnapshot = null;
                try { await onSaved(); }
                finally { await refreshSavedConfigFeedback(true); }
            });
        }

        async function reloadPromptPresets(activeName, savedConfig = null, editorSnapshot = getPromptPresetEditorSnapshot('attribution')) {
            const config = savedConfig || await API.get('/api/config');
            if (!Array.isArray(config.prompt_presets)) { throw new Error('Saved prompt preset list is unavailable'); }
            if (editorSnapshot !== getPromptPresetEditorSnapshot('attribution')) { return false; }
            const savedPreset = config.prompts && config.prompts.attribution_preset;
            const legacyVariant = config.generation && config.generation.three_pass_attribute_prompt_variant;
            const hasPreset = name => typeof name === 'string' && name
                && (!config.prompt_presets.length || config.prompt_presets.some(preset => preset && preset.name === name));
            activePromptPreset = activeName
                || (hasPreset(savedPreset) ? savedPreset : (hasPreset(legacyVariant) ? legacyVariant : 'michel2_full'));
            renderPromptPresets(config.prompt_presets, activePromptPreset);
            return true;
        }

        let savedConfigRefreshPending = false;
        let savedConfigRefreshRequest = 0;
        let savedConfigPromptSnapshot = null;
        let maxPauseMs = null;
        async function refreshSavedConfigFeedback(afterSave = false) {
            if (savedConfigRefreshPending && !afterSave) { return; }
            const request = ++savedConfigRefreshRequest;
            const promptSnapshot = savedConfigPromptSnapshot;
            const placementBaseline = window.llmGpuPlacement?.baseline;
            const status = document.getElementById('config-refresh-status');
            const retry = document.getElementById('config-refresh-retry');
            savedConfigRefreshPending = true;
            retry.disabled = true;
            status.textContent = t('setup.config.refreshing', 'Configuration saved. Refreshing saved status…');
            try {
                const config = await API.get('/api/config');
                if (request !== savedConfigRefreshRequest) { return; }
                if (!config || !['local', 'remote'].includes(config.llm_mode)) { throw new Error('Saved profile status is unavailable'); }
                currentIsRemote = !!config.is_remote;
                failoverIsRemote = !!config.failover_is_remote;
                savedLlmMode = config.llm_mode;
                renderActiveLlmModeBadge();
                if (placementBaseline === window.llmGpuPlacement?.baseline) {
                    window.llmGpuPlacement?.applySaved(config);
                }
                renderConfigWarnings(config);
                const refreshed = promptSnapshot === null || await reloadPromptPresets(undefined, config, promptSnapshot);
                if (request !== savedConfigRefreshRequest) { return; }
                status.textContent = refreshed ? ''
                    : t('setup.config.saved-but-edits-kept', 'Configuration saved. Your later prompt edits were kept, so the saved preset list was not reloaded. Review your edits before saving again.');
                retry.hidden = true;
            } catch (error) {
                if (request !== savedConfigRefreshRequest) { return; }
                console.debug('Saved configuration refresh failed', error);
                status.textContent = t('setup.config.refresh-failed', 'Configuration saved, but saved profile or preset status could not be refreshed. Your current fields are kept. Check that Alexandria is running, then retry the status refresh; this does not save again.');
                retry.hidden = false;
            } finally {
                if (request === savedConfigRefreshRequest) {
                    savedConfigRefreshPending = false;
                    retry.disabled = false;
                }
            }
        }

        window.savePromptPreset = async () => {
            const current = selectedPromptPreset();
            const snapshot = getPromptPresetEditorSnapshot('attribution');
            const values = await showPresetEditor({title: t('setup.prompts.save-attribution-title', 'Save attribution prompt preset'),
                name: current && !current.builtin ? current.name : '',
                description: current?.description || '',
                validateName: name => promptPresets.some(p => p.builtin && p.name === name)
                    ? t('setup.prompts.builtin-name-taken', 'That name belongs to a built-in prompt; choose another.') : ''});
            if (!values) { return; }
            if (getPromptPresetEditorSnapshot('attribution') !== snapshot) {
                showToast(t('setup.prompts.changed', 'The prompt or preset selection changed. Review it before saving a preset.'), 'warning');
                return;
            }
            const {name, description} = values;
            const submitted = promptBoxes();
            const preset = {...getPresetForSave('attribution', current, name, description, submitted),
                variant: (current && current.variant) || 'default', builtin: false};
            const presets = promptPresets.map(item => ({...item}));
            const existing = presets.findIndex(p => !p.builtin && p.name === preset.name);
            if (existing >= 0) { presets[existing] = preset; }
            else { presets.push(preset); }
            try {
                await persistPromptPresets({prompts: {attribution_preset: preset.name}, prompt_presets: presets.filter(item => !item.builtin)},
                    () => applyPromptPresetSave('attribution', presets, preset.name, submitted));
                showToast(t('setup.prompts.saved-attribution', 'Prompt preset saved and selected.'), 'success');
            } catch (e) { showActionError(t('setup.prompts.save-error', 'Could not save prompt preset'), e, t('setup.prompts.save-error-recovery', 'Review the preset name and saved preset list before trying Save preset again. Your prompt fields remain available.')); }
        };

        window.deletePromptPreset = async () => {
            const preset = selectedPromptPreset();
            if (!preset || preset.builtin) { showToast(t('setup.prompts.builtin-undeletable', 'Built-in prompts cannot be deleted.'), 'warning'); return; }
            try {
                await applyConfirmedPromptPresetDeletion('attribution',
                    `Delete preset "${preset.name}" and switch the active attribution prompt to "michel2_full"? This also saves your current Setup settings.`, async () => {
                        const presets = promptPresets.filter(p => p !== preset).map(item => ({...item}));
                        const submitted = promptBoxes();
                        const next = presets.find(item => item.name === 'michel2_full');
                        // The box still holds the deleted preset's text; send the text it shows next.
                        await persistPromptPresets({prompts: {attribution_preset: 'michel2_full',
                            ...(next ? {system_prompt: next.system_prompt || '', user_prompt: next.user_prompt || ''} : {})}, prompt_presets: presets.filter(item => !item.builtin)},
                            () => applyPromptPresetSave('attribution', presets, 'michel2_full', submitted));
                        showToast(t('setup.prompts.deleted', 'Prompt preset deleted.'), 'success');
                    });
            }
            catch (e) { showActionError(t('setup.prompts.delete-failed', 'Could not delete prompt preset'), e, t('setup.prompts.delete-recovery', 'Review the saved preset list to check whether it was deleted before trying Delete again.')); }
        };

        window.previewAttributionPrompt = async () => {
            const request = {};
            window._attributionPreviewRequest = request;
            const snapshot = getPromptPresetEditorSnapshot('attribution');
            const contextChars = document.getElementById('tp-attribute-context-chars').value;
            const castAliases = document.getElementById('cast-list-incremental').checked;
            const isCurrent = () => window._attributionPreviewRequest === request
                && getPromptPresetEditorSnapshot('attribution') === snapshot
                && document.getElementById('tp-attribute-context-chars').value === contextChars
                && document.getElementById('cast-list-incremental').checked === castAliases;
            const preset = selectedPromptPreset();
            const body = {variant: (preset && preset.variant) || 'default', ...promptBoxes(),
                context_chars: getNumFieldValue('tp-attribute-context-chars', 0, true),
                cast_aliases: castAliases};
            try {
                const preview = await API.post('/api/prompts/attribution_preview', body);
                if (!isCurrent()) { return; }
                document.getElementById('prompt-preview-note').textContent = preview.note || '';
                document.getElementById('prompt-preview-system').textContent = preview.system_prompt || '';
                document.getElementById('prompt-preview-user').textContent = preview.user_message || '';
                document.getElementById('prompt-preview-panel').hidden = false;
            } catch (e) {
                if (isCurrent()) { showActionError(t('setup.prompts.render-failed', 'Could not render the prompt'), e, t('setup.prompts.render-recovery', 'Check the prompt templates and provider settings, then try What the model will see again.')); }
            }
        };

        function renderConfigWarnings(config) {
            const banner = document.getElementById('config-warning-banner');
            const message = document.getElementById('config-warning-msg');
            document.getElementById('config-load-retry').style.display = 'none';
            const warnings = Array.isArray(config.config_warnings) ? config.config_warnings : [];
            if (!warnings.length) {
                message.textContent = '';
                banner.style.display = 'none';
                return;
            }
            const details = warnings.map((warning) => {
                const field = warning && warning.field && warning.field !== '$'
                    ? warning.field + ': ' : '';
                return field + ((warning && warning.message) || t('setup.config.invalid-setting', 'Invalid saved setting ignored'));
            }).join('; ');
            message.textContent = config.config_needs_backup
                ? t('setup.config.partial-defaults-backup', 'Some saved configuration could not be used; safe defaults are shown. Saving will preserve the damaged file as a backup before replacing it. {details}', {details})
                : t('setup.config.partial-defaults', 'Some saved configuration could not be used; safe defaults are shown. {details}', {details});
            banner.style.display = '';
        }

        function populateLlmInputs(mode) {
            window.invalidateSetupPreview?.();
            const p = llmProfiles[mode] || {};
            document.getElementById('llm-url').value = p.base_url || '';
            document.getElementById('llm-context-length').value = p.context_length ?? '';
            document.getElementById('llm-max-input-tokens').value = p.max_input_tokens ?? '';
            document.getElementById('llm-max-output-tokens').value = p.max_output_tokens ?? '';
            // An explicitly saved blank key is a choice, not a missing value.
            document.getElementById('llm-key').value = p.api_key ?? 'local';
            document.getElementById('llm-model').value = p.model_name || '';
            document.getElementById('llm-request-timeout').value =
                p.request_timeout_seconds ?? '';
            document.getElementById('llm-connect-timeout').value =
                p.connect_timeout_seconds ?? '';
            document.getElementById('llm-request-interval').value =
                p.request_interval_seconds ?? 0;
            document.getElementById('llm-api-retry-limit').value = p.api_retry_limit ?? '';
            document.getElementById('llm-on-api-exhaustion').value = p.on_api_exhaustion || 'fail';
            document.getElementById('llm-retry-initial-delay').value =
                p.retry_initial_delay_seconds ?? 1;
            document.getElementById('llm-retry-multiplier').value = p.retry_multiplier ?? 2;
            document.getElementById('llm-retry-max-delay').value =
                p.retry_max_delay_seconds ?? 30;
            document.getElementById('llm-retry-jitter').value = p.retry_jitter ?? 0.2;
            document.getElementById('llm-provider-headers').value =
                JSON.stringify(p.provider_headers || {}, null, 2);
            // JSON.parse in the browser rounds integers beyond 2^53, so the
            // server sends the exact JSON text alongside the parsed object.
            document.getElementById('llm-provider-extra-body').value =
                p.provider_extra_body_json ?? JSON.stringify(p.provider_extra_body || {}, null, 2);
            document.getElementById('llm-reasoning-effort').value = p.reasoning_effort || '';
            document.getElementById('llm-on-this-gpu').value = (p.on_this_gpu === true || p.on_this_gpu === false) ? String(p.on_this_gpu) : '';
            document.getElementById('llm-transport').value = p.transport || 'http';
        }

        function getOnThisGpuInput() {
            const raw = document.getElementById('llm-on-this-gpu').value;
            return raw === '' ? null : raw === 'true';
        }

        function getJsonObjectInput(id, label) {
            const raw = document.getElementById(id).value.trim();
            if (!raw) { return {}; }
            let parsed;
            try {
                parsed = JSON.parse(raw);
            } catch (e) {
                throw getConfigValidationError(id, label + ' must be valid JSON.');
            }
            if (!parsed || Array.isArray(parsed) || typeof parsed !== 'object') {
                throw getConfigValidationError(id, label + ' must be a JSON object.');
            }
            return parsed;
        }

        function getEditedLlmProfile() {
            const bodyText = document.getElementById('llm-provider-extra-body').value;
            return {
                context_length: getOptionalTokenInput('llm-context-length', 'Total context budget'),
                max_input_tokens: getOptionalTokenInput('llm-max-input-tokens', 'Input ceiling'),
                max_output_tokens: getOptionalTokenInput('llm-max-output-tokens', 'Output ceiling'),
                base_url: document.getElementById('llm-url').value,
                api_key: document.getElementById('llm-key').value,
                model_name: document.getElementById('llm-model').value,
                request_timeout_seconds: getOptionalNumberInput('llm-request-timeout', 'Request timeout'),
                connect_timeout_seconds: getOptionalNumberInput('llm-connect-timeout', 'Connect timeout'),
                request_interval_seconds: getOptionalNumberInput('llm-request-interval', 'Minimum interval') ?? 0,
                api_retry_limit: getOptionalNumberInput('llm-api-retry-limit', 'API retry limit'),
                on_api_exhaustion: document.getElementById('llm-on-api-exhaustion').value || 'fail',
                retry_initial_delay_seconds: getOptionalNumberInput('llm-retry-initial-delay', 'Initial backoff') ?? 1,
                retry_multiplier: getOptionalNumberInput('llm-retry-multiplier', 'Backoff multiplier') ?? 2,
                retry_max_delay_seconds: getOptionalNumberInput('llm-retry-max-delay', 'Maximum backoff') ?? 30,
                retry_jitter: getOptionalNumberInput('llm-retry-jitter', 'Backoff jitter') ?? 0.2,
                provider_headers: getJsonObjectInput('llm-provider-headers', 'Custom headers'),
                provider_extra_body: getJsonObjectInput('llm-provider-extra-body', 'Custom request body'),
                // The editor's text is the authoritative representation: a
                // browser number cannot hold integers beyond 2^53 exactly.
                provider_extra_body_json: bodyText.trim() ? bodyText : '{}',
                provider_extra_body_raw: true,
                reasoning_effort: document.getElementById('llm-reasoning-effort').value || null,
                on_this_gpu: getOnThisGpuInput(),
                transport: document.getElementById('llm-transport').value || 'http'
            };
        }

        function syncCurrentLlmProfile() {
            llmProfiles[currentLlmMode] = getEditedLlmProfile();
        }

        // Reflects the last-SAVED llm_mode, not the dropdown's live selection
        // (currentLlmMode) - the gap between the two is what tells the user
        // their Location change hasn't taken effect yet.
        function renderActiveLlmModeBadge() {
            const badge = document.getElementById('llm-active-mode-badge');
            if (!badge) { return; }
            const values = () => ({
                active: savedLlmMode === 'remote' ? t('setup.llm.active.remote', 'Remote (Thunder / network)') : t('setup.llm.active.local', 'Local'),
                selected: currentLlmMode === 'remote' ? t('setup.llm.active.remote', 'Remote (Thunder / network)') : t('setup.llm.active.local', 'Local')
            });
            if (currentLlmMode !== savedLlmMode) {
                setUiMessage(badge, 'setup.llm.active.pending', 'Active: {active} · Selected: {selected} — Save to apply', values);
            } else {
                setUiMessage(badge, 'setup.llm.active.saved', 'Active: {active}', values);
            }
        }

        function onLlmModeChange(isInit) {
            const newMode = document.getElementById('llm-mode').value;
            if (!isInit && newMode !== currentLlmMode) {
                try {
                    syncCurrentLlmProfile();       // stash the mode we're leaving
                } catch (e) {
                    document.getElementById('llm-mode').value = currentLlmMode;
                    showConfigValidationError(e);
                    return;
                }
                currentLlmMode = newMode;
                populateLlmInputs(currentLlmMode); // show the mode we're entering
            }
            document.getElementById('llm-ssh-group').style.display =
                (newMode === 'remote') ? '' : 'none';
            document.getElementById('llm-test-result').innerHTML = '';
            renderActiveLlmModeBadge();
        }

        async function testLlmConnection() {
            const btn = document.getElementById('llm-test-btn');
            const out = document.getElementById('llm-test-result');
            const baseUrl = document.getElementById('llm-url').value.trim();
            try {
                const url = new URL(baseUrl);
                if (!['http:', 'https:'].includes(url.protocol) || !url.hostname || url.username || url.password) { throw new Error(); }
            } catch (_) {
                setFieldFeedback('llm-url', createUiMessageNode('span', 'setup.llm.url-invalid', 'Enter an HTTP or HTTPS URL with a host and no embedded credentials.'));
                return;
            }
            setFieldFeedback('llm-url');
            const request = {};
            testLlmConnection.request = request;
            const mode = currentLlmMode;
            let profile;
            const isCurrent = () => {
                if (testLlmConnection.request !== request || currentLlmMode !== mode) { return false; }
                try { return !profile || JSON.stringify(getEditedLlmProfile()) === JSON.stringify(profile); }
                catch (_) { return false; }
            };
            // Parse before reporting "Testing…": a profile that cannot be read
            // fails validation, not the request, and nothing is sent. Reporting
            // it as a request failure would describe work that never happened.
            try {
                profile = getEditedLlmProfile();
            } catch (e) {
                out.className = 'ms-2 small text-danger';
                out.textContent = (e && e.message) || t('setup.llm.test.no-detail', 'The server did not say why.');
                // Only the call that owns the button may re-enable it.
                if (testLlmConnection.request === request) { btn.disabled = false; }
                return;
            }
            btn.disabled = true;
            btn.setAttribute?.('aria-busy', 'true');
            const startedAt = Date.now();
            out.className = 'ms-2 small text-muted';
            out.innerHTML = `<span class="spinner-border spinner-border-sm me-1" aria-hidden="true"></span>${escapeHtml(t('setup.llm.test.testing', 'Testing…'))}`;
            try {
                const res = await API.post('/api/llm/test', profile);
                if (!isCurrent()) {
                    if (testLlmConnection.request === request && currentLlmMode === mode) { out.textContent = t('setup.llm.test.changed', 'Settings changed; test the edited endpoint again.'); }
                    return;
                }
                if (res.ok) {
                    // Three separate facts stay readable as pills: whether the
                    // server answered, whether the configured model is actually
                    // served, and what came back. The sentence form buried the
                    // model warning in the middle of a line.
                    out.className = 'ms-2 small d-inline-flex flex-wrap align-items-center gap-2';
                    const modelPresent = res.model_present !== false;
                    out.innerHTML = [
                        `<span class="llm-test-pill is-ok"><i class="fas fa-circle-check me-1"></i>${escapeHtml(t('setup.llm.test.pill-connected', 'Connected · {mode}', {mode: res.is_remote ? t('setup.llm.test.mode-remote', 'Remote') : t('setup.llm.test.mode-local', 'Local')}))}</span>`,
                        `<span class="llm-test-pill ${modelPresent ? 'is-ok' : 'is-warn'}"><i class="fas fa-microchip me-1"></i>${escapeHtml(modelPresent ? t('setup.llm.test.pill-model-present', 'Model "{model}" present', {model: res.model || ''}) : t('setup.llm.test.pill-model-missing', 'Model "{model}" not in the server list', {model: res.model || ''}))}</span>`,
                        `<span class="llm-test-pill"><i class="fas fa-comment-dots me-1"></i>${escapeHtml(t('setup.llm.test.pill-reply', 'Reply: "{reply}"', {reply: res.reply || ''}))}</span>`,
                    ].join('');

                    const modeLabel = res.is_remote ? t('setup.llm.test.mode-remote', 'Remote') : t('setup.llm.test.mode-local', 'Local');
                    const banner = document.getElementById('auto-config-banner');
                    document.getElementById('auto-config-msg').innerHTML =
                        `<i class="fas fa-check-circle me-1 text-success"></i><strong>${escapeHtml(t('setup.llm.test.connection-check', 'Connection check:'))}</strong> ` +
                        escapeHtml(t('setup.llm.test.connected', '{mode} LLM connected ({url}, model "{model}"). This check does not save or apply settings. Click Save Configuration to apply edits.', {mode: modeLabel, url: res.base_url, model: res.model || ''}));
                    banner.style.display = '';
                    banner.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
                } else {
                    out.className = 'ms-2 small d-inline-flex flex-wrap align-items-center gap-2';
                    const detail = res.message_key
                        ? formatServerValues(res.message_key, res.error, res.message_values || {})
                        : res.error;
                    out.innerHTML = [
                        `<span class="llm-test-pill is-bad"><i class="fas fa-circle-xmark me-1"></i>${escapeHtml(t('setup.llm.test.pill-failed', 'Failed at {step}', {step: res.step || ''}))}</span>`,
                        `<span class="llm-test-pill is-bad">${escapeHtml(detail || t('setup.llm.test.no-detail', 'The server did not say why.'))}</span>`,
                        res.log_file ? `<span class="llm-test-pill">${escapeHtml(t('setup.llm.test.pill-log', 'Log: {log}', {log: res.log_file}))}</span>` : '',
                        `<button type="button" class="btn btn-sm btn-outline-secondary" onclick="troubleshootLlmConnection()">${escapeHtml(t('setup.llm.test.troubleshoot', 'Troubleshoot'))}</button>`,
                    ].join('');
                }
            } catch (e) {
                const detail = (e && e.message) || t('setup.llm.test.no-detail', 'The server did not say why.');
                // Do not attach a failure to a different edited endpoint.
                if (!isCurrent()) {
                    if (testLlmConnection.request === request && currentLlmMode === mode) { out.textContent = t('setup.llm.test.changed', 'Settings changed; test the edited endpoint again.'); }
                    return;
                }
                out.className = 'ms-2 small d-inline-flex flex-wrap align-items-center gap-2';
                out.innerHTML = `<span class="llm-test-pill is-bad"><i class="fas fa-circle-xmark me-1"></i>${escapeHtml(t('setup.llm.test.pill-request-failed', 'Test request failed: {detail}', {detail}))}</span> <button type="button" class="btn btn-sm btn-outline-secondary" onclick="troubleshootLlmConnection()">${escapeHtml(t('setup.llm.test.troubleshoot', 'Troubleshoot'))}</button>`;
            } finally {
                if (testLlmConnection.request === request) {
                    btn.disabled = false;
                    btn.removeAttribute?.('aria-busy');
                    if (isCurrent()) {
                        out.innerHTML += ` <span class="llm-test-pill">${escapeHtml(t('setup.llm.test.latency', '{milliseconds} ms round trip', {milliseconds: Date.now() - startedAt}))}</span>`;
                    }
                }
            }
        }

        // Save this selection with the book, independently of the global config.
        async function loadBracketRoles() {
            const group = document.getElementById('tp-bracket-roles');
            const fields = document.getElementById('tp-bracket-fields');
            const modelSystem = document.getElementById('tp-bracket-model-system');
            if (modelSystem) { modelSystem.checked = false; }
            const request = {};
            loadBracketRoles.request = request;
            group.disabled = true;
            fields.replaceChildren();
            group.onchange = null;
            const url = '/api/generate_script/bracket_roles';
            try {
                let view = await API.get(url);
                if (loadBracketRoles.request !== request) { return; }
                const labels = {
                    square: uiMessage('setup.strategy.tp-bracket-role-square.label', 'Square brackets [ ]'),
                    angle: uiMessage('setup.strategy.tp-bracket-role-angle.label', 'Angle brackets < >'),
                    double_angle: uiMessage('setup.strategy.tp-bracket-role-double-angle.label', 'Double angle brackets 《 》'),
                    lenticular: uiMessage('setup.strategy.tp-bracket-role-lenticular.label', 'Lenticular brackets 【 】'),
                };
                const roles = getBracketRoleLabels();
                const controls = new Map();
                for (const shape of view.shapes) {
                    const label = document.createElement('label');
                    const select = document.createElement('select');
                    const id = 'tp-bracket-role-' + shape.replaceAll('_', '-');
                    label.setAttribute('for', id);
                    label.className = 'form-label small mb-1 mt-1';
                    renderUiMessage(label, Object.hasOwn(labels, shape) ? labels[shape] : shape);
                    select.setAttribute('id', id);
                    select.setAttribute('aria-describedby', 'tp-bracket-help');
                    select.className = 'form-select form-select-sm';
                    for (const role of view.roles) {
                        const option = document.createElement('option');
                        option.value = role;
                        renderUiMessage(option, roles[role]);
                        select.appendChild(option);
                    }
                    select.value = view.bracket_roles[shape];
                    controls.set(shape, select);
                    fields.append(label, select);
                }
                if (modelSystem) { modelSystem.checked = view.model_system === true; }
                group.disabled = !currentBookFilename;
                group.onchange = async () => {
                    if (group.disabled || loadBracketRoles.request !== request) { return; }
                    group.disabled = true;
                    const choices = Object.fromEntries(Array.from(controls, ([shape, select]) => [shape, select.value]));
                    try {
                        const body = {bracket_roles: choices, expected_book_token: view.book_token};
                        if (modelSystem && (modelSystem.checked || view.model_system)) {
                            body.model_system = modelSystem.checked;
                        }
                        const saved = await API.post(url, body);
                        if (loadBracketRoles.request !== request) { return; }
                        view = saved;
                        if (modelSystem) { modelSystem.checked = view.model_system === true; }
                        for (const [shape, select] of controls) {
                            select.value = view.bracket_roles[shape];
                        }
                        group.disabled = false;
                    } catch (error) {
                        if (loadBracketRoles.request !== request) { return; }
                        showToast(describeApiError(error), 'warning');
                        // A changed book (409) needs a new token. Never replay a write.
                        await loadBracketRoles();
                    }
                };
            } catch (error) {
                if (loadBracketRoles.request !== request) { return; }
                fields.textContent = describeApiError(error);
            }
        }

        const generationControlFields = {
            'max-tokens': 'max_tokens', 'temperature': 'temperature', 'top-p': 'top_p',
            'top-k': 'top_k', 'min-p': 'min_p', 'presence-penalty': 'presence_penalty',
            'tp-chunk-size': 'three_pass_chunk_size', 'tp-attribute-batch-size': 'three_pass_attribute_batch_size',
            'tp-attribute-context-chars': 'three_pass_attribute_context_chars',
            'cast-list-source-chars': 'cast_list_source_chars',
            'cast-list-max-tokens': 'cast_list_max_tokens',
            'tp-attribute-target-chars': 'three_pass_attribute_target_chars',
            'review-target-chars': 'review_target_chars',
            'tp-instruct-target-chars': 'three_pass_instruct_target_chars',
            'tp-instruct-context-chars': 'three_pass_instruct_context_chars',
            'tp-segment-output-ratio': 'three_pass_segment_output_ratio',
            'tp-segment-temperature': 'three_pass_segment_temperature',
            'tp-attribute-temperature': 'three_pass_attribute_temperature',
            'tp-instruct-temperature': 'three_pass_instruct_temperature',
            'tp-segmentation': 'three_pass_segmentation', 'context-rescue-retries': 'context_rescue_retries',
            'tp-pass1-format': 'three_pass_pass1_format',
            'tp-delivery-direction': 'three_pass_delivery_direction',
        };

        // generation.chunk_size drives only the legacy generate_script.py CLI;
        // the UI no longer shows it, but the saved value round-trips so the
        // config stays valid for that path.
        let legacyChunkSize = 3000;
        function applyGenerationSettings(g) {
            window.invalidateSetupPreview?.();
            document.getElementById('max-input-tokens').value = g.max_input_tokens ?? '';
            document.getElementById('tp-instruct-context-chars').value = g.three_pass_instruct_context_chars ?? 0;
            if (g.chunk_size != null) { legacyChunkSize = g.chunk_size; }
            for (const [id, key] of Object.entries(generationControlFields)) {
                if (g[key] != null) { document.getElementById(id).value = g[key]; }
            }
            if (Array.isArray(g.banned_tokens)) { document.getElementById('banned-tokens').value = g.banned_tokens.join(', '); }
            if (Array.isArray(g.context_rescue_windows)) { document.getElementById('context-rescue-windows').value = g.context_rescue_windows.join(', '); }
            document.getElementById('merge-narrators').checked = !!g.merge_narrators;
            document.getElementById('tp-quoted-must-be-spoken').checked = g.three_pass_quoted_must_be_spoken !== false;
            document.getElementById('tp-unquoted-must-be-narrator').checked = g.three_pass_unquoted_must_be_narrator !== false;
            document.getElementById('tp-keep-whole-batch').checked = g.three_pass_keep_whole_batch === true;
            document.getElementById('tp-group-rule').checked = g.three_pass_group_rule === true;
            document.getElementById('cast-list-incremental').checked = g.cast_list_incremental !== false;
            document.getElementById('tp-speaker-traits').checked = g.three_pass_speaker_traits === true;
        }

        let promptDefaultsLoadPending = false;
        async function loadMissingPromptDefaults() {
            if (promptDefaultsLoadPending) { return; }
            const status = document.getElementById('prompt-defaults-status');
            const retry = document.getElementById('prompt-defaults-retry');
            const fields = {
                'review-system-prompt': 'review_system_prompt',
                'review-user-prompt': 'review_user_prompt',
                'persona-system-prompt': 'persona_system_prompt',
                'persona-user-prompt': 'persona_user_prompt',
                'persona-advanced-prompt': 'persona_advanced_prompt',
                'pass1-system-prompt': 'pass1_system_prompt',
                'pass1-user-prompt': 'pass1_user_prompt',
                'pass3-system-prompt': 'pass3_system_prompt',
                'pass3-user-prompt': 'pass3_user_prompt',
                'cast-whole-book-prompt': 'cast_whole_book_prompt',
                'cast-incremental-prompt': 'cast_incremental_prompt'
            };
            for (const pass of Object.keys(passPromptDefaults).filter(pass => pass !== 'cast')) {
                fields[`${pass}-system-prompt`] = `${pass}_system_prompt`;
                // The Voice Design user text is the persona-advanced-prompt box above.
                if (pass !== 'voice_design') { fields[`${pass}-user-prompt`] = `${pass}_user_prompt`; }
            }
            const before = Object.fromEntries(Object.keys(fields).map(id => [id, document.getElementById(id).value]));
            const selected = {...activePassPromptPreset};
            promptDefaultsLoadPending = true;
            retry.disabled = true;
            status.textContent = t('setup.prompts.defaults-loading', 'Loading default prompts… Your current edits will be kept.');
            try {
                const defaults = await API.get('/api/default_prompts');
                window.invalidateSetupPreview?.();
                const required = Object.entries(fields).filter(([id]) => id !== 'persona-advanced-prompt' && (!before[id] || id.startsWith('pass') || id.startsWith('cast-')));
                if (!defaults || required.some(([, key]) => typeof defaults[key] !== 'string' || !defaults[key].trim())) {
                    throw new Error('Default prompt response is incomplete');
                }
                for (const pass of Object.keys(passPromptDefaults).filter(pass => pass !== 'cast')) {
                    passPromptDefaults[pass] = {system_prompt: defaults[`${pass}_system_prompt`] || '', user_prompt: defaults[`${pass}_user_prompt`] || ''};
                }
                passPromptDefaults.cast = {whole_book_prompt: defaults.cast_whole_book_prompt, incremental_prompt: defaults.cast_incremental_prompt};
                for (const [id, key] of Object.entries(fields)) {
                    const field = document.getElementById(id);
                    const pass = id === 'persona-advanced-prompt' ? 'voice_design'
                        : Object.keys(passPromptDefaults).find(pass => id.startsWith(`${pass}-`));
                    if (!before[id] && field.value === before[id] && typeof defaults[key] === 'string'
                        && (!pass || (selected[pass] === 'default' && activePassPromptPreset[pass] === selected[pass]))) {
                        field.value = defaults[key];
                    }
                }
                status.textContent = t('setup.prompts.defaults-loaded', 'Default prompts loaded. Existing edits and preset choices were kept.');
                retry.hidden = true;
            } catch (error) {
                console.warn('Could not fetch default prompts', error);
                status.textContent = t('setup.prompts.defaults-failed', 'Could not load default prompts. Your current fields are unchanged. Check that Alexandria is running, then retry loading prompts; review the prompts before saving or starting a task.');
                retry.hidden = false;
            } finally {
                promptDefaultsLoadPending = false;
                retry.disabled = false;
            }
        }

        async function loadConfig() {
            const request = {};
            loadConfig.request = request;
            const placementBaseline = window.llmGpuPlacement?.baseline;
            const isCurrent = () => loadConfig.request === request;
            const getDraftSnapshot = () => JSON.stringify(Array.from(document.getElementById('config-form').elements || [])
                .filter(field => !['button', 'submit', 'reset'].includes(field.type)
                    && !field.id?.startsWith('tp-bracket-'))
                .map(field => [field.id, field.value, field.checked]));
            const snapshot = getDraftSnapshot();
            const showKeptDraft = () => {
                document.getElementById('config-warning-msg').textContent = t('setup.config.edits-kept', 'Your settings changed while configuration was loading. Your edits were kept. Retry loading to review replacing them with saved settings.');
                document.getElementById('config-warning-banner').style.display = '';
                document.getElementById('config-load-retry').style.display = '';
            };
            try {
                if (loadConfig.draftSnapshot !== undefined && snapshot !== loadConfig.draftSnapshot) {
                    if (!await showConfirm('Reload saved configuration? This replaces the edits currently shown in Setup. Discard these unsaved settings?', {title: 'Replace edited settings?', actionLabel: 'Reload settings', danger: true})) { return; }
                    if (!isCurrent()) { return; }
                    if (snapshot !== getDraftSnapshot()) { showKeptDraft(); return; }
                }
                const config = await API.get('/api/config');
                if (!isCurrent()) { return; }
                // A full load replaces the form. Keep a submitted draft while the
                // write is pending, or if a newer save already acknowledged it.
                if (placementBaseline && (configSavePending || placementBaseline !== window.llmGpuPlacement.baseline)) { return; }
                if (snapshot !== getDraftSnapshot()) { showKeptDraft(); return; }
                legacyChunkSize = 3000;
                document.getElementById('max-tokens').value = 4096;
                renderConfigWarnings(config);
                applyPauseSupport(config.capabilities);
                window.setTtsCapabilityModes?.(config.capabilities?.tts_modes);
                window.setSynthesisWindowControls?.(config.tts?.synthesis_windows, config.capabilities?.tts_modes);
                window.setSynthesisRecoveryControls?.(config.tts?.synthesis_recovery);
                window.setSpeechVerificationControls?.(config.tts?.speech_verification, config.tts?.speech_retry);
                // Local/Remote LLM profiles: keep both in memory, show the active one.
                llmProfiles.local = config.llm_local || config.llm || {base_url:'', api_key:'local', model_name:''};
                llmProfiles.remote = config.llm_remote || {base_url:'', api_key:'local', model_name:''};
                currentLlmMode = config.llm_mode || 'local';
                savedLlmMode = currentLlmMode;
                currentIsRemote = !!config.is_remote;
                failoverIsRemote = !!config.failover_is_remote;
                document.getElementById('llm-failover').checked = !!config.llm_failover;
                renderActiveLlmModeBadge();
                document.getElementById('llm-mode').value = currentLlmMode;
                document.getElementById('llm-ssh').value = config.llm_remote_ssh || '';
                populateLlmInputs(currentLlmMode);
                onLlmModeChange(true);
                window.llmGpuPlacement?.applySaved(config, {mode: currentLlmMode, ...window.llmGpuPlacement.edits});
                document.getElementById('tts-mode').value = config.tts.mode || 'local';
                document.getElementById('tts-url').value = config.tts.url || 'http://127.0.0.1:7860';
                document.getElementById('tts-external-urls').value = (config.tts.external_urls || []).join('\n');
                if (config.tts.external_timeout_seconds != null) { document.getElementById('tts-external-timeout').value = config.tts.external_timeout_seconds; }
                document.getElementById('tts-device').value = config.tts.device || 'auto';
                document.getElementById('tts-language').value = config.tts.language || 'English';
                document.getElementById('parallel-workers').value = config.tts.parallel_workers || 2;
                if (config.tts.batch_seed != null) {
                    document.getElementById('batch-seed').value = config.tts.batch_seed;
                }
                document.getElementById('compile-codec').checked = !!config.tts.compile_codec;
                if (config.tts.max_new_tokens != null) {
                    document.getElementById('tts-max-new-tokens').value = config.tts.max_new_tokens;
                }
                document.getElementById('batch-group-by-type').checked = !!config.tts.batch_group_by_type;
                document.getElementById('sub-batch-enabled').checked = config.tts.sub_batch_enabled !== false;
                document.getElementById('reproducible-takes').checked = config.tts.reproducible_takes === true;
                toggleSubBatchFields();
                if (config.tts.sub_batch_min_size != null) {
                    document.getElementById('sub-batch-min-size').value = config.tts.sub_batch_min_size;
                }
                if (config.tts.sub_batch_ratio != null) {
                    document.getElementById('sub-batch-ratio').value = config.tts.sub_batch_ratio;
                }
                if (config.tts.sub_batch_max_items != null) {
                    document.getElementById('sub-batch-max-items').value = config.tts.sub_batch_max_items;
                }
                if (config.tts.pause_between_speakers_ms != null) {
                    document.getElementById('pause-between-speakers').value = config.tts.pause_between_speakers_ms;
                }
                if (config.tts.pause_same_speaker_ms != null) {
                    document.getElementById('pause-same-speaker').value = config.tts.pause_same_speaker_ms;
                }
                if (Number.isFinite(config.max_pause_ms)) {
                    maxPauseMs = config.max_pause_ms;
                    for (const id of ['pause-between-speakers', 'pause-same-speaker']) {
                        document.getElementById(id).max = maxPauseMs;
                    }
                }
                if (config.tts.design_text_min_chars != null) {
                    document.getElementById('design-text-min-chars').value = config.tts.design_text_min_chars;
                }
                if (config.tts.design_text_max_chars != null) {
                    document.getElementById('design-text-max-chars').value = config.tts.design_text_max_chars;
                }
                window.setTtsSavedMode?.(config.tts.mode || 'local');
                toggleTTSMode();

                // Load custom prompts if they exist and are non-empty
                savedPromptTexts = config.prompts || {};
                if (config.prompts) {
                    if (config.prompts.system_prompt) {
                        document.getElementById('system-prompt').value = config.prompts.system_prompt;
                    }
                    if (config.prompts.user_prompt) {
                        document.getElementById('user-prompt').value = config.prompts.user_prompt;
                    }
                    if (config.prompts.review_system_prompt) {
                        document.getElementById('review-system-prompt').value = config.prompts.review_system_prompt;
                    }
                    if (config.prompts.review_user_prompt) {
                        document.getElementById('review-user-prompt').value = config.prompts.review_user_prompt;
                    }
                    document.getElementById('review-labels-only').checked = config.prompts.review_labels_only === true;
                    renderReviewLabelsOnlyPointer();
                    if (config.prompts.persona_system_prompt) {
                        document.getElementById('persona-system-prompt').value = config.prompts.persona_system_prompt;
                    }
                    if (config.prompts.persona_user_prompt) {
                        document.getElementById('persona-user-prompt').value = config.prompts.persona_user_prompt;
                    }
                    document.getElementById('persona-reference-chars').value = config.prompts.persona_reference_chars ?? 12000;
                    document.getElementById('persona-unknown-network-context').checked = config.prompts.persona_allow_unknown_network_context ?? false;
                    if (config.prompts.persona_advanced_prompt) {
                        document.getElementById('persona-advanced-prompt').value = config.prompts.persona_advanced_prompt;
                    }
                    if (config.prompts.voice_design_system_prompt) {
                        document.getElementById('voice_design-system-prompt').value = config.prompts.voice_design_system_prompt;
                    }
                }
                const presets = Array.isArray(config.prompt_presets) ? config.prompt_presets : [];
                const savedPreset = config.prompts && config.prompts.attribution_preset;
                const legacyVariant = config.generation && config.generation.three_pass_attribute_prompt_variant;
                const hasPreset = name => typeof name === 'string' && name
                    && (!presets.length || presets.some(preset => preset && preset.name === name));
                activePromptPreset = hasPreset(savedPreset)
                    ? savedPreset
                    : (hasPreset(legacyVariant) ? legacyVariant : 'michel2_full');
                renderPromptPresets(presets, activePromptPreset);
                // Review and persona text is persisted in prompts.* (unlike the numbered
                // passes, which store it only in presets). Applying the Default
                // preset on load would replace a saved custom text with the
                // default, so rendering keeps the saved text (keepSavedText).
                // passPromptDefaults is deliberately left alone: Default must
                // always restore the checked-in prompt, whether or not the defaults
                // have been fetched yet (e.g. a later Setup load or after Retry).
                // The same holds when the selected preset is no longer in the list.
                for (const pass of Object.keys(passPromptDefaults)) {
                    renderPassPromptPresets(pass, config.prompts?.[`${pass}_prompt_presets`] || [], config.prompts?.[`${pass}_preset`] || 'default', true);
                }

                // Apply saved generation values before yielding to the defaults request.
                if (config.generation) { applyGenerationSettings(config.generation); }

                // If review/persona/pass prompts are still empty, fetch defaults.
                if (!document.getElementById('review-system-prompt').value || !document.getElementById('review-user-prompt').value
                    || !document.getElementById('persona-system-prompt').value || !document.getElementById('persona-user-prompt').value
                    || Object.values(passPromptDefaults).some(defaults => Object.values(defaults).some(value => !value))) {
                    await loadMissingPromptDefaults();
                }

                if (!isCurrent()) { return; }

                applyCurrentBookFilename(config.current_file);
                window.loadCharacterAliases?.(false);
                // Show previously loaded file
                if (config.current_file) {
                    document.getElementById('upload-status').innerHTML =
                        `<span class="text-success"><i class="fas fa-check me-1"></i>${escapeHtml(t('setup.config.loaded', 'Loaded: {file}', {file: config.current_file}))}</span>`;
                }
                loadConfig.draftSnapshot = getDraftSnapshot();
            } catch (e) {
                if (!isCurrent()) { return; }
                if (loadConfig.draftSnapshot === undefined) { loadConfig.draftSnapshot = snapshot; }
                console.error("Failed to load config", e);
                document.getElementById('config-warning-msg').textContent =
                    t('setup.config.load-failed', 'Could not load configuration: {error}. Retry before saving settings.', {error: e.message || String(e)});
                document.getElementById('config-warning-banner').style.display = '';
                document.getElementById('config-load-retry').style.display = '';
            }
        }

        // Reset prompts and generation settings to factory defaults
        window.resetPrompts = async () => {
            try {
                const defaults = await API.get('/api/default_prompts');
                const g = defaults.generation;
                if (!g || Object.values(generationControlFields).some(key => g[key] == null)
                    || g.chunk_size == null || !Array.isArray(g.banned_tokens) || !Array.isArray(g.context_rescue_windows)
                    || ['merge_narrators', 'three_pass_quoted_must_be_spoken', 'three_pass_unquoted_must_be_narrator', 'three_pass_keep_whole_batch', 'three_pass_group_rule', 'three_pass_speaker_traits', 'cast_list_incremental'].some(key => typeof g[key] !== 'boolean')) {
                    throw new Error('Generation defaults are unavailable');
                }

                if (typeof defaults.cast_whole_book_prompt !== 'string' || !defaults.cast_whole_book_prompt.trim()
                    || typeof defaults.cast_incremental_prompt !== 'string' || !defaults.cast_incremental_prompt.trim()) {
                    throw new Error(t('setup.prompts.cast-defaults-unavailable', 'Cast prompt defaults are unavailable'));
                }
                for (const pass of Object.keys(passPromptDefaults).filter(pass => pass !== 'cast')) {
                    if (['system_prompt', 'user_prompt'].some(key => typeof defaults[pass + '_' + key] !== 'string' || !defaults[pass + '_' + key].trim())) {
                        throw new Error(t('setup.prompts.experimental-defaults-unavailable', 'Prompt defaults are incomplete. Retry loading prompts before resetting.'));
                    }
                }
                if (!await showConfirm('Reset prompt and generation settings? Your current form edits will be replaced. Click Save Configuration afterward to keep the defaults.', {title: 'Replace prompt settings?', actionLabel: 'Reset form', danger: true})) { return; }

                renderPromptPresets(promptPresets, 'default');
                for (const pass of Object.keys(passPromptDefaults).filter(pass => pass !== 'cast')) {
                    passPromptDefaults[pass] = {system_prompt: defaults[pass + '_system_prompt'], user_prompt: defaults[pass + '_user_prompt']};
                }
                passPromptDefaults.cast = {whole_book_prompt: defaults.cast_whole_book_prompt, incremental_prompt: defaults.cast_incremental_prompt};
                for (const pass of Object.keys(passPromptDefaults)) {
                    renderPassPromptPresets(pass, passPromptPresets[pass], 'default');
                }
                if (defaults.review_system_prompt) {
                    document.getElementById('review-system-prompt').value = defaults.review_system_prompt;
                }
                if (defaults.review_user_prompt) {
                    document.getElementById('review-user-prompt').value = defaults.review_user_prompt;
                }
                if (defaults.persona_system_prompt) {
                    document.getElementById('persona-system-prompt').value = defaults.persona_system_prompt;
                }
                if (defaults.persona_user_prompt) {
                    document.getElementById('persona-user-prompt').value = defaults.persona_user_prompt;
                }
                if (defaults.persona_advanced_prompt) {
                    document.getElementById('persona-advanced-prompt').value = defaults.persona_advanced_prompt;
                }
                document.getElementById('persona-reference-chars').value = defaults.persona_reference_chars ?? 12000;
                document.getElementById('persona-unknown-network-context').checked = defaults.persona_allow_unknown_network_context ?? false;
                document.getElementById('review-labels-only').checked = defaults.review_labels_only === true;
                renderReviewLabelsOnlyPointer();
                applyGenerationSettings(g);
                showToast(t('setup.prompts.defaults-on-form', 'Default prompts and generation settings are on this form. Click Save Configuration to keep them.'), 'success');
            } catch (e) {
                console.error("Failed to fetch default prompts", e);
                showToast(t('setup.prompts.defaults-failed-toast', 'Could not load defaults. Check the Alexandria server, then try Reset to Defaults again.'), 'error');
            }
        };

        // The switch is saved Setup config, so it stays in Prompt studio, but the
        // Script tab is where the other review toggles are looked for (#2045).
        // This line names the current value and points at the original control;
        // openSetupSetting() does the navigating, so there is one jump path.
        function renderReviewLabelsOnlyPointer() {
            const pointer = document.getElementById('review-labels-only-pointer');
            const control = document.getElementById('review-labels-only');
            if (!pointer || !control) { return; }
            const state = control.checked
                ? t('script.review.labels-only.state.on', 'on')
                : t('script.review.labels-only.state.off', 'off');
            pointer.textContent = t('script.review.labels-only.pointer',
                'Labels-only review: {state} — change in Setup → Prompt studio', {state});
        }
        window.renderReviewLabelsOnlyPointer = renderReviewLabelsOnlyPointer;
        renderReviewLabelsOnlyPointer();

        // The whole payload in one place, so a bad field (a non-numeric rescue
        // window, malformed JSON) throws here and is shown, not swallowed.
        function getParallelWorkersInput() {
            return Math.max(1, parseInt(document.getElementById('parallel-workers').value, 10) || 2);
        }

        function getConfigPreviewProposal() {
            const active = getEditedLlmProfile();
            const payload = buildConfigPayload(getParallelWorkersInput());
            return JSON.parse(JSON.stringify({...payload, llm: active, ['llm_' + currentLlmMode]: active}));
        }

        function buildConfigPayload(parallelWorkers) {
            const presetPayload = promptPresetPayload();
            const passPayload = {};
            for (const pass of Object.keys(passPromptDefaults)) {
                const payload = getPassPromptPresetPayload(pass);
                passPayload[pass + '_preset'] = payload.active;
                passPayload[pass + '_prompt_presets'] = payload.own;
            }
            // An untouched slot comes straight from the browser-parsed GET
            // response, whose numbers may already be rounded. Its exact text
            // travelled alongside it; declare that text authoritative so an
            // unrelated save cannot rewrite the stored body.
            const withExactBody = profile => (profile && typeof profile === 'object'
                && typeof profile.provider_extra_body_json === 'string'
                && profile.provider_extra_body_raw !== true)
                ? {...profile, provider_extra_body_raw: true} : profile;
            return {
                llm: withExactBody(llmProfiles[currentLlmMode]),
                llm_mode: currentLlmMode,
                llm_local: withExactBody(llmProfiles.local),
                llm_remote: withExactBody(llmProfiles.remote),
                llm_remote_ssh: document.getElementById('llm-ssh').value.trim() || null,
                llm_failover: document.getElementById('llm-failover').checked,
                tts: {
                    mode: document.getElementById('tts-mode').value,
                    url: document.getElementById('tts-url').value,
                    external_urls: document.getElementById('tts-external-urls').value.split('\n').map(u => u.trim()).filter(Boolean),
                    external_timeout_seconds: getNumFieldValue('tts-external-timeout', 300, true),
                    device: document.getElementById('tts-device').value,
                    language: document.getElementById('tts-language').value,
                    parallel_workers: parallelWorkers,
                    batch_seed: document.getElementById('batch-seed').value ? parseInt(document.getElementById('batch-seed').value, 10) : null,
                    compile_codec: document.getElementById('compile-codec').checked,
                    max_new_tokens: getNumFieldValue('tts-max-new-tokens', 2048, true),
                    batch_group_by_type: document.getElementById('batch-group-by-type').checked,
                    sub_batch_enabled: document.getElementById('sub-batch-enabled').checked,
                    reproducible_takes: document.getElementById('reproducible-takes').checked,
                    ...(typeof getSynthesisWindowConfig === 'function' ? getSynthesisWindowConfig() : {}),
                    ...(typeof getSynthesisRecoveryConfig === 'function' ? getSynthesisRecoveryConfig() : {}),
                    ...(typeof getSpeechVerificationConfig === 'function' ? getSpeechVerificationConfig() : {}),
                    sub_batch_min_size: getNumFieldValue('sub-batch-min-size', 4, true),
                    sub_batch_ratio: getNumFieldValue('sub-batch-ratio', 5),
                    sub_batch_max_items: getNumFieldValue('sub-batch-max-items', 0, true),
                    pause_between_speakers_ms: getNumFieldValue('pause-between-speakers', 500, true),
                    pause_same_speaker_ms: getNumFieldValue('pause-same-speaker', 250, true),
                    ...getDesignTextRangeInput()
                },
                prompts: {
                    system_prompt: getActivePromptText('system_prompt', 'system-prompt'),
                    user_prompt: getActivePromptText('user_prompt', 'user-prompt'),
                    attribution_preset: presetPayload.active,
                    review_system_prompt: getActivePromptText('review_system_prompt', 'review-system-prompt'),
                    review_user_prompt: getActivePromptText('review_user_prompt', 'review-user-prompt'),
                    review_labels_only: document.getElementById('review-labels-only').checked,
                    persona_system_prompt: getActivePromptText('persona_system_prompt', 'persona-system-prompt'),
                    persona_user_prompt: getActivePromptText('persona_user_prompt', 'persona-user-prompt'),
                    persona_advanced_prompt: getActivePromptText('persona_advanced_prompt', 'persona-advanced-prompt'),
                    voice_design_system_prompt: getActivePromptText('voice_design_system_prompt', 'voice_design-system-prompt'),
                    persona_reference_chars: Number(document.getElementById('persona-reference-chars').value || 12000),
                    persona_allow_unknown_network_context: document.getElementById('persona-unknown-network-context').checked,
                    ...passPayload
                },
                prompt_presets: presetPayload.own,
                generation: {
                    chunk_size: legacyChunkSize,
                    max_tokens: parseInt(document.getElementById('max-tokens').value, 10) || 4096,
                    max_input_tokens: getOptionalTokenInput('max-input-tokens', 'Global input ceiling'),
                    temperature: getNumFieldValue('temperature', 0.6),
                    top_p: getNumFieldValue('top-p', 0.8),
                    top_k: getNumFieldValue('top-k', 0, true),
                    min_p: getNumFieldValue('min-p', 0),
                    presence_penalty: getNumFieldValue('presence-penalty', 0.0),
                    banned_tokens: document.getElementById('banned-tokens').value
                        ? document.getElementById('banned-tokens').value.split(',').map(t => t.trim()).filter(t => t)
                        : [],
                    merge_narrators: document.getElementById('merge-narrators').checked,
                    three_pass_chunk_size: getNumFieldValue('tp-chunk-size', 3000, true),
                    three_pass_attribute_batch_size: getNumFieldValue('tp-attribute-batch-size', 25, true),
                    three_pass_attribute_target_chars: getNumFieldValue('tp-attribute-target-chars', 0, true),
                    review_target_chars: getNumFieldValue('review-target-chars', 0, true),
                    three_pass_instruct_target_chars: getNumFieldValue('tp-instruct-target-chars', 0, true),
                    three_pass_instruct_context_chars: getNumFieldValue('tp-instruct-context-chars', 0, true),
                    three_pass_attribute_context_chars: getNumFieldValue('tp-attribute-context-chars', 0, true),
                    three_pass_attribute_prompt_variant: (selectedPromptPreset() || {}).variant || 'michel2_full',
                    three_pass_segment_output_ratio: getNumFieldValue('tp-segment-output-ratio', 3.0),
                    three_pass_segment_temperature: getNumFieldValue('tp-segment-temperature', 0.1),
                    three_pass_attribute_temperature: getNumFieldValue('tp-attribute-temperature', 0.1),
                    three_pass_instruct_temperature: getNumFieldValue('tp-instruct-temperature', 0.1),
                    three_pass_segmentation: document.getElementById('tp-segmentation').value || 'auto',
                    three_pass_pass1_format: document.getElementById('tp-pass1-format').value || 'ordinary',
                    three_pass_delivery_direction: document.getElementById('tp-delivery-direction').value || 'off',
                    three_pass_quoted_must_be_spoken: document.getElementById('tp-quoted-must-be-spoken').checked,
                    three_pass_unquoted_must_be_narrator: document.getElementById('tp-unquoted-must-be-narrator').checked,
                    three_pass_keep_whole_batch: document.getElementById('tp-keep-whole-batch').checked,
                    three_pass_group_rule: document.getElementById('tp-group-rule').checked,
                    cast_list_incremental: document.getElementById('cast-list-incremental').checked,
                    cast_list_source_chars: getNumFieldValue('cast-list-source-chars', 30000, true),
                    cast_list_max_tokens: getNumFieldValue('cast-list-max-tokens', 8000, true),
                    three_pass_speaker_traits: document.getElementById('tp-speaker-traits').checked,
                    context_rescue_windows: getIntListInput('context-rescue-windows', 'Context rescue windows', [2000, 4000, 6000]),
                    context_rescue_retries: getNumFieldValue('context-rescue-retries', 2, true)
                }
            };
        }


        document.getElementById('config-form').addEventListener('submit', async (e) => {
            e.preventDefault();
            if (configSavePending) { return; }

            // Validate parallel workers
            let parallelWorkers = getParallelWorkersInput();
        document.getElementById('parallel-workers').value = parallelWorkers;

            // Persist whatever's currently shown into the active profile first,
            // then send both profiles + the active one (mirrored server-side into `llm`).
            try {
                syncCurrentLlmProfile();
            } catch (e) {
                showConfigValidationError(e);
                return;
            }
            let config;
            try {
                config = buildConfigPayload(parallelWorkers);
            } catch (e) {
                showConfigValidationError(e);
                return;
            }
            try {
                const promptSnapshot = getPromptPresetEditorSnapshot('attribution');
                await saveConfigPayload(config, async () => {
                    savedLlmMode = config.llm_mode;
                    savedConfigPromptSnapshot = promptSnapshot;
                    renderActiveLlmModeBadge();
                    showToast(t('setup.config.saved-toast', 'Configuration Saved!'), 'success');
                    await refreshSavedConfigFeedback(true);
                });
            } catch (e) {
                showActionError(t('setup.config.save-failed', 'Configuration save was not confirmed'), e, t('setup.config.save-recovery', 'Review the current saved settings and the error details before saving again. Your form fields remain available.'));
            }
        });

