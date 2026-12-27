        // --- Shared helpers for saved-script checkbox pickers (Batch Review,
        // Cast bulk-apply) so the fetch/render/sort logic isn't duplicated. ---

        // Fetch /api/scripts into `containerId`'s picker, handing the result to
        // `onLoaded` (which should store it and call the matching render function).
        async function _loadScriptList(containerId, onLoaded) {
            const container = document.getElementById(containerId);
            const request = {};
            container._scriptListRequest = request;
            const isCurrent = () => container._scriptListRequest === request
                && container === document.getElementById(containerId);
            try {
                const scripts = await API.get('/api/scripts');
                if (!isCurrent()) { return; }
                onLoaded(scripts);
            } catch (e) {
                if (!isCurrent()) { return; }
                container.innerHTML = `<span class="text-danger small">${escapeHtml(getActionErrorMessage(t('script.saved.load-failed', 'Could not load saved scripts'), e, t('script.saved.load-recovery', 'Check that Alexandria is running, then refresh the saved-script list before choosing a book.')))}</span>`;
            }
        }

        // Render `scripts` into a saved-script checkbox picker, preserving any
        // checkboxes the user already ticked (re-rendering rebuilds the inputs,
        // so capture selection first). `extra(i)` optionally renders trailing
        // per-row markup (e.g. a status indicator).
        function _renderScriptCheckboxList(items, { containerId, checkClass, idPrefix, extra,
                                                     keyField = 'name', renderLabel, onchange,
                                                     emptyMessage }) {
            const container = document.getElementById(containerId);
            if (!items.length) {
                container.innerHTML = `<span class="text-muted small">${escapeHtml(emptyMessage ||
                    t('script.saved.none', 'No saved scripts found. Generate or save scripts first.'))}</span>`;
                return;
            }
            const checked = new Set(
                Array.from(document.querySelectorAll(`.${checkClass}:checked`)).map(cb => cb.dataset.name)
            );
            container.innerHTML = items.map((item, i) => {
                const key = item[keyField];
                const label = renderLabel ? renderLabel(item)
                    : `${escapeHtml(item.name)} ${item.has_voice_config ? `<span class="badge bg-info ms-1">${t('script.saved.voices-badge', 'voices')}</span>` : ''}`;
                return `
                <div class="form-check${extra ? ' d-flex align-items-center justify-content-between' : ''}">
                    <div>
                        <input class="form-check-input ${checkClass}" type="checkbox" id="${idPrefix}${i}" data-name="${escapeHtml(key)}"${onchange ? ` onchange="${onchange}"` : ''} ${checked.has(key) ? 'checked' : ''}>
                        <label class="form-check-label small" for="${idPrefix}${i}">${label}</label>
                    </div>
                    ${extra ? extra(i) : ''}
                </div>`;
            }).join('');
        }

        // Shared by every checkbox-list picker's "Select all"/"Clear" pair
        // (script-batch-uploads, review-batch, cast-bulk). `onchange` is
        // optional - programmatically setting `.checked` doesn't fire a
        // checkbox's own inline onchange handler, so callers that need a
        // refresh after a bulk toggle (script-batch-uploads) pass one; the
        // others don't need it, same as before this helper existed.
        function _selectAllCheckboxes(checkClass, on, onchange) {
            document.querySelectorAll(`.${checkClass}`).forEach(cb => { cb.checked = on; });
            if (onchange) { onchange(); }
        }

        // Trailing number in a script name for numeric ("1→10") sorting,
        // e.g. "arc_8_-_volume_37" → 37. Names without a number sort last.
        function _getScriptVolumeNum(name) {
            const m = String(name).match(/(\d+)(?!.*\d)/);
            return m ? parseInt(m[1], 10) : Number.POSITIVE_INFINITY;
        }

        // Sort `list` (array of {name, ...}) in place per the A→Z / Z→A / 1→10 /
        // 10→1 / Reverse sort buttons shared by the saved-script pickers.
        function _sortScriptList(list, mode) {
            if (!list.length) { return; }
            const byName = (a, b) => a.name.localeCompare(b.name, undefined, { sensitivity: 'base' });
            const byNum  = (a, b) => _getScriptVolumeNum(a.name) - _getScriptVolumeNum(b.name) || byName(a, b);
            switch (mode) {
                case 'az':       list.sort(byName); break;
                case 'za':       list.sort(byName).reverse(); break;
                case 'num-asc':  list.sort(byNum); break;
                case 'num-desc': list.sort(byNum).reverse(); break;
                case 'reverse':  list.reverse(); break;
            }
        }
