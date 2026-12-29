        // --- Textured progress bars (#2042) ---
        // The ONE renderer for every progress bar in the app (Rule 15). `el` is
        // the `.tp` track; its `.tp-fill` child carries the fraction and the
        // `.tp-lead`/`.tp-lead2` siblings are the texture's fill-edge
        // transition. Every colour lives in index.html's component CSS, so a
        // theme switch recolours a bar with no re-render.
        //
        // `fraction` is 0-1 (values outside that range are clamped) and `null`
        // means the task has not reported one yet: indeterminate, so no fill,
        // no aria-valuenow, and a slowly sliding track texture.
        //
        // Texture per bar, one texture for one meaning:
        //   ticks    - Script Review, script generation, casting review
        //   dither   - rendering audio (whole book and the per-line bars)
        //   halftone - LoRA training and the Voice Lab pipeline
        //   hatch    - dataset builder and dataset preparer
        //
        // `task` is the translated task name; passing it builds the spoken
        // value here so no caller re-derives it.
        function renderTexturedProgress(el, { fraction = null, label = '', valueText = null, task = '', state = null } = {}) {
            if (!el) { return; }
            const indeterminate = fraction === null || fraction === undefined
                || !Number.isFinite(Number(fraction));
            const percentage = indeterminate
                ? 0 : Math.round(Math.min(1, Math.max(0, Number(fraction))) * 100);
            // Slice harnesses hand this function a bare element stub, so every
            // child is optional: without them the element itself is painted.
            const fill = el.querySelector?.('.tp-fill') || el;
            const wrap = el.closest?.('.tp-wrap') || null;
            const labelEl = wrap ? wrap.querySelector('.tp-label') : null;
            const valueEl = wrap ? wrap.querySelector('.tp-value') : null;
            // The bar's accessible NAME belongs to the markup: an aria-label, or
            // an aria-labelledby pointing at the head-row label's id. This
            // renderer never touches either attribute and never rewrites that
            // id, so the name survives every render -- but for a labelledby bar
            // the label's TEXT is the name, so an empty `label` must not blank
            // it, or the bar would end up nameless.
            const namedByLabel = !!labelEl && !!labelEl.id
                && (el.getAttribute?.('aria-labelledby') || '')
                    .split(/\s+/).includes(labelEl.id);
            if (el.classList) {
                if (indeterminate) { el.classList.add?.('tp-indeterminate'); }
                else { el.classList.remove?.('tp-indeterminate'); }
            }
            const resolvedState = state || (indeterminate ? 'indeterminate' : percentage >= 100 ? 'done' : 'running');
            const quartile = indeterminate ? '0' : percentage >= 75 ? '3' : percentage >= 50 ? '2' : percentage >= 25 ? '1' : '0';
            if (el.dataset) {
                el.dataset.tpState = resolvedState;
                el.dataset.tpQ = quartile;
            }
            fill.style.width = indeterminate ? '' : `${percentage}%`;
            if (labelEl) {
                if (label || !namedByLabel) { labelEl.textContent = label; }
            } else if (fill === el || !fill.querySelector?.('.tp-layer')) {
                fill.innerText = label;
            }
            if (valueEl) { valueEl.textContent = indeterminate ? '' : `${percentage}%`; }
            el.ariaValueMin = '0';
            el.ariaValueMax = '100';
            // Both forms: the IDL property reflects to the attribute in a
            // browser, and slice harnesses read one or the other off a stub.
            if (indeterminate) {
                el.removeAttribute?.('aria-valuenow');
                el.ariaValueNow = null;
            } else {
                el.setAttribute?.('aria-valuenow', String(percentage));
                el.ariaValueNow = String(percentage);
            }
            if (valueText === null) {
                valueText = !task ? label
                    : indeterminate
                        ? t('core.progress.indeterminate', '{task}: progress is not reported yet', {task})
                        : t('core.progress.value', '{task}: {percentage}%', {task, percentage});
            }
            el.ariaValueText = valueText;
            el.ariaBusy = indeterminate ? 'true' : 'false';
            return el;
        }
        window.renderTexturedProgress = renderTexturedProgress;
        // --- End textured progress bars ---
