// Real markup, shipped Bootstrap, synthetic editor state; no app/API scripts.
(async () => {
    const resultDocument = window.parent.document;
    const output = resultDocument.createElement('pre');
    output.id = 'dropdown-layer-results';
    const DROPDOWN_EVENT_TIMEOUT_MS = 60;
    const FRAME_FALLBACK_MS = 20;
    const forceReflow = () => {
        void document.documentElement.offsetHeight;
    };
    const waitFrame = () => new Promise(resolve => {
        let settled = false;
        let rafId = 0;
        const finish = () => {
            if (settled) {
                return;
            }
            settled = true;
            resolve();
        };
        // Under --virtual-time-budget, Chromium may stop emitting BeginMainFrame
        // ticks once virtual time fast-forwards; keep a bounded timer fallback so
        // real browsers settle on rAF while virtual-time runs never deadlock.
        const timerId = window.setTimeout(() => {
            if (rafId) {
                window.cancelAnimationFrame(rafId);
            }
            finish();
        }, FRAME_FALLBACK_MS);
        if (typeof window.requestAnimationFrame === 'function') {
            rafId = window.requestAnimationFrame(() => {
                window.clearTimeout(timerId);
                finish();
            });
        }
    });
    const settleLayout = async () => {
        forceReflow();
        await waitFrame();
        await waitFrame();
        forceReflow();
    };
    // Bootstrap sets :root { scroll-behavior: smooth; }; instant scrolling avoids
    // compositor scroll animations leaking across themes under virtual time.
    const scrollInstant = top => {
        window.scrollTo({ top, left: 0, behavior: 'instant' });
        forceReflow();
    };
    const waitDropdownEvent = (toggle, eventName, action) => new Promise((resolve, reject) => {
        let settled = false;
        let timerId = 0;
        const cleanup = () => {
            window.clearTimeout(timerId);
            toggle.removeEventListener(eventName, onEvent);
        };
        const finish = fired => {
            if (settled) {
                return;
            }
            settled = true;
            cleanup();
            resolve(fired);
        };
        const onEvent = () => {
            finish(true);
        };
        toggle.addEventListener(eventName, onEvent, { once: true });
        timerId = window.setTimeout(() => {
            finish(false);
        }, DROPDOWN_EVENT_TIMEOUT_MS);
        try {
            action();
        } catch (error) {
            settled = true;
            cleanup();
            reject(error);
        }
    });
    const openDropdown = async (toggle, menu) => {
        const instance = bootstrap.Dropdown.getOrCreateInstance(toggle);
        let shownByEvent = false;
        if (menu && menu.classList.contains('show')) {
            // A menu left open from an earlier step must not pass as a fresh open event.
            shownByEvent = false;
        } else {
            shownByEvent = await waitDropdownEvent(toggle, 'shown.bs.dropdown', () => {
                instance.show();
            });
        }
        // Flush Popper's microtask-scheduled update() before measuring geometry.
        await Promise.resolve();
        await Promise.resolve();
        await settleLayout();
        return shownByEvent;
    };
    const closeDropdown = async (toggle, menu) => {
        const instance = bootstrap.Dropdown.getOrCreateInstance(toggle);
        let hiddenByEvent = false;
        if (menu && menu.classList.contains('show')) {
            hiddenByEvent = await waitDropdownEvent(toggle, 'hidden.bs.dropdown', () => {
                instance.hide();
            });
        } else {
            instance.hide();
        }
        forceReflow();
        return hiddenByEvent;
    };
    try {
        const runCase = async function(width, theme) {
            if (theme === 'light') {
                document.documentElement.removeAttribute('data-theme');
            } else {
                document.documentElement.dataset.theme = theme;
            }
            document.querySelectorAll('.tab-content').forEach(el => {
                el.style.display = 'none';
            });
            document.getElementById('editor-tab').style.display = 'block';
            document.getElementById('navbarNav').classList.add('show');
            const editorCard = document.querySelector('#editor-tab > .card');
            editorCard.style.minHeight = '';
            scrollInstant(0);
            await settleLayout();

            const toggle = document.getElementById('advancedNavDropdown');
            const menu = document.querySelector('[aria-labelledby="advancedNavDropdown"]');
            const navShownEvent = await openDropdown(toggle, menu);
            const navScrollY = Math.round(window.scrollY);
            const a = menu.getBoundingClientRect();
            const b = document.querySelector('.editor-toolbar').getBoundingClientRect();
            const item = menu.querySelector('.dropdown-item').getBoundingClientRect();
            const navMenuOpen = menu.classList.contains('show') && a.width > 0 && a.height > 0 &&
                menu.contains(document.elementFromPoint(item.left + item.width / 2, item.top + item.height / 2));
            const x = (Math.max(a.left, b.left) + Math.min(a.right, b.right)) / 2;
            const y = (Math.max(a.top, b.top) + Math.min(a.bottom, b.bottom)) / 2;
            const overlap = Math.min(a.right, b.right) > Math.max(a.left, b.left) &&
                Math.min(a.bottom, b.bottom) > Math.max(a.top, b.top);
            const hit = overlap ? document.elementFromPoint(x, y) : null;
            const navAbove = !overlap || menu.contains(hit);
            const navHiddenEvent = await closeDropdown(toggle, menu);

            const batch = document.getElementById('btn-editor-batch');
            const batchMenu = document.querySelector('[aria-labelledby="btn-editor-batch"]');
            const batchShownEvent = await openDropdown(batch, batchMenu);
            const c = batchMenu.querySelector('.dropdown-item').getBoundingClientRect();
            const batchAbove = batchMenu.classList.contains('show') && c.width > 0 && c.height > 0 &&
                batchMenu.contains(document.elementFromPoint(c.left + 8, c.top + c.height / 2));
            const batchHiddenEvent = await closeDropdown(batch, batchMenu);

            const drawer = document.getElementById('editor-tool-drawer');
            const scrim = document.getElementById('editor-drawer-scrim');
            drawer.hidden = false;
            scrim.hidden = false;
            const drawerShownEvent = await openDropdown(toggle, menu);
            const drawerMenuRect = menu.getBoundingClientRect();
            const drawerMenuOpen = menu.classList.contains('show') && drawerMenuRect.width > 0 && drawerMenuRect.height > 0;
            const drawerAbove = drawer.contains(document.elementFromPoint(width - 20, 40));
            // On narrow layouts the drawer may cover the entire available width.
            // Hide its paint briefly to check the scrim's own hit-test priority.
            drawer.hidden = true;
            forceReflow();
            const scrimHit = document.elementFromPoint(5, 5);
            const scrimAbove = scrim === scrimHit;
            const drawerHiddenEvent = await closeDropdown(toggle, menu);
            drawer.hidden = true;
            scrim.hidden = true;
            forceReflow();

            const modalEl = document.getElementById('confirmModal');
            modalEl.classList.remove('fade');
            const modal = bootstrap.Modal.getOrCreateInstance(modalEl);
            modal.show();
            forceReflow();
            const modalAbove = modalEl.contains(document.elementFromPoint(10, 10));
            // The dialog root covers the viewport even if its backdrop is too low.
            // Hide the root to check the backdrop's visual ordering separately.
            modalEl.style.display = 'none';
            forceReflow();
            const backdropAbove = document.querySelector('.modal-backdrop') === document.elementFromPoint(10, 10);
            modal.hide();
            forceReflow();

            // Scroll the navbar away and exercise the toolbar in its sticky state.
            editorCard.style.minHeight = '2200px';
            scrollInstant(500);
            const stickyBatchShownEvent = await openDropdown(batch, batchMenu);
            const stickyScrollY = Math.round(window.scrollY);
            const stickyToolbarTop = Math.round(document.querySelector('.editor-toolbar').getBoundingClientRect().top);
            const d = batchMenu.querySelector('.dropdown-item').getBoundingClientRect();
            const stickyBatchAbove = stickyScrollY >= 400 && Math.abs(stickyToolbarTop) <= 1 &&
                batchMenu.classList.contains('show') && d.width > 0 && d.height > 0 &&
                batchMenu.contains(document.elementFromPoint(d.left + 8, d.top + d.height / 2));
            const stickyBatchHiddenEvent = await closeDropdown(batch, batchMenu);
            editorCard.style.minHeight = '';
            if (document.activeElement && typeof document.activeElement.blur === 'function') {
                document.activeElement.blur();
            }
            scrollInstant(0);
            return {
                width, theme, overlap, navMenuOpen, navAbove, batchAbove, drawerAbove,
                scrimAbove, modalAbove, backdropAbove, stickyBatchAbove,
                navShownEvent, navHiddenEvent, batchShownEvent, batchHiddenEvent,
                drawerShownEvent, drawerMenuOpen, drawerHiddenEvent,
                stickyBatchShownEvent, stickyBatchHiddenEvent,
                navScrollY, stickyScrollY, stickyToolbarTop,
                hit: hit?.className,
            };
        };
        const rows = [];
        for (const theme of ['light', 'night', 'super-night', 'cyberpunk', 'bread', 'leek', 'pc98', 'pc98-dark']) {
            rows.push(await runCase(window.innerWidth, theme));
        }
        output.textContent = JSON.stringify({ rows });
    } catch (error) {
        output.textContent = JSON.stringify({ error: String(error.stack || error) });
    }
    resultDocument.body.appendChild(output);
})();
