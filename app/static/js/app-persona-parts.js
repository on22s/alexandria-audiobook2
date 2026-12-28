// Advanced persona generation in three separate parts (#4307): what each part
// saved, and the voice descriptions that the user can edit before part 3.
// startPersonaRun() in app-eris-personas.js starts a part.
let personaStepsRequest = 0;
let personaDescriptionSave = Promise.resolve(true);

function getPersonaPartName(stage) {
    switch (stage) {
        case 'personas': return t('voices.persona-parts.personas', '1. Personas');
        case 'descriptions': return t('voices.persona-parts.descriptions', '2. Voice descriptions');
        case 'voices': return t('voices.persona-parts.voices', '3. Voices');
        default: return '';
    }
}

function setPersonaPartsStatus(text) {
    document.getElementById('persona-parts-status').textContent = text;
}

// The panel of a part that was started in another tab, or before a reload.
function openPersonaParts() {
    const advanced = document.getElementById('advanced-persona-toggle');
    if (!advanced.checked) {
        advanced.checked = true;
        toggleAdvancedPersonaOptions();
    }
}

function getChangedDescriptionFields() {
    return [...document.querySelectorAll('#persona-steps-list textarea')]
        .filter(field => field.value.trim() !== field.dataset.saved);
}

window.resetPersonaPartsBook = function resetPersonaPartsBook() {
    personaStepsRequest++;
    const list = document.getElementById('persona-steps-list');
    if (list) {
        list.innerHTML = '';
        delete list.dataset.bookToken;
        delete list.dataset.content;
    }
    const status = document.getElementById('persona-parts-status');
    if (status) { status.textContent = ''; }
};

async function loadPersonaSteps() {
    const advanced = document.getElementById('advanced-persona-toggle');
    if (!advanced.checked || !document.getElementById('persona-steps-panel').open) { return; }
    const request = ++personaStepsRequest;
    const book = typeof currentBookFilename === 'undefined' ? '' : currentBookFilename;
    const epoch = window._bookSelectionEpoch;
    const isCurrent = () => request === personaStepsRequest
        && (typeof currentBookFilename === 'undefined' || book === currentBookFilename)
        && epoch === window._bookSelectionEpoch;
    try {
        const saved = await API.get('/api/persona/steps');
        if (isCurrent()) { renderPersonaSteps(saved); }
    } catch (e) {
        if (isCurrent()) {
            setPersonaPartsStatus(getActionErrorMessage(t('voices.persona-parts.load-failed', 'Could not load the saved personas'), e, t('voices.persona-parts.load-failed-recovery', 'Close this list and open it again.')));
        }
    }
}

function getPersonaTraitsText(traits) {
    const labels = {
        personality: t('voices.persona-parts.personality', 'Personality'),
        voice_clues: t('voices.persona-parts.voice-clues', 'Voice'),
        features: t('voices.persona-parts.features', 'Features'),
    };
    return Object.entries(labels).filter(([field]) => traits[field].length)
        .map(([field, label]) => `${label}: ${traits[field].join('; ')}`).join(' · ');
}

function renderPersonaSteps(saved) {
    const list = document.getElementById('persona-steps-list');
    const content = JSON.stringify(saved);
    // Text that is not saved yet, or a field in use, stays until the next refresh.
    const isInUse = list.dataset.bookToken === saved.book_token
        && (getChangedDescriptionFields().length > 0 || list.contains(document.activeElement));
    if (isInUse || list.dataset.content === content) { return; }
    list.innerHTML = saved.characters.map((row, index) => {
        const name = row.state
            ? `${row.speaker} · ${t('voices.recovery.state-option', '{gender} · {age} · state {number}', {gender: row.state.gender, age: row.state.age_group.replaceAll('_', ' '), number: row.state.state_number})}`
            : row.speaker;
        const notes = [getPersonaTraitsText(row.traits),
            row.ref_text ? t('voices.persona-parts.line', 'The new voice speaks this line: {line}', {line: row.ref_text}) : '',
            row.outdated ? t('voices.persona-parts.outdated', 'The script changed after this persona was made.') : ''].filter(Boolean);
        return `<div class="mb-3">
            <label class="form-label small fw-bold mb-1" for="persona-step-${index}">${escapeHtml(name)}</label>
            <textarea class="form-control form-control-sm" id="persona-step-${index}" rows="2" maxlength="4000" aria-describedby="persona-step-note-${index}" data-speaker="${escapeHtml(row.speaker)}" data-version="${escapeHtml(row.version_id || '')}" placeholder="${escapeHtml(t('voices.persona-parts.placeholder', 'No voice description yet. Run part 2, or write one here.'))}" onchange="savePersonaDescriptions()"></textarea>
            <div class="form-text" id="persona-step-note-${index}">${notes.map(note => `<div>${escapeHtml(note)}</div>`).join('')}</div>
        </div>`;
    }).join('') || `<p class="small text-muted mb-0">${escapeHtml(t('voices.persona-parts.empty', 'Nothing is saved for this book yet. Run part 1 first.'))}</p>`;
    // A value set here keeps a first empty line, which the HTML parser would drop.
    list.querySelectorAll('textarea').forEach((field, index) => {
        field.value = saved.characters[index].description;
        field.dataset.saved = field.value.trim();
    });
    list.dataset.bookToken = saved.book_token;
    list.dataset.content = content;
}

// Save every changed description, one after another. -> false when one of them is not saved, or when the
// book changed since the call. A part that waits for this save must not start on the other book.
function savePersonaDescriptions() {
    const list = document.getElementById('persona-steps-list');
    const bookToken = list.dataset.bookToken;
    const isCurrent = () => list.dataset.bookToken === bookToken;
    personaDescriptionSave = personaDescriptionSave.then(async () => {
        let isComplete = true;
        for (const field of getChangedDescriptionFields()) {
            if (!isCurrent()) { break; }
            const description = field.value.trim();
            try {
                if (!description) { throw new Error(t('voices.persona-parts.description-empty', 'A voice description cannot be empty.')); }
                await API.post('/api/persona/steps', {speaker: field.dataset.speaker,
                    version_id: field.dataset.version || null, book_token: bookToken, description});
                if (!isCurrent()) { break; }
                field.dataset.saved = description;
                delete list.dataset.content;
                field.removeAttribute('aria-invalid');
                setPersonaPartsStatus(t('voices.persona-parts.description-saved', 'Voice description saved for {speaker}.', {speaker: field.dataset.speaker}));
            } catch (e) {
                if (!isCurrent()) { break; }
                isComplete = false;
                field.setAttribute('aria-invalid', 'true');
                setPersonaPartsStatus(getActionErrorMessage(t('voices.persona-parts.save-failed', 'The voice description for {speaker} is not saved', {speaker: field.dataset.speaker}), e, t('voices.persona-parts.save-failed-recovery', 'Your text is still in the field. Correct it, or copy it and reload Voices.')));
                break;
            }
        }
        return isComplete && isCurrent();
    });
    return personaDescriptionSave;
}

// Parts 1 and 2 for all characters drop the descriptions that are saved. -> false when the user keeps them.
async function confirmDescriptionLoss(stage) {
    const saved = await API.get('/api/persona/steps');
    const count = saved.characters.filter(row => row.description).length;
    if (!count) { return true; }
    return await showConfirm(
        t('voices.persona-parts.replace', '"{part}" for all characters removes the saved voice descriptions ({count}), with your edits. To keep them, cancel and set "Apply to" to only the characters without a voice.', {part: getPersonaPartName(stage), count}),
        {title: t('voices.persona-parts.replace-title', 'Replace the saved voice descriptions?'), actionLabel: t('voices.persona-parts.replace-action', 'Replace'), danger: true});
}

// The last line of the run that says something, so not the exit code of the task.
function getPersonaPartError(logs) {
    return logs.map(line => String(line).trim()).filter(line => line && !/^Task persona /.test(line)).pop() || '';
}

// Say how the part ended, and what the user can do next. -> the same text for the toast
function onPersonaPartDone(status, failed) {
    const logs = status.logs || [];
    let text;
    if (failed) {
        text = t('voices.persona-parts.failed', '"{part}" stopped: {error}', {part: getPersonaPartName(status.stage), error: getPersonaPartError(logs)});
    } else if (!logs.some(line => /^Task persona completed successfully\.$/.test(String(line).trim()))) {
        text = t('voices.persona-parts.stopped', '"{part}" was stopped. What it saved until then is kept.', {part: getPersonaPartName(status.stage)});
    } else if (status.stage === 'personas') {
        text = t('voices.persona-parts.personas-done', 'Part 1 is finished, and no voice was changed. Choose voices yourself now, or run part 2.');
    } else if (status.stage === 'descriptions') {
        text = t('voices.persona-parts.descriptions-done', 'Part 2 is finished, and no voice was changed. Check and edit the voice descriptions here, then run part 3.');
        document.getElementById('persona-steps-panel').open = true;
    } else {
        text = t('voices.persona-parts.voices-done', 'Part 3 is finished. Listen to the voices on the character cards.');
    }
    setPersonaPartsStatus(text);
    return text;
}
