        let isPlayingSequence = false;
        let playbackSequenceEpoch = 0;
        let sequencePauseTimer = null;
        const SEQUENCE_READY_TIMEOUT_MS = 10000;

        window.stopOthers = (id) => {
            if (isPlayingSequence) { return; } // Sequence player handles its own logic
            document.querySelectorAll('audio').forEach(audio => {
                if (audio.dataset.id !== String(id)) {
                    audio.pause();
                }
            });
        };

        window.playSequence = async () => {
            const sequenceEpoch = ++playbackSequenceEpoch;
            isPlayingSequence = true;
            clearTimeout(sequencePauseTimer);
            sequencePauseTimer = null;
            const isCurrentSequence = () => isPlayingSequence && sequenceEpoch === playbackSequenceEpoch;
            const btn = document.getElementById('btn-play-seq');
            btn.innerHTML = `<i class="fas fa-stop me-1"></i>${escapeHtml(t('editor.sequence.stop', 'Stop'))}`;
            btn.onclick = stopSequence;
            btn.classList.replace('btn-primary', 'btn-danger');

            let currentIndex = 0;
            let skippedCount = 0;
            let pausePlan = new Map();
            let trimPlan = new Map();
            let playableIds = null;
            let lastPlayedId = null;
            let lastPlayedEndedAt = null;
            let skippedSinceLastPlayed = false;
            try {
                const plan = await API.get('/api/chunks/playback_plan');
                if (!isCurrentSequence()) { return; }
                pausePlan = new Map(((plan && plan.pauses) || []).map(
                    row => [Number(row.chunk_id), Number(row.pause_ms)]));
                const trims = plan && Array.isArray(plan.trims) ? plan.trims : null;
                trimPlan = new Map((trims || []).filter(row => row
                    && Number.isFinite(Number(row.chunk_id))
                    && Number.isFinite(Number(row.start_ms))
                    && Number.isFinite(Number(row.end_ms))
                    && Number(row.end_ms) > Number(row.start_ms)).map(row => [Number(row.chunk_id), {
                    start_ms: Number(row.start_ms),
                    end_ms: Number(row.end_ms)}]));
                // An explicit empty trim list means nothing decodable is
                // playable. Only an older payload without trims falls open.
                playableIds = trims ? new Set(trimPlan.keys()) : null;
            } catch (error) {
                if (!isCurrentSequence()) { return; }
                console.error('Playback timing plan failed:', error);
                showActionError(t('editor.playback.timing-failed', 'Could not load playback timing'), error, t('editor.playback.timing-failed-recovery', 'Check the reported error and your connection, then try playing the sequence again.'), 'warning');
                stopSequence();
                return;
            }

            const getAudioId = (audio) => {
                const direct = audio.dataset && audio.dataset.id;
                if (direct !== undefined && direct !== null && direct !== '') {
                    return Number(direct);
                }
                const row = audio.closest('tr');
                return row && row.dataset ? Number(row.dataset.id) : NaN;
            };
            const getTrim = (chunkId) => trimPlan.get(chunkId) || null;
            const isPlayable = (audio) => {
                if (!getChunkPlayerSource(audio)) { return false; }
                const chunkId = getAudioId(audio);
                return playableIds === null || playableIds.has(chunkId);
            };
            const fetchGap = async (fromId, toId) => {
                if (!Number.isFinite(fromId) || !Number.isFinite(toId)) { return 0; }
                try {
                    const response = await API.get(
                        `/api/chunks/playback_gap?from_id=${fromId}&to_id=${toId}`);
                    const pause = Number(response && response.pause_ms);
                    return Number.isFinite(pause) && pause > 0 ? pause : 0;
                } catch (error) {
                    console.error('Playback gap lookup failed:', error);
                    return 0;
                }
            };
            const schedule = (delay, callback) => {
                if (delay > 0) {
                    sequencePauseTimer = setTimeout(() => {
                        sequencePauseTimer = null;
                        if (isCurrentSequence()) { callback(); }
                    }, delay);
                } else {
                    callback();
                }
            };
            const scheduleGap = (delay, callback) => {
                // The gap starts when the previous chunk ended, not when this
                // one became ready or when a failed play attempt returned.
                const elapsed = lastPlayedEndedAt === null
                    ? 0 : Math.max(0, Date.now() - lastPlayedEndedAt);
                const remaining = Number.isFinite(Number(delay))
                    ? Math.max(0, Number(delay) - elapsed) : 0;
                schedule(remaining, callback);
            };
            const finish = () => {
                stopSequence();
                if (skippedCount > 0) {
                    showToast(t('editor.sequence.finished', 'Play Sequence finished - {count} chunk(s) skipped due to playback errors', {count: skippedCount}), 'warning');
                }
            };
            const startAudio = (audio, chunkId) => {
                if (typeof audio._clearSequenceAttempt === 'function') {
                    audio._clearSequenceAttempt();
                }
                const trim = getTrim(chunkId);
                const startMs = trim && Number.isFinite(trim.start_ms) ? trim.start_ms : 0;
                // Always reset, including a zero trim start: a word-timing
                // seek or an inline preview may have left this element
                // mid-clip.
                try { audio.currentTime = startMs / 1000; } catch (error) {}
                let advanced = false;
                let trimTimer = null;
                const clearAttempt = () => {
                    if (trimTimer !== null) {
                        clearTimeout(trimTimer);
                        trimTimer = null;
                    }
                    audio.onended = null;
                    audio.onerror = null;
                    audio.ontimeupdate = null;
                    if (audio._clearSequenceAttempt === clearAttempt) {
                        delete audio._clearSequenceAttempt;
                    }
                };
                audio._clearSequenceAttempt = clearAttempt;
                const advanceOnce = (isSkip) => {
                    if (advanced || !isCurrentSequence()) { return; }
                    advanced = true;
                    clearAttempt();
                    if (isSkip) {
                        skippedCount++;
                        skippedSinceLastPlayed = true;
                    } else {
                        lastPlayedId = chunkId;
                        lastPlayedEndedAt = Date.now();
                        skippedSinceLastPlayed = false;
                    }
                    currentIndex++;
                    playNext();
                };
                if (trim && Number.isFinite(trim.end_ms)) {
                    const stopAtTrimEnd = () => {
                        if (!advanced && isCurrentSequence()
                                && audio.currentTime * 1000 >= trim.end_ms - 15) {
                            try { audio.pause(); } catch (error) {}
                            advanceOnce(false);
                        }
                    };
                    audio.ontimeupdate = stopAtTrimEnd;
                    // timeupdate is only ~4 Hz; schedule the canonical end too
                    // so the kept tail is not left audible.
                    const remaining = trim.end_ms - startMs;
                    if (remaining > 0) {
                        trimTimer = setTimeout(() => {
                            trimTimer = null;
                            if (!advanced && isCurrentSequence() && !audio.paused) {
                                stopAtTrimEnd();
                            }
                        }, remaining + 10);
                    }
                }
                audio.onended = () => advanceOnce(false);
                audio.onerror = () => {
                    console.error('Audio error, skipping');
                    advanceOnce(true);
                };
                const playPromise = audio.play();
                if (playPromise !== undefined) {
                    playPromise.catch(e => {
                        console.error('Play failed (empty or skipped):', e);
                        advanceOnce(true);
                    });
                }
            };
            const playNext = () => {
                if (!isCurrentSequence()) { return; }
                const audios = Array.from(document.querySelectorAll('.chunk-audio'));
                while (currentIndex < audios.length && !isPlayable(audios[currentIndex])) {
                    if (getChunkPlayerSource(audios[currentIndex])) {
                        skippedCount++;
                        skippedSinceLastPlayed = true;
                    }
                    currentIndex++;
                }
                if (currentIndex >= audios.length) { finish(); return; }
                const audio = ensureChunkAudio(audios[currentIndex]);
                const chunkId = getAudioId(audio);
                const tr = audio.closest('tr');
                document.querySelectorAll('tr').forEach(r => r.classList.remove('table-primary'));
                tr.classList.add('table-primary');
                scrollEditorChunkRowIntoView(tr);

                const ready = () => {
                    if (!isCurrentSequence()) { return; }
                    const apply = () => {
                        if (isCurrentSequence()) { startAudio(audio, chunkId); }
                    };
                    if (lastPlayedId === null) { apply(); return; }
                    if (!skippedSinceLastPlayed) {
                        scheduleGap(Number(pausePlan.get(lastPlayedId)) || 0, apply);
                        return;
                    }
                    fetchGap(lastPlayedId, chunkId).then(delay => {
                        if (isCurrentSequence()) { scheduleGap(delay, apply); }
                    });
                };
                if (typeof audio.addEventListener === 'function'
                        && audio.readyState !== undefined && audio.readyState < 3) {
                    let readyTimer = null;
                    let settled = false;
                    function clearReady() {
                        audio.removeEventListener('canplay', onReady);
                        audio.removeEventListener('error', onError);
                        if (readyTimer !== null) {
                            clearTimeout(readyTimer);
                            readyTimer = null;
                        }
                        if (audio._clearSequenceAttempt === clearReady) {
                            delete audio._clearSequenceAttempt;
                        }
                    }
                    function skipUnready() {
                        if (settled) { return; }
                        settled = true;
                        clearReady();
                        if (!isCurrentSequence()) { return; }
                        skippedCount++;
                        skippedSinceLastPlayed = true;
                        currentIndex++;
                        playNext();
                    }
                    function onReady() {
                        if (settled) { return; }
                        settled = true;
                        clearReady();
                        if (isCurrentSequence()) { ready(); }
                    }
                    function onError() {
                        skipUnready();
                    }
                    audio.addEventListener('canplay', onReady);
                    audio.addEventListener('error', onError);
                    audio._clearSequenceAttempt = clearReady;
                    readyTimer = setTimeout(skipUnready, SEQUENCE_READY_TIMEOUT_MS);
                    if (audio.preload !== 'auto' || audio.networkState === undefined || audio.networkState === 0) {
                        audio.preload = 'auto';
                        try { audio.load(); } catch (error) {}
                    }
                } else {
                    ready();
                }
            };

            playNext();
        };

        window.stopSequence = () => {
            clearTimeout(sequencePauseTimer);
            sequencePauseTimer = null;
            playbackSequenceEpoch++;
            isPlayingSequence = false;
            document.querySelectorAll('audio').forEach(a => {
                if (typeof a._clearSequenceAttempt === 'function') {
                    try { a._clearSequenceAttempt(); } catch (error) {}
                }
                delete a._clearSequenceAttempt;
                a.pause();
                a.currentTime = 0;
                a.onended = null;
                a.onerror = null;
                a.ontimeupdate = null;
            });
            document.querySelectorAll('tr').forEach(r => r.classList.remove('table-primary'));

            const btn = document.getElementById('btn-play-seq');
            if (btn) {
                btn.innerHTML = `<i class="fas fa-play me-1"></i>${escapeHtml(t('editor.toolbar.play-sequence', 'Play Sequence'))}`;
                btn.onclick = playSequence;
                btn.classList.replace('btn-danger', 'btn-primary');
            }
        };

        window.retirePlaybackSequence = () => {
            if (isPlayingSequence) { stopSequence(); }
        };
