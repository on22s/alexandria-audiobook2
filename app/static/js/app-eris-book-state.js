        let currentBookFilename = '';
        window._bookSelectionEpoch = 0;
        function applyCurrentBookFilename(filename) {
            window.resetDocxPreview?.();
            window.renderEpubExtractionReport?.(null);
            window.retirePlaybackSequence?.();
            window._selectedUploadIdentity = null;
            currentBookFilename = typeof filename === 'string' ? filename : '';
            window._scriptRecoveryBookEpoch = (window._scriptRecoveryBookEpoch || 0) + 1;
            window._scriptRecoveryGeneration = (window._scriptRecoveryGeneration || 0) + 1;
            window._scriptRecoveryPending = false;
            window._scriptRecoveryConfirmed = null;
            window._scriptRetryAction = null;
            window._scriptRecoveryDetail = null;
            const recoveryRetryBtn = document.getElementById('btn-retry-script');
            if (recoveryRetryBtn) { recoveryRetryBtn.style.display = 'none'; }
            const recoveryPanel = document.getElementById('script-recovery-panel');
            if (recoveryPanel) { recoveryPanel.style.display = 'none'; recoveryPanel.innerHTML = ''; }
            window.refreshScriptRetryToolbar?.();
            const acceptedEpoch = window._bookSelectionEpoch;
            Promise.resolve().then(() => {
                if (window._bookSelectionEpoch === acceptedEpoch && !window._scriptRecoveryRunActive) {
                    window.refreshScriptRecovery?.();
                }
            });
            window.resetScriptIngestFacts?.();
            window.renderPendingCount?.(null);
            window.invalidateEditorIntegrity?.();
            window.resetEditorReview?.();
            window.resetPronunciationBook?.();
            window.loadBracketRoles?.();
            // A reloaded script can change even when its filename stays the same.
            window.resetSpeakerLabelReview?.();
            window.clearCharacterAliases?.();
            window.resetCharacterRosterBook?.();
            window.resetExportMasteringView?.(); window.resetExportQualityView?.(); window.resetAbsPreview?.();
            window.resetEditorRepairPreview?.();
            window.resetCalibreSourceView?.();
            window.resetReadalongViews?.();
            window.invalidateBookWorkspace?.();
            window.resetSourceScopeBook?.();
            window.resetM4bPublicationBook?.();
            window.resetSingleVoiceBook?.();
            window.resetPersonaPartsBook?.();
            window.resetTranslatedEditionBook?.();
            window.refreshReviewRestart?.();
        }
        function enqueueBookSelection(request, action) {
            const previous = window._existingUploadSelectionPending || Promise.resolve();
            const pending = (async () => {
                await previous.catch(() => {});
                if (window._existingUploadSelectionRequest !== request) { return; }
                return action();
            })();
            window._existingUploadSelectionPending = pending;
            const clearPending = () => {
                if (window._existingUploadSelectionPending === pending) { window._existingUploadSelectionPending = null; }
            };
            pending.then(clearPending, clearPending);
            return pending;
        }
        function getCurrentBookName(fallback = 'book') {
            return currentBookFilename.trim().replace(/\.[^.]+$/, '') || fallback;
        }
