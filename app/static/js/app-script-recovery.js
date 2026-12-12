/** Read the server's recovery status for the panel or the Retry button. */
function readScriptRecoveryStatus(includeDetail = false) {
    return API.get(includeDetail
        ? '/api/generate_script/recovery?include_detail=true'
        : '/api/generate_script/recovery');
}

/** @param {ScriptRecoveryStatus} status */
function getScriptRecoveryAction(status) {
    return status.start_over_required === true ? 'restart'
        : status.recoverable === true ? 'retry' : 'none';
}

/** @param {string | undefined} key */
function getStartOverRefusalKind(key) {
    switch (key) {
        case 'safety.generation.recovery_setup_changed': return 'setup';
        case 'safety.generation.recovery_source_cut': return 'source';
        case 'script.recovery.cast-changed-detail': return 'cast';
        case 'safety.generation.recovery_identity_refusal':
        case 'safety.generation.recovery_evidence_refusal':
        case 'safety.generation.recovery_proof_refusal':
        case 'safety.generation.recovery_destination_refusal':
        case 'safety.generation.recovery_shape_refusal': return 'refused';
        default: return null;
    }
}
