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
