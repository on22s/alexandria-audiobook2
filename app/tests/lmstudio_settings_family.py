"""Module family for patching helpers split out of lmstudio_settings (#4403)."""

import lmstudio_settings
import sylvaril_benchmark_identity
import sylvaril_endpoint_url
import sylvaril_gpu_probe
import sylvaril_llama_props
import sylvaril_lms_reload
import sylvaril_lms_status
import sylvaril_load_settings
import sylvaril_profiles
import sylvaril_remote_shell
import sylvaril_status_cache
import sylvaril_token_budget

LMSTUDIO_SETTINGS_FAMILY = (
    lmstudio_settings,
    sylvaril_token_budget,
    sylvaril_endpoint_url,
    sylvaril_profiles,
    sylvaril_benchmark_identity,
    sylvaril_remote_shell,
    sylvaril_gpu_probe,
    sylvaril_load_settings,
    sylvaril_lms_status,
    sylvaril_status_cache,
    sylvaril_lms_reload,
    sylvaril_llama_props,
)
