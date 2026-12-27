"""Module family for patching helpers split out of routers.script (#4261)."""

import ruijerd_batch_script_jobs
import ruijerd_epub_text_import
import ruijerd_script_recovery_admission
import ruijerd_skip_source_check
import ruijerd_upload_store
from routers import script as script_router

SCRIPT_ROUTER_FAMILY = (
    script_router,
    ruijerd_epub_text_import,
    ruijerd_upload_store,
    ruijerd_skip_source_check,
    ruijerd_script_recovery_admission,
    ruijerd_batch_script_jobs,
)
