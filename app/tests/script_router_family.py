"""Module family for patching helpers split out of routers.script (#4261)."""

import batch_script_jobs
import epub_text_import
import script_recovery_admission
import skip_source_check
import upload_store
from routers import script as script_router

SCRIPT_ROUTER_FAMILY = (
    script_router,
    epub_text_import,
    upload_store,
    skip_source_check,
    script_recovery_admission,
    batch_script_jobs,
)
