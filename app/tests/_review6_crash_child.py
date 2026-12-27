"""Child writer used by test_review6_crash: die at a cast/state publication."""
import os
import sys
from pathlib import Path
from unittest.mock import patch

root = Path(sys.argv[1])
boundary = sys.argv[2]
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fastapi import BackgroundTasks  # noqa: E402
from routers import script  # noqa: E402
import core  # noqa: E402
from tests.refactor_patch_helpers import patch_family  # noqa: E402
from tests.script_router_family import SCRIPT_ROUTER_FAMILY  # noqa: E402

states = {'script': {'running': False, 'logs': [], 'cancel': False}}
core.process_state = states
core._task_claims = {}
core._gpu_leases = {}

original = script.apply_book_state_locked


def publish(*args, **kwargs):
    if boundary == 'before':
        os._exit(95)
    import book_state_transaction as books
    from tests.test_support import intercept_book_publications

    def dead(_target):
        os._exit(96)

    with intercept_book_publications(books, after=dead):
        return original(*args, **kwargs)


patches = [
    patch_family(SCRIPT_ROUTER_FAMILY, 'DATA_DIR', str(root)),
    patch_family(SCRIPT_ROUTER_FAMILY, 'SCRIPT_PATH', str(root / 'annotated_script.json')),
    patch_family(SCRIPT_ROUTER_FAMILY, 'CONFIG_PATH', str(root / 'config.json')),
    patch_family(SCRIPT_ROUTER_FAMILY, 'apply_book_state_locked', side_effect=publish),
    patch_family(SCRIPT_ROUTER_FAMILY, 'check_global_gpu_lock'),
    patch_family(SCRIPT_ROUTER_FAMILY, 'get_active_reasoning_effort', return_value=None),
    patch_family(SCRIPT_ROUTER_FAMILY, 'reserve_background_task', return_value='b' * 32),
    patch.object(core, 'process_state', states),
    patch_family(SCRIPT_ROUTER_FAMILY, 'process_state', states),
    patch.object(core, '_task_claims', {'script': {'id': 'b' * 32, 'phase': 'pending'}}),
    patch.object(core, '_gpu_leases', {}),
    patch.object(core, 'acquire_gpu_lock', return_value=None),
]
for item in patches:
    item.__enter__()

script.start_script_generation(BackgroundTasks(), str(root / 'book.txt'),
                               script.GenerateScriptRequest(start_over=True))
os._exit(3)
