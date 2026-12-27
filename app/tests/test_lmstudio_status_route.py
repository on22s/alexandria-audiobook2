import unittest
from unittest.mock import patch

from routers import system
import julie_config_secrets
import julie_config_validation
import julie_gpu_stats
from tests.refactor_patch_helpers import patch_family


class LmStudioStatusRouteTest(unittest.IsolatedAsyncioTestCase):
    async def test_status_uses_the_active_profile_not_the_stale_mirror(self):
        config = {
            "llm_mode": "remote", "llm_remote_ssh": "tnr-0",
            "llm": {"base_url": "http://local:8090/v1", "model_name": "local", "api_key": "stale-fixture"},
            "llm_remote": {"base_url": "http://remote:8090/v1",
                           "model_name": "remote", "api_key": "active-fixture"},
        }
        with patch_family((system, julie_config_secrets, julie_config_validation, julie_gpu_stats), "load_app_config", return_value=config), \
             patch.object(system, "get_current_status",
                          return_value={"available": True}) as current:
            result = await system.lmstudio_status()
        self.assertEqual("remote", result["model"])
        self.assertEqual("http://remote:8090/v1", current.call_args.args[1])
        self.assertTrue(result["remote"])
        self.assertEqual("active-fixture", current.call_args.kwargs["api_key"])
