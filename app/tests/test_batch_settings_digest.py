"""Batch admission keeps the worker's settings except for the cast options it already copied (#4727)."""
import copy
import unittest

import tests.hypothesis_profile  # noqa: F401
from hypothesis import example, given, strategies as st

from attribution_prompt_variants import USER_VARIANTS
from routers.ruijerd_script_batch import get_batch_admission_digest
from sylphiette_three_pass_settings import get_batch_config_digest, resolve_attribute_prompt


class BatchSettingsDigestTests(unittest.TestCase):
    @given(st.sampled_from(USER_VARIANTS), st.sampled_from(USER_VARIANTS), st.booleans())
    @example("default", "default", True)
    @example("default", "michel2_full", False)
    def test_naming_a_preset_changes_admission_only_if_it_changes_the_worker_prompt(self, variant, preset, incremental):
        generation = {"three_pass_attribute_prompt_variant": variant}
        cast = {"cast_list_incremental": incremental, "cast_list_source_chars": 15000, "cast_list_max_tokens": 4000}
        older = {"generation": {**generation, **cast}}
        named = {**older, "prompts": {"attribution_preset": preset}}
        before = copy.deepcopy(older)
        same_prompt = resolve_attribute_prompt(older) == resolve_attribute_prompt(named)
        self.assertEqual(same_prompt, get_batch_admission_digest(older) == get_batch_admission_digest(named))
        self.assertEqual(get_batch_config_digest({"generation": generation}), get_batch_admission_digest(older))
        self.assertEqual(before, older)
