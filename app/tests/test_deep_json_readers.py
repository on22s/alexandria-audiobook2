"""Every reader that treats too deeply nested JSON as missing data has a recorded reason."""
import ast
from collections import Counter
from pathlib import Path
import unittest

APP = Path(__file__).parent.parent

# A reader may use its default only when nothing can be lost or repeated because the file looked empty.
# If the user, the page or a later step can save the answer back, pass raise_on_recursion=True instead.
REVIEWED_READERS = {
    "a later check in the same operation refuses the default, or an unreadable file keeps its safe meaning": """
        benchmark_core.py:load_resumable_benchmark_report find_nicknames.py:get_existing_aliases
        elinalise_failed_previews.py:__init__ elinalise_voice_config.py:save_generated_voice_config
        ariel_editor_views.py:_ensure_editor_integrity_locked routers/ariel_readalong.py:_require_readaloud_timing_current
        routers/ariel_readalong.py:_get_current_readalong_identity routers/ariel_readalong.py:_validated_epub_bytes*2
        routers/ruijerd_script_generation.py:_snapshot_script_sync
        routers/ruijerd_script_generation.py:_is_completed_other_selection_checkpoint routers/ruijerd_script_generation.py:start_script_generation*3
        routers/ruijerd_script_generation.py:generate_script ruijerd_script_recovery_admission.py:ensure_script_recovery_response
        ruijerd_script_recovery_admission.py:_read_failure_admission routers/ruijerd_script_generation.py:_read_script_retry_state
        routers/ruijerd_script_generation.py:_cancel_admitted_script routers/ruijerd_script_review.py:get_current_cast_list_target
        routers/ruijerd_script_generation.py:start_book_preflight rudeus_voice_mutations.py:get_validated_voice_changes
        script_recovery_facts.py:is_checkpoint_from_different_source
        script_recovery_facts.py:has_selected_source_checkpoint script_recovery_guard.py:_get_prepared_text_sha256
        sound_design_delivery.py:ensure_sound_delivery_stage sylphiette_three_pass_checkpoint.py:_load_three_pass_checkpoint
        """,
    "only the display uses the default, and saving reasons explicitly requires a readable file": """
        alias_registry_apply.py:get_alias_reasons
        """,
    "the caller handled RecursionError with the same answer before": """
        cliff_speaker_dedupe.py:_remap_voice_config ruijerd_script_requests.py:_read_annotated_script_comparison
        routers/voice_library.py:_read_saved_book_voices routers/voice_library.py:_get_saved_script_counts
        script_recovery_facts.py:get_saved_script_recovery_manifest
        """,
    "only shown, logged or used to find a file, and never saved back": """
        benchmark_environment.py:_get_voicelab_config_snapshot
        benchmark_environment.py:load_environment_baseline casting_catalog.py:_designer_voices
        elinalise_persona_parts.py:_get_valid_record elinalise_persona_parts.py:get_traits
        generate_personas.py:get_reported_failures hf_utils.py:get_local_builtin_manifest
        hf_utils.py:is_adapter_downloaded project.py:preview_chapter_filenames
        routers/ariel_exports.py:_get_chapter_export_listing_locked routers/ariel_exports.py:_get_listed_chapter_path
        routers/ariel_exports.py:_build_chapter_zip_response routers/ruijerd_script_generation.py:get_book_preflight_result*2
        routers/ruijerd_script_generation.py:get_completed_book_preflight_summary*2 routers/ruijerd_script_review.py:_get_alias_editor
        routers/voicelab.py:voicelab_inspect sylphiette_three_pass_preflight.py:get_preflight_sample_info
        """,
}


def get_default_readers(source, name):
    """Count calls that can return a default, including those with a conditional policy."""
    readers = Counter()
    if "safe_load_json" not in source:
        return readers
    tree = ast.parse(source)
    names = {"safe_load_json"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            names.update(item.asname for item in node.names if item.name == "safe_load_json" and item.asname)

    def visit(node, function):
        for child in ast.iter_child_nodes(node):
            inside = child.name if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) else function
            if isinstance(child, ast.Call):
                called = getattr(child.func, "id", getattr(child.func, "attr", None))
                strict = any(k.arg == "raise_on_recursion" and isinstance(k.value, ast.Constant)
                             and k.value.value is True for k in child.keywords)
                if called in names and not strict:
                    readers[f"{name}:{inside}"] += 1
            visit(child, inside)

    visit(tree, "<module>")
    return readers


class DeepJsonReaderTests(unittest.TestCase):
    def test_every_reader_that_uses_its_default_was_reviewed(self):
        reviewed = Counter()
        for names in REVIEWED_READERS.values():
            for name in names.split():
                name, _, count = name.partition("*")
                reviewed[name] += int(count or 1)
        found = Counter()
        for path in [*APP.glob("*.py"), *(APP / "routers").glob("*.py")]:
            found += get_default_readers(path.read_text(encoding="utf-8"), path.relative_to(APP).as_posix())
        self.assertEqual({}, dict(found - reviewed),
                         "Add raise_on_recursion=True if the answer can be saved back, or record why it cannot.")
        self.assertEqual({}, dict(reviewed - found), "Remove the readers that are gone.")

    def test_the_scan_exempts_only_unconditional_refusals(self):
        source = """
from utils import safe_load_json as load
safe_load_json(p)
async def one():
    utils.safe_load_json(p, {})
    load(p, raise_on_recursion=False)
    safe_load_json(p, raise_on_recursion=changed_only)
    return safe_load_json(p, raise_on_recursion=True)
"""
        self.assertEqual({"x.py:<module>": 1, "x.py:one": 3}, dict(get_default_readers(source, "x.py")))
