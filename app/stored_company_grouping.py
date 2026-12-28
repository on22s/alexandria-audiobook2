"""Recognise saved company-suffix layouts at the editor recovery boundary."""
import project
from qwen_align import TTS_UNGUARDED_COMPANY_SUFFIXES


def find_stored_chunk_grouping(script, chunks, matches):
    """Try the established layouts, then the former company-suffix cuts."""
    stored_key = project.get_chunk_content_key(chunks)
    compatible_content = False

    def check_layout(groups, stored):
        nonlocal compatible_content
        if matches(groups, stored):
            return True
        if not compatible_content:
            grouped_key = project.get_chunk_content_key(groups)
            compatible_content = (stored_key is None or grouped_key is None or
                                  grouped_key == stored_key)
        return False

    profile, groups = project.find_stored_chunk_grouping(script, chunks, check_layout)
    if profile is not None or not compatible_content:
        return profile, groups

    for coalesce_breaks in (True, False):
        if not coalesce_breaks and not any(
                project.has_scene_break(str(row.get('text') or '')) for row in script):
            break
        profiles = [profile for profile in project.get_chunk_grouping_profiles(script)
                    if profile['sentence_cuts'] and profile['terminal_abbreviations'] is True
                    and not profile['keep_together']]
        for index, profile in enumerate(profiles):
            # These books are older than #3768, so they have its former breaks.
            profile = dict(profile, terminal_abbreviations=TTS_UNGUARDED_COMPANY_SUFFIXES,
                           contextual_breaks=False, strip_struck_text=False)
            if not coalesce_breaks:
                profile['coalesce_scene_breaks'] = False
            groups = project.group_into_chunks(script, include_source_indices=True, **profile)
            if matches(groups, chunks):
                return profile, groups
            if index == 0 and stored_key is not None:
                grouped_key = project.get_chunk_content_key(groups)
                if grouped_key is not None and grouped_key != stored_key:
                    break
    return None, None
