"""Shared module tuple for patching names across the split voices router (#4261)."""

from routers import voices
import rudeus_voice_common
import rudeus_voice_delivery
import rudeus_voice_matching
import rudeus_voice_mutations
import rudeus_voice_save_preview
import rudeus_voice_schemas
import rudeus_voice_suggest
import rudeus_voice_timeline

VOICE_ROUTE_MODULES = (
    voices,
    rudeus_voice_schemas,
    rudeus_voice_common,
    rudeus_voice_timeline,
    rudeus_voice_mutations,
    rudeus_voice_delivery,
    rudeus_voice_save_preview,
    rudeus_voice_matching,
    rudeus_voice_suggest,
)
