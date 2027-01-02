"""Module family for patching helpers split out of pass_quality (#4261)."""

import pass_quality
import roxy_alias_identity
import roxy_auto_quote_roles
import roxy_checkpoint_legacy
import roxy_checkpoint_prefix
import roxy_divider_rows
import roxy_quote_marks
import roxy_quote_region_match
import roxy_quote_regions
import roxy_quote_source_evidence
import roxy_quote_vocabulary
import roxy_segment_quality
import roxy_single_quote_spans
import roxy_speaker_phrases
import roxy_system_quotes

PASS_QUALITY_FAMILY = (
    pass_quality,
    roxy_quote_vocabulary,
    roxy_quote_marks,
    roxy_alias_identity,
    roxy_speaker_phrases,
    roxy_quote_source_evidence,
    roxy_auto_quote_roles,
    roxy_single_quote_spans,
    roxy_quote_regions,
    roxy_system_quotes,
    roxy_quote_region_match,
    roxy_divider_rows,
    roxy_segment_quality,
    roxy_checkpoint_legacy,
    roxy_checkpoint_prefix,
)
