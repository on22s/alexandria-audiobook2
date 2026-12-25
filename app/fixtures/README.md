# Attribution fixtures

The local-book gold fixtures in this directory were replaced with synthetic
fixtures marked `"synthetic": true` under Rule 27. Private book passages
and character labels are kept out of the public repository.

- `attribution_gold*.json` (non-PDNC) — synthetic speaker-attribution
  fixtures preserving alias groups, phonetic aliases, and `UNNAMED`/`UNKNOWN`
  sentinel coverage for unit tests.
- `adjudication_*.json` — counts-only summaries of historical adjudications.
- `alice_pd_listening.json`, `voice_presentation_733.json` — public-domain
  Project Gutenberg fixtures.
- `attribution_gold_pdnc_*.json` — frozen pending an owner licence policy
  decision (see `THIRD_PARTY_NOTICES.md` and `tools/audit/pending_licence_files.json`).
