# Legacy attribution audit — 2026-08-05

All 114 legacy-metadata artifacts are listed exactly once. Classification describes whether the recorded measurement can be used with today's fixtures; it does not turn accuracy into a product or perceptual conclusion.

## Counts

- `exploratory`: 83
- `historical_only`: 22
- `provisional`: 2
- `supported_measurement`: 7

`historical_only` means current-gold rescoring changes at least one judgment or cannot map at least one row. Original files remain preserved; their saved summaries were not rewritten.

## Per-artifact audit

| artifact | family | class | rows | changed scores | unmapped | dirty | problems |
|---|---|---|---:|---:|---:|---|---|
| `lora_serving_eval__a3b-iq1m-michel2_full-local-9070xt-pdnc9lite-low-schema-20260917.json` | lora_serving_eval | exploratory | 2655 | None | None | True | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__a3b-iq1m-off-michel2_full-pdnc9-tnr0-20260922.json` | lora_serving_eval | exploratory | 5310 | None | None | False | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__a3b-iq2xxs-default-local-9070xt-pdnc9lite-low-schema-20260917.json` | lora_serving_eval | exploratory | 2655 | None | None | True | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__a3b-iq2xxs-michel-local-9070xt-pdnc9lite-low-schema-20260917.json` | lora_serving_eval | exploratory | 2655 | None | None | True | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__a3b-iq2xxs-michel2-local-9070xt-pdnc9lite-low-schema-20260917.json` | lora_serving_eval | exploratory | 2655 | None | None | True | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__a3b-iq2xxs-michel2_full-local-9070xt-pdnc9lite-low-schema-20260917.json` | lora_serving_eval | exploratory | 2655 | None | None | True | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__a3b-iq2xxs-michel2_shot-local-9070xt-pdnc9lite-low-schema-20260917.json` | lora_serving_eval | exploratory | 2655 | None | None | True | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__a3b-iq2xxs-on-michel2_full-pdnc9-tnr0-20260922.json` | lora_serving_eval | exploratory | 5310 | None | None | False | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__a3b-iq3xxs-default-local-9070xt-pdnc9lite-low-schema-20260917.json` | lora_serving_eval | exploratory | 2655 | None | None | True | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__a3b-iq3xxs-michel2-local-9070xt-pdnc9lite-low-schema-20260917.json` | lora_serving_eval | exploratory | 2655 | None | None | True | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__a3b-iq3xxs-michel2_full-local-9070xt-pdnc9lite-low-schema-20260917.json` | lora_serving_eval | exploratory | 2655 | None | None | True | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__a3b-iq3xxs-on-michel2_full-pdnc9-tnr0-20260923.json` | lora_serving_eval | exploratory | 5310 | None | None | False | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__a3b-iq3xxs-rightsclean-michel2-adapter-michel2_full-tnr2-pdnc9lite-low-schema-20260917.json` | lora_serving_eval | exploratory | 5310 | None | None | True | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__a3b-q4kxl-on-michel2_full-pdnc9-tnr0-20260922.json` | lora_serving_eval | exploratory | 5310 | None | None | False | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__deepseek-v4-pro-api-pdnc_emma-batch25-thinking-off-default-20260917.json` | lora_serving_eval | exploratory | 998 | 0 | 0 | True | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__deepseek-v4-pro-api-pdnc_emma-batch25-thinking-off-michel2_full-20260917.json` | lora_serving_eval | exploratory | 998 | 0 | 0 | True | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__deepseek-v4-pro-api-pdnc_thesunalsorises-batch25-thinking-off-default-20260917.json` | lora_serving_eval | exploratory | 1759 | None | None | True | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__deepseek-v4-pro-api-pdnc_thesunalsorises-batch25-thinking-off-michel2_full-20260917.json` | lora_serving_eval | exploratory | 1759 | None | None | True | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__gemma4-e2b-w25-q4km-paired-michel2_full-tnr-0-pdnc9-20260927.json` | lora_serving_eval | exploratory | 5310 | None | None | True | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__goal13-pdnc28-base-michel2_full-deepseek-v4-pro-thinking-off-seg0926-attestoff-api-20260928.json` | lora_serving_eval | historical_only | 2517 | 2 | 2345 | False |  |
| `lora_serving_eval__goal13-pdnc28-base-michel2_full-qwen3-8b-seg0926-attestoff-local9070xt-20260927.json` | lora_serving_eval | historical_only | 2517 | 0 | 2345 | False |  |
| `lora_serving_eval__goal13-pdnc28-base-michel2_full-qwen35-9b-q4km-seg0926-attestoff-local9070xt-20260927.json` | lora_serving_eval | historical_only | 2517 | 2 | 2345 | False |  |
| `lora_serving_eval__goal13-pdnc28-base-michel2_full-qwen36-35b-a3b-iq1m-seg0926-attestoff-local9070xt-20260927.json` | lora_serving_eval | historical_only | 2517 | 2 | 2345 | False |  |
| `lora_serving_eval__goal13-pdnc28-base-michel2_full-qwen36-35b-a3b-iq2xxs-seg0926-attestoff-local9070xt-20260927.json` | lora_serving_eval | historical_only | 2517 | 2 | 2345 | False |  |
| `lora_serving_eval__goal13-pdnc28-base-michel2_full-qwen38-27b-q3kxl-seg0926-attestoff-local9070xt-20260927.json` | lora_serving_eval | historical_only | 2517 | 2 | 2345 | False |  |
| `lora_serving_eval__muse-gen3-scale0.25-pdnc8-pilot-tnr0-20260922.json` | lora_serving_eval | exploratory | 1262 | 0 | 1064 | False | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__muse-gen3-scale0.5-pdnc8-pilot-tnr0-20260922.json` | lora_serving_eval | exploratory | 1262 | 0 | 1064 | False | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__muse-gen3-scale1.0-pdnc8-pilot-tnr0-20260922.json` | lora_serving_eval | exploratory | 1262 | 0 | 1064 | False | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__muse-iq2xxs-nani-base-michel2_full-tnr2-pdnc9-20260924.json` | lora_serving_eval | exploratory | 2655 | None | None | True | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__muse-iq3m-base-michel2_full-tnr4-pdnc9-20260924.json` | lora_serving_eval | exploratory | 2655 | None | None | True | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__muse-iq3xxs-gen3-rightsclean-michel2_full-tnr2-pdnc9-20260923.json` | lora_serving_eval | exploratory | 5310 | None | None | True | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__muse-q3-michel2_full-tnr1-pdnc9lite-low-schema-20260917.json` | lora_serving_eval | exploratory | 2655 | None | None | True | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__muse-q4-kquant17-michel2_full-tnr4-pdnc9lite-low-schema-20260921.json` | lora_serving_eval | exploratory | 2655 | None | None | True | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__muse-q4-kquant17-rightsclean-lossfix-michel2_full-tnr4-pdnc9-rerun-b8-clean-20260922.json` | lora_serving_eval | exploratory | 1988 | None | None | False | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__muse-window25b-iq3xxs-paired-michel2_full-tnr-1h-pdnc9-20260924.json` | lora_serving_eval | exploratory | 5310 | None | None | True | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__muse-window25b-q4km-paired-michel2_full-tnr-0-pdnc9-20260924.json` | lora_serving_eval | exploratory | 5310 | None | None | True | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__nemotron3-ultra-paid-clean-mansfieldpark-michel2full-b8-low-20260922.json` | lora_serving_eval | exploratory | 734 | 0 | 0 | False | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__nemotron3-ultra-paid-clean-northangerabbey-michel2full-b8-low-20260922.json` | lora_serving_eval | exploratory | 672 | 0 | 0 | False | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__nemotron3-ultra-paid-clean-persuasion-michel2full-b8-low-20260922.json` | lora_serving_eval | exploratory | 309 | 0 | 0 | False | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__nemotron3-ultra-paid-clean-thesignofthefour-michel2full-b8-low-20260922.json` | lora_serving_eval | exploratory | 353 | 40 | 0 | False | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__nemotron3-ultra-paid-clean-thesunalsorises-michel2full-b8-low-20260922.json` | lora_serving_eval | exploratory | 1759 | None | None | False | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__qwen14-rightsclean-default-pdnc8-replication-tnr2-20260922.json` | lora_serving_eval | exploratory | 4620 | 0 | 3984 | False | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__qwen3-14b-rightsclean-default-tnr2-pdnc9lite-low-schema-20260917.json` | lora_serving_eval | exploratory | 5310 | None | None | True | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__qwen3-14b-rightsclean-michel2_full-tnr2-pdnc9lite-low-schema-20260917.json` | lora_serving_eval | exploratory | 5310 | None | None | True | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__qwen3-8b-window25-michel2v2-q2k-paired-michel2_full-tnr-2-pdnc9-20260928.json` | lora_serving_eval | exploratory | 5310 | None | None | True | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__qwen3-8b-window25-michel2v2-q2kl-paired-michel2_full-tnr-4-pdnc9-20260928.json` | lora_serving_eval | exploratory | 5310 | None | None | True | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__qwen3-8b-window25-michel2v2-q3km-paired-michel2_full-tnr-0-pdnc9-20260928.json` | lora_serving_eval | exploratory | 5310 | None | None | True | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__qwen3-8b-window25-michel2v2-q3ks-paired-michel2_full-tnr-0-pdnc9-20260928.json` | lora_serving_eval | exploratory | 5310 | None | None | True | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__qwen3-8b-window25-michel2v2-seed2-ud-q2kxl-paired-michel2_full-tnr-1-a100-pdnc9-20260928.json` | lora_serving_eval | exploratory | 5310 | None | None | True | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__qwen3-8b-window25-michel2v2-seed2-ud-q2kxl-paired-michel2_full-tnr-2-pdnc9-20260928.json` | lora_serving_eval | exploratory | 5310 | None | None | True | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__qwen3-8b-window25-michel2v2-seed3-ud-q2kxl-paired-michel2_full-tnr-1-a100-pdnc9-20260928.json` | lora_serving_eval | exploratory | 5310 | None | None | True | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__qwen3-8b-window25-michel2v2-seed3-ud-q2kxl-paired-michel2_full-tnr-2-pdnc9-20260928.json` | lora_serving_eval | exploratory | 5310 | None | None | True | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__qwen3-8b-window25-michel2v2-ud-iq2m-paired-michel2_full-tnr-2-pdnc9-20260928.json` | lora_serving_eval | exploratory | 5310 | None | None | True | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__qwen3-8b-window25-michel2v2-ud-iq3xxs-paired-michel2_full-tnr-4-pdnc9-20260928.json` | lora_serving_eval | exploratory | 5310 | None | None | True | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__qwen3-8b-window25-michel2v2-ud-q2kxl-paired-michel2_full-tnr-1-a100-pdnc9-20260928.json` | lora_serving_eval | exploratory | 5310 | None | None | True | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__qwen35-9b-iq4xs-small6-tnr0-20260923.json` | lora_serving_eval | exploratory | 6685 | None | None | True | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__qwen36-35b-a3b-iq1m-rightsclean-michel2-adapter-tnr0-pdnc2lite-michel2_full-reasoningoff-schema-20260917.json` | lora_serving_eval | exploratory | 1326 | 0 | 690 | True | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__qwen36-35b-a3b-iq1m-rightsclean-michel2-adapter-tnr0-pdnc2lite-michel2_full-reasoningon-schema-20260917.json` | lora_serving_eval | exploratory | 1326 | 0 | 690 | True | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__qwen36-35b-a3b-iq2xxs-rightsclean-michel2-adapter-tnr0-pdnc2lite-michel2_full-reasoningon-schema-20260917.json` | lora_serving_eval | exploratory | 1326 | 0 | 690 | True | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__qwen36-35b-a3b-iq3xxs-rightsclean-michel2-adapter-tnr0-pdnc2lite-michel2_full-reasoningon-schema-20260917.json` | lora_serving_eval | exploratory | 1326 | 0 | 690 | True | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__qwen36-35b-a3b-q4kxl-rightsclean-michel2-adapter-tnr0-pdnc2lite-michel2_full-reasoningon-schema-20260917.json` | lora_serving_eval | exploratory | 1326 | 0 | 690 | True | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__qwen38-27b-iq2-xxs-rightsclean-michel2-adapter-tnr4-pdnc2lite-michel2_full-reasoningon-schema-20260917.json` | lora_serving_eval | exploratory | 1326 | 0 | 690 | True | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__qwen38-27b-q1l-base-michel2_full-tnr0-pdnc9-20260924.json` | lora_serving_eval | exploratory | 2655 | None | None | True | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__qwen38-27b-q3-k-xl-rightsclean-michel2-adapter-tnr4-pdnc2lite-michel2_full-reasoningon-schema-20260917.json` | lora_serving_eval | exploratory | 1326 | 0 | 690 | True | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__qwen38-27b-q4-k-m-rightsclean-michel2-adapter-tnr4-pdnc2lite-michel2_full-reasoningoff-schema-20260917.json` | lora_serving_eval | exploratory | 1326 | 0 | 690 | True | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__qwen38-27b-q4-k-m-rightsclean-michel2-adapter-tnr4-pdnc2lite-michel2_full-reasoningon-schema-20260917.json` | lora_serving_eval | exploratory | 1326 | 0 | 690 | True | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__qwen38-iq2-rightsclean-pdnc8-tnr2-20260922.json` | lora_serving_eval | exploratory | 4620 | 0 | 3984 | False | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__qwen38-q3kxl-on-michel2_full-pdnc9-tnr2-20260922.json` | lora_serving_eval | exploratory | 5310 | None | None | False | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__qwen38-q4km-off-michel2_full-pdnc9-tnr4-20260922.json` | lora_serving_eval | exploratory | 5310 | None | None | True | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__qwen38-q4km-on-michel2_full-pdnc9-tnr4-20260922.json` | lora_serving_eval | exploratory | 5310 | None | None | False | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__qwen38-rightsclean-michel2-iq2xxs-paired-michel2_full-tnr-0-pdnc9-20260924.json` | lora_serving_eval | exploratory | 5310 | None | None | True | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__workerscheck-w1-20260924.json` | lora_serving_eval | exploratory | 318 | 0 | 0 | True | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__workerscheck2-w1-20260924.json` | lora_serving_eval | exploratory | 318 | 0 | 0 | True | recorded commit ancestry is not verified in current history |
| `lora_serving_eval__workerscheck2-w3-20260924.json` | lora_serving_eval | exploratory | 318 | 0 | 0 | True | recorded commit ancestry is not verified in current history |
| `pdnc_context_evidence__pilot__local-llamacpp.json` | pdnc_context_evidence | supported_measurement | 1200 | None | None | False |  |
| `pdnc_evidence__pilot__local-llamacpp.json` | pdnc_evidence | supported_measurement | 1200 | None | None | False |  |
| `pdnc_narrator_prior__clean-3book.json` | pdnc_narrator_prior | supported_measurement | 720 | None | None | False |  |
| `pdnc_narrator_prior__local-llamacpp-generic.json` | pdnc_narrator_prior | provisional | 240 | None | None | True |  |
| `pdnc_narrator_prior__local-llamacpp.json` | pdnc_narrator_prior | provisional | 480 | None | None | True |  |
| `pdnc_sequence__pilot__local-llamacpp.json` | pdnc_sequence | supported_measurement | 1200 | None | None | False |  |
| `pdnc_sequence__pilot__repeat2.json` | pdnc_sequence | supported_measurement | 1200 | None | None | False |  |
| `pdnc_targeted_sequence__pilot__local-llamacpp.json` | pdnc_targeted_sequence | supported_measurement | 1800 | None | None | False |  |
| `two_stage_attribution__all_rows_hint_20260914.json` | two_stage_attribution | historical_only | 2494 | 1 | 1224 | True |  |
| `two_stage_attribution__explicit_control.json` | two_stage_attribution | historical_only | 1823 | 2 | 1414 | False |  |
| `two_stage_attribution__explicit_explicit_hint.json` | two_stage_attribution | historical_only | 1823 | 2 | 1414 | False |  |
| `two_stage_attribution__explicit_inner_narration.json` | two_stage_attribution | historical_only | 1823 | 2 | 1414 | False |  |
| `two_stage_attribution__explicit_shuffled_roster.json` | two_stage_attribution | historical_only | 1823 | 2 | 1414 | False |  |
| `two_stage_attribution__explicit_speaker_not_addressee.json` | two_stage_attribution | historical_only | 1823 | 1 | 1414 | False |  |
| `two_stage_attribution__smoke.json` | two_stage_attribution | historical_only | 90 | 0 | 60 | False |  |
| `two_stage_attribution__usual_suspects_control_20260913.json` | two_stage_attribution | historical_only | 1213 | 1 | 488 | True |  |
| `two_stage_attribution__usual_suspects_dropped_20260913.json` | two_stage_attribution | historical_only | 1213 | 1 | 488 | True |  |
| `two_stage_attribution__usual_suspects_hint_20260914.json` | two_stage_attribution | historical_only | 1213 | 1 | 488 | True |  |
| `two_stage_attribution__usual_suspects_muse_reasoninglow_mt4096_20260914.json` | two_stage_attribution | historical_only | 1213 | 1 | 488 | False |  |
| `two_stage_attribution__usual_suspects_reasoning_20260914.json` | two_stage_attribution | exploratory | 1213 | 0 | 488 | False | recorded commit ancestry is not verified in current history |
| `two_stage_attribution_full.json` | two_stage_attribution | historical_only | 2494 | 0 | 1224 | False |  |
| `two_stage_attribution_narrator_w3200.json` | two_stage_attribution | historical_only | 200 | 9 | 0 | False |  |
| `two_stage_attribution_restricted.json` | two_stage_attribution | historical_only | 2494 | 0 | 1224 | False |  |
| `two_stage_attribution_riqua.json` | two_stage_attribution | supported_measurement | 1287 | None | None | False |  |
| `two_stage_attribution_w16000.json` | two_stage_attribution | exploratory | 600 | None | None | False | recorded commit ancestry is not verified in current history |
| `two_stage_attribution_w3200.json` | two_stage_attribution | historical_only | 2494 | 1 | 1224 | False |  |
| `two_stage_attribution_w3200_eight.json` | two_stage_attribution | historical_only | 7643 | 1 | 6373 | False |  |
| `two_stage_attribution_w8000.json` | two_stage_attribution | exploratory | 600 | None | None | False | recorded commit ancestry is not verified in current history |
| `two_stage_attribution_wp2021.json` | two_stage_attribution | exploratory | 380 | None | None | False | recorded commit ancestry is not verified in current history |
| `two_stage_attribution_wp2021_train.json` | two_stage_attribution | exploratory | 200 | None | None | False | recorded commit ancestry is not verified in current history |
| `xc_riqua__control.json` | two_stage_attribution | exploratory | 1537 | None | None | False | recorded commit ancestry is not verified in current history |
| `xc_riqua__explicit_hint.json` | two_stage_attribution | exploratory | 1537 | None | None | False | recorded commit ancestry is not verified in current history |
| `xc_riqua__inner_narration.json` | two_stage_attribution | exploratory | 1537 | None | None | False | recorded commit ancestry is not verified in current history |
| `xc_riqua__shuffled_roster.json` | two_stage_attribution | exploratory | 1537 | None | None | False | recorded commit ancestry is not verified in current history |
| `xc_riqua__speaker_not_addressee.json` | two_stage_attribution | exploratory | 1537 | None | None | False | recorded commit ancestry is not verified in current history |
| `xc_wp2021__control.json` | two_stage_attribution | exploratory | 1835 | None | None | False | recorded commit ancestry is not verified in current history |
| `xc_wp2021__explicit_hint.json` | two_stage_attribution | exploratory | 1835 | None | None | False | recorded commit ancestry is not verified in current history |
| `xc_wp2021__inner_narration.json` | two_stage_attribution | exploratory | 1835 | None | None | False | recorded commit ancestry is not verified in current history |
| `xc_wp2021__shuffled_roster.json` | two_stage_attribution | exploratory | 1835 | None | None | False | recorded commit ancestry is not verified in current history |
| `xc_wp2021__speaker_not_addressee.json` | two_stage_attribution | exploratory | 1835 | None | None | False | recorded commit ancestry is not verified in current history |

## Family-level interpretation limits

- `batch_alignment`: One book. Where a batch is CUT is not where a batch is SIZED; this cannot be read as a batching policy.
- `batch_contiguity`: Isolates companion ordering, not end-to-end production quality.
- `batch_size`: Accuracy and throughput must be considered together; books differ.
- `because_production`: A justification field test; explanations are not confidence estimates.
- `booknlp_baseline`: An external baseline on one PDNC book, recorded with no notes field. Its provenance is thinner than every other family here; treat it as a reference point, not a measurement of ours.
- `candidate_id`: One model/corpus comparison; opaque IDs do not prove general naming gains.
- `cascade`: Live end-to-end routing whose decisions come from answers produced in the SAME run, so routing and outcome are not independent. Offline pricing is a prediction, not a control arm.
- `closed_set`: Oracle candidate arms are invalid for current claims because their lists used superseded labels.
- `committed_history`: Oracle history is an upper bound and is not shippable state.
- `context_width`: A harness diagnostic; production-path confirmation is separate.
- `context_width_production`: Book-specific repeats; report each book/repeat rather than pooling.
- `distill_eval`: LoRA adapter arms that share one loaded model and differ only by peft disable_adapter(), scored on Japanese light-novel gold books. Three limits travel with every number here. (1) Light novels in translation only - nothing in this family speaks to PDNC or Chinese. (2) A single-book arm is 88 scoreable rows on setcx18, where a five-point gap is about five rows; the 14B strength ladder's +14.8 at r32 against +9.1 at the shipped r16 is exactly that size. (3) Measured 2026-09-03: every PDNC-trained adapter in this family learned from a corpus where 18.1% of rows carried apostrophes stripped to spaces upstream, which caps the TUNED arm and not the base one, so the deltas are a floor rather than the adapter's ceiling.
- `grammar_constraint`: Roster-valid output does not establish correct speaker identity.
- `joint_scene`: Joint and shuffled controls answer ordering only within the tested fixtures.
- `lora_serving_eval`: Two gold books and one serving stack; not a universal adapter claim.
- `narrator_prior`: A predeclared book-contrast test, not a general narrator rule.
- `pdnc_context_evidence`: A five-book English PDNC pilot at 120 lines per book whose arms differ by 5 correct lines in 600 (57.7% vs 58.5%); sized to decide whether the confirmatory run is worth doing, not to establish an effect, and no confirmatory run exists.
- `pdnc_evidence`: A five-book English PDNC pilot, 120 lines per book, run 2026-08-18: baseline 58.5% against evidence 59.5% overall (351 vs 357 correct of 600), conditional 59.0% vs 61.1%. Six lines apart on a pre-declared gate the arm did NOT clear, so the twenty-book confirmatory set stayed sealed - which is the pilot working, not a result. Nothing here supports a claim that supplying evidence spans helps attribution; it is the reason not to spend the confirmatory run.
- `pdnc_narrator_prior`: Two books and 120 rows per book with an explicitly supplied narrator identity; not a general held-out attribution result.
- `pdnc_sequence`: A five-book English PDNC pilot at 120 lines per book; sequence-aware resolution beats baseline by 14 correct lines in 600 (57.7% vs 60.0%), which is a reason to run the confirmatory arm, not a result.
- `pdnc_targeted_sequence`: A pilot on five newly-opened PDNC books, 120 lines each; the three arms span 8 correct lines in 600 (73.5% / 74.5% / 74.8%), inside noise, and the books were previously sealed so this is also their first exposure.
- `qwen38_forced_choice`: Sixteen rows SELECTED for being tuned-empty and base-answered - conditioned on the outcome it is asked about. It can show whether the answer was recoverable on those rows; it cannot estimate any rate, because the denominator was chosen after seeing the result.
- `reasoning_arms`: Reasoning/justification settings are model- and serving-stack-specific.
- `reasoning_check`: Justification disagreement is a routing signal, not calibrated confidence.
- `reexamine`: Selected previously negative results; selection prevents broad inference.
- `roster_quality`: Gold-roster arms are upper bounds and not deployable inputs.
- `roster_warmup`: Book-quartile diagnostic; oracle roster is not deployable.
- `scene_cast`: Scene-cast extraction and attribution effects cannot be conflated.
- `segmentation_crossover`: Factorial diagnostic on one book; retain repeat-level uncertainty.
- `tag_priority`: Prompt rule effects vary by book/model and require per-book reporting.
- `two_by_two`: The two factors are not independent; this prices context, not batching.
- `two_stage_attribution`: Three English PDNC books (Pride and Prejudice, The Awakening, The Sign of the Four), 2,494 quotes, one request per quote with the cast supplied, qwen3-14b, 2026-08-19: 54.5% against the one-pass baseline of 83.6% on these SAME books. The arm is 29 points WORSE, so this is evidence against this design, not for it - and it is one form (cast-supplied, single request) of one model, not two-stage attribution in general. The internal split is the interesting part and is also the reason not to read the headline alone: Explicit quotes, where the text names the speaker, score 52.9% - LOWER than Anaphoric at 61.7%. A method that misses half the cases the text answers outright is not a weaker method, it is a broken one, and the number to quote is that contrast rather than the 54.5%.
- `voting`: Voting cost and routing coverage accompany accuracy; no pooled policy claim.
