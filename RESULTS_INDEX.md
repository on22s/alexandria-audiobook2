# Results index

Generated 2026-12-24 from `ab_test_runtime/experiments/` — 1820 artifacts, 3091 arms.

Regenerate with `python3 collect_results.py`. Machine-readable copy in `results_index.csv`.

`resolution_tier` says how confidently an artifact's origin is known: `provenance` records the script and its arguments and can be re-run exactly (`replayable=yes`); `git+naming` means the producing script and the commit that added the file are known but the arguments are not, so it can be read but not reproduced; `none` is neither. 936 of 4387 rows are replayable.

`cited_by_goal` is populated on 340 rows of 4387. It lists goals that cite an artifact by filename. An empty value means no filename citation was found for that artifact.

`evidence_status` comes from the committed audit snapshots. `supported_structure` validates provenance shape only; `supported_measurement` is the strongest attribution classification. `not_audited` is explicit and must not be treated as support.

`dirty=True` means tracked files were modified when the artifact was written: the numbers are inspectable but the run is not reproducible from its recorded commit.

**`closed-oracle` arms are invalidated.** Their candidate sets were built from the pre-gold labels, so the arm was shown shortlists derived from answers that have since changed. `valid=ok` on those rows means internally consistent, NOT trustworthy — do not read them as results.

**`qwen35_35b_a3b_bf16_speaker_longcontext_tophalf_5epoch` is invalidated.** Its tuned arm returned an empty prediction on 266 of 383 rows (69%), against 3-10% for every sibling run in the same batch. The 25.6% it reports measures a generation failure, not attribution accuracy — see its `.INVALID.json` sidecar. Do not read it as a result.

`closed_set.json` and `two_by_two.json` predate the environment contract and captured no `context_length` or `parallel`, which cannot be reconstructed. Their rows and summaries were recomputed and are internally consistent, but the runs are not comparable to artifacts that record an environment: inspectable, not citable.


## booknlp_baseline

| book | model | env | backend | ctx | arm | n | acc | evidence | valid | dirty | elapsed |
|---|---|---|---|---:|---|---:|---:|---|---|---|---:|
| ? | booknlp-big | local-lmstudio | lmstudio |  | booknlp | 1226 | 54.2% | exploratory | None | None | s |

## lora_serving_eval

| book | model | env | backend | ctx | arm | n | acc | evidence | valid | dirty | elapsed |
|---|---|---|---|---:|---|---:|---:|---|---|---|---:|
| pdnc_ahandfulofdust | a3b-iq1m | local-lmstudio | lmstudio | 12288 | base | 172 | 83.1% | historical_only | ok | False | 6635.6s |
| pdnc_ahandfulofdust | a3b-iq2xxs | local-lmstudio | lmstudio | 12288 | base | 172 | 72.1% | historical_only | ok | False | 6787.4s |
| pdnc_ahandfulofdust | deepseek-v4-pro | local-lmstudio | lmstudio | 131072 | base | 172 | 97.7% | historical_only | ok | False | 1396.4s |
| pdnc_ahandfulofdust | qwen3-8b | local-lmstudio | lmstudio | 32768 | base | 172 | 69.2% | historical_only | ok | False | 6259.3s |
| pdnc_ahandfulofdust | qwen35-9b-q4km | local-lmstudio | lmstudio | 12288 | base | 172 | 59.3% | historical_only | ok | False | 7830.3s |
| pdnc_ahandfulofdust | qwen38-q3kxl | local-lmstudio | lmstudio | 12288 | base | 172 | 93.6% | historical_only | ok | False | 16473.7s |
| pdnc_alicesadventuresinwonderland | a3b-iq1m | local-lmstudio | lmstudio | 12288 | base | 62 | 95.2% | historical_only | ok | False | 6635.6s |
| pdnc_alicesadventuresinwonderland | a3b-iq2xxs | local-lmstudio | lmstudio | 12288 | base | 62 | 83.9% | historical_only | ok | False | 6787.4s |
| pdnc_alicesadventuresinwonderland | deepseek-v4-pro | local-lmstudio | lmstudio | 131072 | base | 62 | 100.0% | historical_only | ok | False | 1396.4s |
| pdnc_alicesadventuresinwonderland | qwen3-8b | local-lmstudio | lmstudio | 32768 | base | 62 | 91.9% | historical_only | ok | False | 6259.3s |
| pdnc_alicesadventuresinwonderland | qwen35-9b-q4km | local-lmstudio | lmstudio | 12288 | base | 62 | 93.5% | historical_only | ok | False | 7830.3s |
| pdnc_alicesadventuresinwonderland | qwen38-q3kxl | local-lmstudio | lmstudio | 12288 | base | 62 | 100.0% | historical_only | ok | False | 16473.7s |
| pdnc_anneofgreengables | a3b-iq1m | local-lmstudio | lmstudio | 12288 | base | 57 | 98.2% | historical_only | ok | False | 6635.6s |
| pdnc_anneofgreengables | a3b-iq2xxs | local-lmstudio | lmstudio | 12288 | base | 57 | 100.0% | historical_only | ok | False | 6787.4s |
| pdnc_anneofgreengables | deepseek-v4-pro | local-lmstudio | lmstudio | 131072 | base | 57 | 98.2% | historical_only | ok | False | 1396.4s |
| pdnc_anneofgreengables | qwen3-8b | local-lmstudio | lmstudio | 32768 | base | 57 | 96.5% | historical_only | ok | False | 6259.3s |
| pdnc_anneofgreengables | qwen35-9b-q4km | local-lmstudio | lmstudio | 12288 | base | 57 | 89.5% | historical_only | ok | False | 7830.3s |
| pdnc_anneofgreengables | qwen38-q3kxl | local-lmstudio | lmstudio | 12288 | base | 57 | 98.2% | historical_only | ok | False | 16473.7s |
| pdnc_apassagetoindia | a3b-iq1m | local-lmstudio | lmstudio | 12288 | base | 137 | 82.5% | historical_only | ok | False | 6635.6s |
| pdnc_apassagetoindia | a3b-iq2xxs | local-lmstudio | lmstudio | 12288 | base | 137 | 78.8% | historical_only | ok | False | 6787.4s |
| pdnc_apassagetoindia | deepseek-v4-pro | local-lmstudio | lmstudio | 131072 | base | 137 | 97.8% | historical_only | ok | False | 1396.4s |
| pdnc_apassagetoindia | qwen3-8b | local-lmstudio | lmstudio | 32768 | base | 137 | 56.2% | historical_only | ok | False | 6259.3s |
| pdnc_apassagetoindia | qwen35-9b-q4km | local-lmstudio | lmstudio | 12288 | base | 137 | 73.7% | historical_only | ok | False | 7830.3s |
| pdnc_apassagetoindia | qwen38-q3kxl | local-lmstudio | lmstudio | 12288 | base | 137 | 91.2% | historical_only | ok | False | 16473.7s |
| pdnc_aroomwithaview | a3b-iq1m | local-lmstudio | lmstudio | 12288 | base | 106 | 81.1% | historical_only | ok | False | 6635.6s |
| pdnc_aroomwithaview | a3b-iq2xxs | local-lmstudio | lmstudio | 12288 | base | 106 | 84.9% | historical_only | ok | False | 6787.4s |
| pdnc_aroomwithaview | deepseek-v4-pro | local-lmstudio | lmstudio | 131072 | base | 106 | 99.1% | historical_only | ok | False | 1396.4s |
| pdnc_aroomwithaview | qwen3-8b | local-lmstudio | lmstudio | 32768 | base | 106 | 70.8% | historical_only | ok | False | 6259.3s |
| pdnc_aroomwithaview | qwen35-9b-q4km | local-lmstudio | lmstudio | 12288 | base | 106 | 84.0% | historical_only | ok | False | 7830.3s |
| pdnc_aroomwithaview | qwen38-q3kxl | local-lmstudio | lmstudio | 12288 | base | 106 | 87.7% | historical_only | ok | False | 16473.7s |
| pdnc_daisymiller | a3b-iq1m | local-lmstudio | lmstudio | 12288 | base | 81 | 88.9% | historical_only | ok | False | 6635.6s |
| pdnc_daisymiller | a3b-iq2xxs | local-lmstudio | lmstudio | 12288 | base | 81 | 95.1% | historical_only | ok | False | 6787.4s |
| pdnc_daisymiller | deepseek-v4-pro | local-lmstudio | lmstudio | 131072 | base | 81 | 98.8% | historical_only | ok | False | 1396.4s |
| pdnc_daisymiller | qwen3-8b | local-lmstudio | lmstudio | 32768 | base | 81 | 86.4% | historical_only | ok | False | 6259.3s |
| pdnc_daisymiller | qwen35-9b-q4km | local-lmstudio | lmstudio | 12288 | base | 81 | 87.7% | historical_only | ok | False | 7830.3s |
| pdnc_daisymiller | qwen38-q3kxl | local-lmstudio | lmstudio | 12288 | base | 81 | 98.8% | historical_only | ok | False | 16473.7s |
| pdnc_emma | a3b-iq1m | local-lmstudio | lmstudio | 12288 | base | 113 | 98.2% | historical_only | ok | False | 6635.6s |
| pdnc_emma | a3b-iq2xxs | local-lmstudio | lmstudio | 12288 | base | 113 | 92.0% | historical_only | ok | False | 6787.4s |
| pdnc_emma | deepseek-v4-pro | local-lmstudio | lmstudio | 131072 | base | 998 | 96.9% | exploratory | ok | True | 308.1s |
| pdnc_emma | deepseek-v4-pro | local-lmstudio | lmstudio | 131072 | base | 998 | 99.4% | exploratory | ok | True | 326.5s |
| pdnc_emma | deepseek-v4-pro | local-lmstudio | lmstudio | 131072 | base | 113 | 100.0% | historical_only | ok | False | 1396.4s |
| pdnc_emma | followup | local-lmstudio | lmstudio | 32768 | base | 99 | 98.0% | exploratory | ok | False | 6735.5s |
| pdnc_emma | followup | local-lmstudio | lmstudio | 32768 | base | 99 | 98.0% | exploratory | ok | False | 3551.8s |
| pdnc_emma | followup | local-lmstudio | lmstudio | 32768 | base | 99 | 98.0% | exploratory | ok | False | 3521.7s |
| pdnc_emma | followup | local-lmstudio | lmstudio | 32768 | base | 318 | 76.1% | exploratory | ok | False | 16284.8s |
| pdnc_emma | followup | local-lmstudio | lmstudio | 32768 | base | 318 | 91.2% | exploratory | ok | False | 20629.2s |
| pdnc_emma | followup | local-lmstudio | lmstudio | 32768 | lora | 99 | 99.0% | exploratory | ok | False | 6735.5s |
| pdnc_emma | followup | local-lmstudio | lmstudio | 32768 | lora | 99 | 98.0% | exploratory | ok | False | 3551.8s |
| pdnc_emma | followup | local-lmstudio | lmstudio | 32768 | lora | 99 | 98.0% | exploratory | ok | False | 3521.7s |
| pdnc_emma | followup | local-lmstudio | lmstudio | 32768 | lora | 318 | 81.8% | exploratory | ok | False | 16284.8s |
| pdnc_emma | followup | local-lmstudio | lmstudio | 32768 | lora | 318 | 92.1% | exploratory | ok | False | 20629.2s |
| pdnc_emma | gemma4-e2b-w25-q4km | local-lmstudio | lmstudio | 32768 | base | 318 | 43.7% | exploratory | ok | True | 10719.3s |
| pdnc_emma | gemma4-e2b-w25-q4km | local-lmstudio | lmstudio | 32768 | lora | 318 | 56.3% | exploratory | ok | True | 10719.3s |
| pdnc_emma | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 318 | 0.0% | exploratory | ok | True | 25722.8s |
| pdnc_emma | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 318 | 95.9% | exploratory | ok | True | 20725.3s |
| pdnc_emma | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 318 | 98.1% | exploratory | ok | True | 14140.2s |
| pdnc_emma | muse-glimmer-30b-q4 | local-lmstudio | lmstudio | 32768 | base | 318 | 95.0% | exploratory | ok | True | 12940.3s |
| pdnc_emma | muse-iq3xxs-gen3 | local-lmstudio | lmstudio | 32768 | base | 318 | 92.5% | exploratory | ok | True | 16400.3s |
| pdnc_emma | muse-iq3xxs-gen3 | local-lmstudio | lmstudio | 32768 | lora | 318 | 94.7% | exploratory | ok | True | 16400.3s |
| pdnc_emma | muse-q3kxl-wk | local-lmstudio | lmstudio | 11008 | base | 318 | 98.1% | exploratory | ok | True | 2198.2s |
| pdnc_emma | muse-q4-rerun | local-lmstudio | lmstudio | 32768 | base | 118 | 96.6% | exploratory | ok | False | 9728.4s |
| pdnc_emma | muse-q4-rerun | local-lmstudio | lmstudio | 32768 | lora | 118 | 13.6% | exploratory | ok | False | 9728.4s |
| pdnc_emma | muse-window25b-iq3xxs | local-lmstudio | lmstudio | 32768 | base | 318 | 96.9% | exploratory | ok | True | 18242.7s |
| pdnc_emma | muse-window25b-iq3xxs | local-lmstudio | lmstudio | 32768 | lora | 318 | 91.8% | exploratory | ok | True | 18242.7s |
| pdnc_emma | muse-window25b-q4km | local-lmstudio | lmstudio | 32768 | base | 318 | 95.0% | exploratory | ok | True | 46982.2s |
| pdnc_emma | muse-window25b-q4km | local-lmstudio | lmstudio | 32768 | lora | 318 | 93.4% | exploratory | ok | True | 46982.2s |
| pdnc_emma | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 318 | 97.8% | exploratory | ok | False | 3368.2s |
| pdnc_emma | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 318 | 95.3% | exploratory | ok | False | 14244.5s |
| pdnc_emma | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 318 | 96.2% | exploratory | ok | False | 12732.0s |
| pdnc_emma | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 318 | 95.6% | exploratory | ok | False | 12748.7s |
| pdnc_emma | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 318 | 99.4% | exploratory | ok | False | 29403.1s |
| pdnc_emma | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 318 | 99.1% | exploratory | ok | True | 11894.8s |
| pdnc_emma | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 318 | 99.7% | exploratory | ok | False | 31964.4s |
| pdnc_emma | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 318 | 96.5% | exploratory | ok | False | 3368.2s |
| pdnc_emma | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 318 | 96.9% | exploratory | ok | False | 14244.5s |
| pdnc_emma | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 318 | 75.5% | exploratory | ok | False | 12732.0s |
| pdnc_emma | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 318 | 93.7% | exploratory | ok | False | 12748.7s |
| pdnc_emma | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 318 | 99.7% | exploratory | ok | False | 29403.1s |
| pdnc_emma | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 318 | 99.1% | exploratory | ok | True | 11894.8s |
| pdnc_emma | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 318 | 99.4% | exploratory | ok | False | 31964.4s |
| pdnc_emma | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 318 | 73.3% | exploratory | ok | True | 20929.1s |
| pdnc_emma | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 318 | 89.6% | exploratory | ok | True | 21169.7s |
| pdnc_emma | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 318 | 76.4% | exploratory | ok | True | 20929.1s |
| pdnc_emma | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 318 | 95.9% | exploratory | ok | True | 21169.7s |
| pdnc_emma | qwen3-8b | local-lmstudio | lmstudio | 32768 | base | 113 | 72.6% | historical_only | ok | False | 6259.3s |
| pdnc_emma | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 318 | 64.2% | exploratory | ok | True | 15086.3s |
| pdnc_emma | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 318 | 62.9% | exploratory | ok | True | 15086.3s |
| pdnc_emma | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 318 | 62.3% | exploratory | ok | True | 16937.4s |
| pdnc_emma | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 318 | 70.4% | exploratory | ok | True | 16937.4s |
| pdnc_emma | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 318 | 67.3% | exploratory | ok | True | 18596.5s |
| pdnc_emma | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 318 | 79.6% | exploratory | ok | True | 18596.5s |
| pdnc_emma | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 318 | 63.2% | exploratory | ok | True | 20067.2s |
| pdnc_emma | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 318 | 77.4% | exploratory | ok | True | 20067.2s |
| pdnc_emma | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 318 | 58.8% | exploratory | ok | True | 18462.7s |
| pdnc_emma | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 318 | 61.6% | exploratory | ok | True | 15152.5s |
| pdnc_emma | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 318 | 76.4% | exploratory | ok | True | 18462.7s |
| pdnc_emma | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 318 | 73.0% | exploratory | ok | True | 15152.5s |
| pdnc_emma | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 318 | 58.8% | exploratory | ok | True | 18075.0s |
| pdnc_emma | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 318 | 61.6% | exploratory | ok | True | 15365.9s |
| pdnc_emma | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 318 | 69.5% | exploratory | ok | True | 18075.0s |
| pdnc_emma | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 318 | 75.8% | exploratory | ok | True | 15365.9s |
| pdnc_emma | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 318 | 56.0% | exploratory | ok | True | 13546.7s |
| pdnc_emma | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 318 | 73.3% | exploratory | ok | True | 13546.7s |
| pdnc_emma | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 318 | 63.8% | exploratory | ok | True | 13447.2s |
| pdnc_emma | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 318 | 81.1% | exploratory | ok | True | 13447.2s |
| pdnc_emma | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 318 | 58.8% | exploratory | ok | True | 20476.2s |
| pdnc_emma | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 318 | 73.0% | exploratory | ok | True | 20476.2s |
| pdnc_emma | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 318 | 95.0% | exploratory | ok | True | 17907.4s |
| pdnc_emma | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 318 | 77.0% | exploratory | ok | True | 17433.7s |
| pdnc_emma | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 318 | 87.7% | exploratory | ok | True | 23771.8s |
| pdnc_emma | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 318 | 89.3% | exploratory | ok | True | 16506.1s |
| pdnc_emma | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 318 | 97.2% | exploratory | ok | True | 19422.4s |
| pdnc_emma | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 318 | 90.3% | exploratory | ok | True | 18842.9s |
| pdnc_emma | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 318 | 78.3% | exploratory | ok | True | 11215.0s |
| pdnc_emma | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 318 | 89.3% | exploratory | ok | True | 18806.6s |
| pdnc_emma | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 318 | 97.8% | exploratory | ok | True | 23199.7s |
| pdnc_emma | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 318 | 96.2% | exploratory | ok | True | 15210.3s |
| pdnc_emma | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 318 | 97.8% | exploratory | ok | True | 1165.2s |
| pdnc_emma | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 318 | 96.2% | exploratory | ok | True | 3516.6s |
| pdnc_emma | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 318 | 95.6% | exploratory | ok | True | 3525.0s |
| pdnc_emma | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 318 | 95.6% | exploratory | ok | True | 3755.0s |
| pdnc_emma | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 318 | 96.9% | exploratory | ok | True | 3705.3s |
| pdnc_emma | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | lora | 318 | 75.5% | exploratory | ok | True | 15210.3s |
| pdnc_emma | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | lora | 318 | 96.2% | exploratory | ok | True | 1165.2s |
| pdnc_emma | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | lora | 318 | 98.1% | exploratory | ok | True | 3516.6s |
| pdnc_emma | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | lora | 318 | 95.3% | exploratory | ok | True | 3525.0s |
| pdnc_emma | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | lora | 318 | 82.7% | exploratory | ok | True | 3755.0s |
| pdnc_emma | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | lora | 318 | 95.3% | exploratory | ok | True | 3705.3s |
| pdnc_emma | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 318 | 91.2% | exploratory | ok | True | 6000.6s |
| pdnc_emma | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 318 | 26.4% | exploratory | ok | True | 44060.3s |
| pdnc_emma | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 318 | 99.4% | exploratory | ok | True | 5943.7s |
| pdnc_emma | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 318 | 99.1% | exploratory | ok | True | 2788.1s |
| pdnc_emma | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 318 | 99.7% | exploratory | ok | True | 7247.4s |
| pdnc_emma | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 318 | 92.1% | exploratory | ok | True | 6000.6s |
| pdnc_emma | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 318 | 99.7% | exploratory | ok | True | 5943.7s |
| pdnc_emma | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 318 | 99.1% | exploratory | ok | True | 2788.1s |
| pdnc_emma | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 318 | 99.4% | exploratory | ok | True | 7247.4s |
| pdnc_emma | qwen35-9b-q4km | local-lmstudio | lmstudio | 12288 | base | 113 | 82.3% | historical_only | ok | False | 7830.3s |
| pdnc_emma | qwen35-9b-small6 | local-lmstudio | lmstudio | 4096 | base | 998 | 43.3% | exploratory | ok | True | 100765.6s |
| pdnc_emma | qwen38-q3kxl | local-lmstudio | lmstudio | 12288 | base | 113 | 100.0% | historical_only | ok | False | 16473.7s |
| pdnc_emma | qwen38-rightsclean-michel2 | local-lmstudio | lmstudio | 32768 | base | 318 | 91.2% | exploratory | ok | True | 27420.0s |
| pdnc_emma | qwen38-rightsclean-michel2 | local-lmstudio | lmstudio | 32768 | lora | 318 | 92.5% | exploratory | ok | True | 27420.0s |
| pdnc_emma | qwen38b-wk | local-lmstudio | lmstudio | 8192 | base | 318 | 75.2% | exploratory | ok | True | 1695.0s |
| pdnc_emma | qwen38b-wk | local-lmstudio | lmstudio | 8192 | base | 318 | 75.8% | exploratory | ok | True | 455.7s |
| pdnc_hardtimes | a3b-iq1m | local-lmstudio | lmstudio | 12288 | base | 71 | 76.1% | historical_only | ok | False | 6635.6s |
| pdnc_hardtimes | a3b-iq2xxs | local-lmstudio | lmstudio | 12288 | base | 71 | 69.0% | historical_only | ok | False | 6787.4s |
| pdnc_hardtimes | deepseek-v4-pro | local-lmstudio | lmstudio | 131072 | base | 71 | 94.4% | historical_only | ok | False | 1396.4s |
| pdnc_hardtimes | qwen3-8b | local-lmstudio | lmstudio | 32768 | base | 71 | 77.5% | historical_only | ok | False | 6259.3s |
| pdnc_hardtimes | qwen35-9b-q4km | local-lmstudio | lmstudio | 12288 | base | 71 | 71.8% | historical_only | ok | False | 7830.3s |
| pdnc_hardtimes | qwen38-q3kxl | local-lmstudio | lmstudio | 12288 | base | 71 | 76.1% | historical_only | ok | False | 16473.7s |
| pdnc_howardsend | a3b-iq1m | local-lmstudio | lmstudio | 12288 | base | 107 | 79.4% | historical_only | ok | False | 6635.6s |
| pdnc_howardsend | a3b-iq2xxs | local-lmstudio | lmstudio | 12288 | base | 107 | 81.3% | historical_only | ok | False | 6787.4s |
| pdnc_howardsend | deepseek-v4-pro | local-lmstudio | lmstudio | 131072 | base | 107 | 95.3% | historical_only | ok | False | 1396.4s |
| pdnc_howardsend | qwen3-8b | local-lmstudio | lmstudio | 32768 | base | 107 | 66.4% | historical_only | ok | False | 6259.3s |
| pdnc_howardsend | qwen35-9b-q4km | local-lmstudio | lmstudio | 12288 | base | 107 | 78.5% | historical_only | ok | False | 7830.3s |
| pdnc_howardsend | qwen38-q3kxl | local-lmstudio | lmstudio | 12288 | base | 107 | 88.8% | historical_only | ok | False | 16473.7s |
| pdnc_mansfieldpark | a3b-iq1m | local-lmstudio | lmstudio | 12288 | base | 71 | 88.7% | historical_only | ok | False | 6635.6s |
| pdnc_mansfieldpark | a3b-iq2xxs | local-lmstudio | lmstudio | 12288 | base | 71 | 87.3% | historical_only | ok | False | 6787.4s |
| pdnc_mansfieldpark | deepseek-v4-pro | local-lmstudio | lmstudio | 131072 | base | 71 | 98.6% | historical_only | ok | False | 1396.4s |
| pdnc_mansfieldpark | followup | local-lmstudio | lmstudio | 32768 | base | 70 | 98.6% | exploratory | ok | False | 6735.5s |
| pdnc_mansfieldpark | followup | local-lmstudio | lmstudio | 32768 | base | 70 | 98.6% | exploratory | ok | False | 3551.8s |
| pdnc_mansfieldpark | followup | local-lmstudio | lmstudio | 32768 | base | 70 | 98.6% | exploratory | ok | False | 3521.7s |
| pdnc_mansfieldpark | followup | local-lmstudio | lmstudio | 32768 | base | 271 | 69.4% | exploratory | ok | False | 16284.8s |
| pdnc_mansfieldpark | followup | local-lmstudio | lmstudio | 32768 | base | 271 | 78.2% | exploratory | ok | False | 20629.2s |
| pdnc_mansfieldpark | followup | local-lmstudio | lmstudio | 32768 | lora | 70 | 98.6% | exploratory | ok | False | 6735.5s |
| pdnc_mansfieldpark | followup | local-lmstudio | lmstudio | 32768 | lora | 70 | 94.3% | exploratory | ok | False | 3551.8s |
| pdnc_mansfieldpark | followup | local-lmstudio | lmstudio | 32768 | lora | 70 | 92.9% | exploratory | ok | False | 3521.7s |
| pdnc_mansfieldpark | followup | local-lmstudio | lmstudio | 32768 | lora | 271 | 73.8% | exploratory | ok | False | 16284.8s |
| pdnc_mansfieldpark | followup | local-lmstudio | lmstudio | 32768 | lora | 271 | 88.2% | exploratory | ok | False | 20629.2s |
| pdnc_mansfieldpark | gemma4-e2b-w25-q4km | local-lmstudio | lmstudio | 32768 | base | 271 | 36.9% | exploratory | ok | True | 10719.3s |
| pdnc_mansfieldpark | gemma4-e2b-w25-q4km | local-lmstudio | lmstudio | 32768 | lora | 271 | 49.1% | exploratory | ok | True | 10719.3s |
| pdnc_mansfieldpark | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 271 | 0.0% | exploratory | ok | True | 25722.8s |
| pdnc_mansfieldpark | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 271 | 91.9% | exploratory | ok | True | 20725.3s |
| pdnc_mansfieldpark | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 271 | 94.1% | exploratory | ok | True | 14140.2s |
| pdnc_mansfieldpark | muse-glimmer-30b-q4 | local-lmstudio | lmstudio | 32768 | base | 271 | 92.6% | exploratory | ok | True | 12940.3s |
| pdnc_mansfieldpark | muse-iq3xxs-gen3 | local-lmstudio | lmstudio | 32768 | base | 271 | 92.3% | exploratory | ok | True | 16400.3s |
| pdnc_mansfieldpark | muse-iq3xxs-gen3 | local-lmstudio | lmstudio | 32768 | lora | 271 | 83.8% | exploratory | ok | True | 16400.3s |
| pdnc_mansfieldpark | muse-q4-rerun | local-lmstudio | lmstudio | 32768 | base | 101 | 96.0% | exploratory | ok | False | 9728.4s |
| pdnc_mansfieldpark | muse-q4-rerun | local-lmstudio | lmstudio | 32768 | lora | 101 | 9.9% | exploratory | ok | False | 9728.4s |
| pdnc_mansfieldpark | muse-window25b-iq3xxs | local-lmstudio | lmstudio | 32768 | base | 271 | 90.4% | exploratory | ok | True | 18242.7s |
| pdnc_mansfieldpark | muse-window25b-iq3xxs | local-lmstudio | lmstudio | 32768 | lora | 271 | 88.6% | exploratory | ok | True | 18242.7s |
| pdnc_mansfieldpark | muse-window25b-q4km | local-lmstudio | lmstudio | 32768 | base | 271 | 92.6% | exploratory | ok | True | 46982.2s |
| pdnc_mansfieldpark | muse-window25b-q4km | local-lmstudio | lmstudio | 32768 | lora | 271 | 90.4% | exploratory | ok | True | 46982.2s |
| pdnc_mansfieldpark | nemotron-3-ultra-550b-a55b | local-lmstudio | lmstudio | 262144 | base | 734 | 96.7% | exploratory | ok | False | 1253.1s |
| pdnc_mansfieldpark | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 271 | 83.8% | exploratory | ok | False | 3368.2s |
| pdnc_mansfieldpark | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 271 | 88.6% | exploratory | ok | False | 14244.5s |
| pdnc_mansfieldpark | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 271 | 88.9% | exploratory | ok | False | 12732.0s |
| pdnc_mansfieldpark | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 271 | 90.4% | exploratory | ok | False | 12748.7s |
| pdnc_mansfieldpark | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 271 | 94.5% | exploratory | ok | False | 29403.1s |
| pdnc_mansfieldpark | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 271 | 92.3% | exploratory | ok | True | 11894.8s |
| pdnc_mansfieldpark | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 271 | 94.5% | exploratory | ok | False | 31964.4s |
| pdnc_mansfieldpark | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 271 | 67.2% | exploratory | ok | False | 3368.2s |
| pdnc_mansfieldpark | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 271 | 80.1% | exploratory | ok | False | 14244.5s |
| pdnc_mansfieldpark | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 271 | 62.7% | exploratory | ok | False | 12732.0s |
| pdnc_mansfieldpark | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 271 | 37.6% | exploratory | ok | False | 12748.7s |
| pdnc_mansfieldpark | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 271 | 98.5% | exploratory | ok | False | 29403.1s |
| pdnc_mansfieldpark | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 271 | 95.9% | exploratory | ok | True | 11894.8s |
| pdnc_mansfieldpark | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 271 | 92.3% | exploratory | ok | False | 31964.4s |
| pdnc_mansfieldpark | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 271 | 60.1% | exploratory | ok | True | 20929.1s |
| pdnc_mansfieldpark | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 271 | 80.8% | exploratory | ok | True | 21169.7s |
| pdnc_mansfieldpark | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 271 | 72.3% | exploratory | ok | True | 20929.1s |
| pdnc_mansfieldpark | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 271 | 80.8% | exploratory | ok | True | 21169.7s |
| pdnc_mansfieldpark | qwen3-8b | local-lmstudio | lmstudio | 32768 | base | 71 | 71.8% | historical_only | ok | False | 6259.3s |
| pdnc_mansfieldpark | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 271 | 58.7% | exploratory | ok | True | 15086.3s |
| pdnc_mansfieldpark | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 271 | 74.2% | exploratory | ok | True | 15086.3s |
| pdnc_mansfieldpark | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 271 | 57.9% | exploratory | ok | True | 16937.4s |
| pdnc_mansfieldpark | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 271 | 74.2% | exploratory | ok | True | 16937.4s |
| pdnc_mansfieldpark | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 271 | 63.1% | exploratory | ok | True | 18596.5s |
| pdnc_mansfieldpark | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 271 | 79.0% | exploratory | ok | True | 18596.5s |
| pdnc_mansfieldpark | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 271 | 55.0% | exploratory | ok | True | 20067.2s |
| pdnc_mansfieldpark | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 271 | 73.1% | exploratory | ok | True | 20067.2s |
| pdnc_mansfieldpark | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 271 | 63.1% | exploratory | ok | True | 18462.7s |
| pdnc_mansfieldpark | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 271 | 57.2% | exploratory | ok | True | 15152.5s |
| pdnc_mansfieldpark | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 271 | 66.1% | exploratory | ok | True | 18462.7s |
| pdnc_mansfieldpark | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 271 | 69.7% | exploratory | ok | True | 15152.5s |
| pdnc_mansfieldpark | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 271 | 63.1% | exploratory | ok | True | 18075.0s |
| pdnc_mansfieldpark | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 271 | 57.2% | exploratory | ok | True | 15365.9s |
| pdnc_mansfieldpark | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 271 | 62.4% | exploratory | ok | True | 18075.0s |
| pdnc_mansfieldpark | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 271 | 65.3% | exploratory | ok | True | 15365.9s |
| pdnc_mansfieldpark | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 271 | 51.7% | exploratory | ok | True | 13546.7s |
| pdnc_mansfieldpark | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 271 | 64.9% | exploratory | ok | True | 13546.7s |
| pdnc_mansfieldpark | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 271 | 62.0% | exploratory | ok | True | 13447.2s |
| pdnc_mansfieldpark | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 271 | 72.7% | exploratory | ok | True | 13447.2s |
| pdnc_mansfieldpark | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 271 | 63.1% | exploratory | ok | True | 20476.2s |
| pdnc_mansfieldpark | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 271 | 76.4% | exploratory | ok | True | 20476.2s |
| pdnc_mansfieldpark | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 271 | 81.5% | exploratory | ok | True | 17907.4s |
| pdnc_mansfieldpark | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 271 | 76.0% | exploratory | ok | True | 17433.7s |
| pdnc_mansfieldpark | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 271 | 86.0% | exploratory | ok | True | 23771.8s |
| pdnc_mansfieldpark | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 271 | 88.2% | exploratory | ok | True | 16506.1s |
| pdnc_mansfieldpark | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 271 | 87.5% | exploratory | ok | True | 19422.4s |
| pdnc_mansfieldpark | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 271 | 86.3% | exploratory | ok | True | 18842.9s |
| pdnc_mansfieldpark | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 271 | 72.3% | exploratory | ok | True | 11215.0s |
| pdnc_mansfieldpark | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 271 | 84.9% | exploratory | ok | True | 18806.6s |
| pdnc_mansfieldpark | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 271 | 89.3% | exploratory | ok | True | 23199.7s |
| pdnc_mansfieldpark | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 271 | 88.9% | exploratory | ok | True | 15210.3s |
| pdnc_mansfieldpark | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | lora | 271 | 62.7% | exploratory | ok | True | 15210.3s |
| pdnc_mansfieldpark | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 271 | 31.0% | exploratory | ok | True | 44060.3s |
| pdnc_mansfieldpark | qwen35-9b-q4km | local-lmstudio | lmstudio | 12288 | base | 71 | 66.2% | historical_only | ok | False | 7830.3s |
| pdnc_mansfieldpark | qwen35-9b-small6 | local-lmstudio | lmstudio | 4096 | base | 734 | 36.2% | exploratory | ok | True | 100765.6s |
| pdnc_mansfieldpark | qwen38-q3kxl | local-lmstudio | lmstudio | 12288 | base | 71 | 97.2% | historical_only | ok | False | 16473.7s |
| pdnc_mansfieldpark | qwen38-rightsclean-michel2 | local-lmstudio | lmstudio | 32768 | base | 271 | 81.9% | exploratory | ok | True | 27420.0s |
| pdnc_mansfieldpark | qwen38-rightsclean-michel2 | local-lmstudio | lmstudio | 32768 | lora | 271 | 88.2% | exploratory | ok | True | 27420.0s |
| pdnc_nightandday | a3b-iq1m | local-lmstudio | lmstudio | 12288 | base | 84 | 95.2% | historical_only | ok | False | 6635.6s |
| pdnc_nightandday | a3b-iq2xxs | local-lmstudio | lmstudio | 12288 | base | 84 | 91.7% | historical_only | ok | False | 6787.4s |
| pdnc_nightandday | deepseek-v4-pro | local-lmstudio | lmstudio | 131072 | base | 84 | 98.8% | historical_only | ok | False | 1396.4s |
| pdnc_nightandday | qwen3-8b | local-lmstudio | lmstudio | 32768 | base | 84 | 82.1% | historical_only | ok | False | 6259.3s |
| pdnc_nightandday | qwen35-9b-q4km | local-lmstudio | lmstudio | 12288 | base | 84 | 86.9% | historical_only | ok | False | 7830.3s |
| pdnc_nightandday | qwen38-q3kxl | local-lmstudio | lmstudio | 12288 | base | 84 | 96.4% | historical_only | ok | False | 16473.7s |
| pdnc_northangerabbey | a3b-iq1m | local-lmstudio | lmstudio | 12288 | base | 106 | 94.3% | historical_only | ok | False | 6635.6s |
| pdnc_northangerabbey | a3b-iq2xxs | local-lmstudio | lmstudio | 12288 | base | 106 | 95.3% | historical_only | ok | False | 6787.4s |
| pdnc_northangerabbey | deepseek-v4-pro | local-lmstudio | lmstudio | 131072 | base | 106 | 99.1% | historical_only | ok | False | 1396.4s |
| pdnc_northangerabbey | followup | local-lmstudio | lmstudio | 32768 | base | 94 | 97.9% | exploratory | ok | False | 6735.5s |
| pdnc_northangerabbey | followup | local-lmstudio | lmstudio | 32768 | base | 94 | 97.9% | exploratory | ok | False | 3551.8s |
| pdnc_northangerabbey | followup | local-lmstudio | lmstudio | 32768 | base | 94 | 97.9% | exploratory | ok | False | 3521.7s |
| pdnc_northangerabbey | followup | local-lmstudio | lmstudio | 32768 | base | 409 | 73.1% | exploratory | ok | False | 16284.8s |
| pdnc_northangerabbey | followup | local-lmstudio | lmstudio | 32768 | base | 409 | 91.4% | exploratory | ok | False | 20629.2s |
| pdnc_northangerabbey | followup | local-lmstudio | lmstudio | 32768 | lora | 94 | 100.0% | exploratory | ok | False | 6735.5s |
| pdnc_northangerabbey | followup | local-lmstudio | lmstudio | 32768 | lora | 94 | 97.9% | exploratory | ok | False | 3551.8s |
| pdnc_northangerabbey | followup | local-lmstudio | lmstudio | 32768 | lora | 94 | 98.9% | exploratory | ok | False | 3521.7s |
| pdnc_northangerabbey | followup | local-lmstudio | lmstudio | 32768 | lora | 409 | 68.0% | exploratory | ok | False | 16284.8s |
| pdnc_northangerabbey | followup | local-lmstudio | lmstudio | 32768 | lora | 409 | 90.7% | exploratory | ok | False | 20629.2s |
| pdnc_northangerabbey | gemma4-e2b-w25-q4km | local-lmstudio | lmstudio | 32768 | base | 409 | 44.3% | exploratory | ok | True | 10719.3s |
| pdnc_northangerabbey | gemma4-e2b-w25-q4km | local-lmstudio | lmstudio | 32768 | lora | 409 | 56.2% | exploratory | ok | True | 10719.3s |
| pdnc_northangerabbey | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 409 | 0.0% | exploratory | ok | True | 25722.8s |
| pdnc_northangerabbey | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 409 | 93.2% | exploratory | ok | True | 20725.3s |
| pdnc_northangerabbey | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 409 | 95.1% | exploratory | ok | True | 14140.2s |
| pdnc_northangerabbey | muse-glimmer-30b-q4 | local-lmstudio | lmstudio | 32768 | base | 409 | 95.1% | exploratory | ok | True | 12940.3s |
| pdnc_northangerabbey | muse-iq3xxs-gen3 | local-lmstudio | lmstudio | 32768 | base | 409 | 93.4% | exploratory | ok | True | 16400.3s |
| pdnc_northangerabbey | muse-iq3xxs-gen3 | local-lmstudio | lmstudio | 32768 | lora | 409 | 93.6% | exploratory | ok | True | 16400.3s |
| pdnc_northangerabbey | muse-q4-rerun | local-lmstudio | lmstudio | 32768 | base | 144 | 93.8% | exploratory | ok | False | 9728.4s |
| pdnc_northangerabbey | muse-q4-rerun | local-lmstudio | lmstudio | 32768 | lora | 144 | 9.0% | exploratory | ok | False | 9728.4s |
| pdnc_northangerabbey | muse-window25b-iq3xxs | local-lmstudio | lmstudio | 32768 | base | 409 | 93.9% | exploratory | ok | True | 18242.7s |
| pdnc_northangerabbey | muse-window25b-iq3xxs | local-lmstudio | lmstudio | 32768 | lora | 409 | 98.0% | exploratory | ok | True | 18242.7s |
| pdnc_northangerabbey | muse-window25b-q4km | local-lmstudio | lmstudio | 32768 | base | 409 | 95.1% | exploratory | ok | True | 46982.2s |
| pdnc_northangerabbey | muse-window25b-q4km | local-lmstudio | lmstudio | 32768 | lora | 409 | 95.6% | exploratory | ok | True | 46982.2s |
| pdnc_northangerabbey | nemotron-3-ultra-550b-a55b | local-lmstudio | lmstudio | 262144 | base | 672 | 97.6% | exploratory | ok | False | 1557.9s |
| pdnc_northangerabbey | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 409 | 93.9% | exploratory | ok | False | 3368.2s |
| pdnc_northangerabbey | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 409 | 97.3% | exploratory | ok | False | 14244.5s |
| pdnc_northangerabbey | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 409 | 90.7% | exploratory | ok | False | 12732.0s |
| pdnc_northangerabbey | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 409 | 95.4% | exploratory | ok | False | 12748.7s |
| pdnc_northangerabbey | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 409 | 95.8% | exploratory | ok | False | 29403.1s |
| pdnc_northangerabbey | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 409 | 94.4% | exploratory | ok | True | 11894.8s |
| pdnc_northangerabbey | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 409 | 95.1% | exploratory | ok | False | 31964.4s |
| pdnc_northangerabbey | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 409 | 96.3% | exploratory | ok | False | 3368.2s |
| pdnc_northangerabbey | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 409 | 97.6% | exploratory | ok | False | 14244.5s |
| pdnc_northangerabbey | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 409 | 25.9% | exploratory | ok | False | 12732.0s |
| pdnc_northangerabbey | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 409 | 40.3% | exploratory | ok | False | 12748.7s |
| pdnc_northangerabbey | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 409 | 94.6% | exploratory | ok | False | 29403.1s |
| pdnc_northangerabbey | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 409 | 94.6% | exploratory | ok | True | 11894.8s |
| pdnc_northangerabbey | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 409 | 96.8% | exploratory | ok | False | 31964.4s |
| pdnc_northangerabbey | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 409 | 76.0% | exploratory | ok | True | 20929.1s |
| pdnc_northangerabbey | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 409 | 85.6% | exploratory | ok | True | 21169.7s |
| pdnc_northangerabbey | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 409 | 72.4% | exploratory | ok | True | 20929.1s |
| pdnc_northangerabbey | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 409 | 85.6% | exploratory | ok | True | 21169.7s |
| pdnc_northangerabbey | qwen3-8b | local-lmstudio | lmstudio | 32768 | base | 106 | 86.8% | historical_only | ok | False | 6259.3s |
| pdnc_northangerabbey | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 409 | 59.2% | exploratory | ok | True | 15086.3s |
| pdnc_northangerabbey | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 409 | 81.4% | exploratory | ok | True | 15086.3s |
| pdnc_northangerabbey | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 409 | 58.9% | exploratory | ok | True | 16937.4s |
| pdnc_northangerabbey | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 409 | 84.6% | exploratory | ok | True | 16937.4s |
| pdnc_northangerabbey | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 409 | 76.3% | exploratory | ok | True | 18596.5s |
| pdnc_northangerabbey | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 409 | 89.5% | exploratory | ok | True | 18596.5s |
| pdnc_northangerabbey | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 409 | 70.9% | exploratory | ok | True | 20067.2s |
| pdnc_northangerabbey | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 409 | 81.9% | exploratory | ok | True | 20067.2s |
| pdnc_northangerabbey | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 409 | 64.8% | exploratory | ok | True | 18462.7s |
| pdnc_northangerabbey | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 409 | 66.5% | exploratory | ok | True | 15152.5s |
| pdnc_northangerabbey | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 409 | 83.6% | exploratory | ok | True | 18462.7s |
| pdnc_northangerabbey | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 409 | 87.3% | exploratory | ok | True | 15152.5s |
| pdnc_northangerabbey | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 409 | 64.8% | exploratory | ok | True | 18075.0s |
| pdnc_northangerabbey | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 409 | 66.5% | exploratory | ok | True | 15365.9s |
| pdnc_northangerabbey | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 409 | 84.6% | exploratory | ok | True | 18075.0s |
| pdnc_northangerabbey | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 409 | 84.6% | exploratory | ok | True | 15365.9s |
| pdnc_northangerabbey | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 409 | 61.1% | exploratory | ok | True | 13546.7s |
| pdnc_northangerabbey | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 409 | 80.2% | exploratory | ok | True | 13546.7s |
| pdnc_northangerabbey | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 409 | 65.0% | exploratory | ok | True | 13447.2s |
| pdnc_northangerabbey | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 409 | 85.6% | exploratory | ok | True | 13447.2s |
| pdnc_northangerabbey | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 409 | 64.8% | exploratory | ok | True | 20476.2s |
| pdnc_northangerabbey | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 409 | 84.1% | exploratory | ok | True | 20476.2s |
| pdnc_northangerabbey | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 409 | 93.6% | exploratory | ok | True | 17907.4s |
| pdnc_northangerabbey | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 409 | 78.2% | exploratory | ok | True | 17433.7s |
| pdnc_northangerabbey | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 409 | 91.0% | exploratory | ok | True | 23771.8s |
| pdnc_northangerabbey | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 409 | 90.7% | exploratory | ok | True | 16506.1s |
| pdnc_northangerabbey | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 409 | 93.6% | exploratory | ok | True | 19422.4s |
| pdnc_northangerabbey | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 409 | 91.7% | exploratory | ok | True | 18842.9s |
| pdnc_northangerabbey | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 409 | 84.1% | exploratory | ok | True | 11215.0s |
| pdnc_northangerabbey | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 409 | 90.5% | exploratory | ok | True | 18806.6s |
| pdnc_northangerabbey | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 409 | 97.3% | exploratory | ok | True | 23199.7s |
| pdnc_northangerabbey | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 409 | 90.7% | exploratory | ok | True | 15210.3s |
| pdnc_northangerabbey | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | lora | 409 | 25.9% | exploratory | ok | True | 15210.3s |
| pdnc_northangerabbey | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 409 | 33.0% | exploratory | ok | True | 44060.3s |
| pdnc_northangerabbey | qwen35-9b-q4km | local-lmstudio | lmstudio | 12288 | base | 106 | 73.6% | historical_only | ok | False | 7830.3s |
| pdnc_northangerabbey | qwen35-9b-small6 | local-lmstudio | lmstudio | 4096 | base | 672 | 46.6% | exploratory | ok | True | 100765.6s |
| pdnc_northangerabbey | qwen38-q3kxl | local-lmstudio | lmstudio | 12288 | base | 106 | 93.4% | historical_only | ok | False | 16473.7s |
| pdnc_northangerabbey | qwen38-rightsclean-michel2 | local-lmstudio | lmstudio | 32768 | base | 409 | 91.4% | exploratory | ok | True | 27420.0s |
| pdnc_northangerabbey | qwen38-rightsclean-michel2 | local-lmstudio | lmstudio | 32768 | lora | 409 | 90.7% | exploratory | ok | True | 27420.0s |
| pdnc_olivertwist | a3b-iq1m | local-lmstudio | lmstudio | 12288 | base | 33 | 81.8% | historical_only | ok | False | 6635.6s |
| pdnc_olivertwist | a3b-iq2xxs | local-lmstudio | lmstudio | 12288 | base | 33 | 81.8% | historical_only | ok | False | 6787.4s |
| pdnc_olivertwist | deepseek-v4-pro | local-lmstudio | lmstudio | 131072 | base | 33 | 90.9% | historical_only | ok | False | 1396.4s |
| pdnc_olivertwist | qwen3-8b | local-lmstudio | lmstudio | 32768 | base | 33 | 75.8% | historical_only | ok | False | 6259.3s |
| pdnc_olivertwist | qwen35-9b-q4km | local-lmstudio | lmstudio | 12288 | base | 33 | 87.9% | historical_only | ok | False | 7830.3s |
| pdnc_olivertwist | qwen38-q3kxl | local-lmstudio | lmstudio | 12288 | base | 33 | 93.9% | historical_only | ok | False | 16473.7s |
| pdnc_persuasion | a3b-iq1m | local-lmstudio | lmstudio | 12288 | base | 53 | 96.2% | historical_only | ok | False | 6635.6s |
| pdnc_persuasion | a3b-iq2xxs | local-lmstudio | lmstudio | 12288 | base | 53 | 94.3% | historical_only | ok | False | 6787.4s |
| pdnc_persuasion | deepseek-v4-pro | local-lmstudio | lmstudio | 131072 | base | 53 | 98.1% | historical_only | ok | False | 1396.4s |
| pdnc_persuasion | followup | local-lmstudio | lmstudio | 32768 | base | 59 | 98.3% | exploratory | ok | False | 6735.5s |
| pdnc_persuasion | followup | local-lmstudio | lmstudio | 32768 | base | 59 | 98.3% | exploratory | ok | False | 3551.8s |
| pdnc_persuasion | followup | local-lmstudio | lmstudio | 32768 | base | 59 | 98.3% | exploratory | ok | False | 3521.7s |
| pdnc_persuasion | followup | local-lmstudio | lmstudio | 32768 | base | 219 | 76.3% | exploratory | ok | False | 16284.8s |
| pdnc_persuasion | followup | local-lmstudio | lmstudio | 32768 | base | 219 | 89.5% | exploratory | ok | False | 20629.2s |
| pdnc_persuasion | followup | local-lmstudio | lmstudio | 32768 | lora | 59 | 98.3% | exploratory | ok | False | 6735.5s |
| pdnc_persuasion | followup | local-lmstudio | lmstudio | 32768 | lora | 59 | 91.5% | exploratory | ok | False | 3551.8s |
| pdnc_persuasion | followup | local-lmstudio | lmstudio | 32768 | lora | 59 | 91.5% | exploratory | ok | False | 3521.7s |
| pdnc_persuasion | followup | local-lmstudio | lmstudio | 32768 | lora | 219 | 67.6% | exploratory | ok | False | 16284.8s |
| pdnc_persuasion | followup | local-lmstudio | lmstudio | 32768 | lora | 219 | 91.3% | exploratory | ok | False | 20629.2s |
| pdnc_persuasion | gemma4-e2b-w25-q4km | local-lmstudio | lmstudio | 32768 | base | 219 | 53.0% | exploratory | ok | True | 10719.3s |
| pdnc_persuasion | gemma4-e2b-w25-q4km | local-lmstudio | lmstudio | 32768 | lora | 219 | 58.9% | exploratory | ok | True | 10719.3s |
| pdnc_persuasion | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 219 | 0.0% | exploratory | ok | True | 25722.8s |
| pdnc_persuasion | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 219 | 95.9% | exploratory | ok | True | 20725.3s |
| pdnc_persuasion | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 219 | 96.8% | exploratory | ok | True | 14140.2s |
| pdnc_persuasion | muse-glimmer-30b-q4 | local-lmstudio | lmstudio | 32768 | base | 219 | 96.3% | exploratory | ok | True | 12940.3s |
| pdnc_persuasion | muse-iq3xxs-gen3 | local-lmstudio | lmstudio | 32768 | base | 219 | 92.7% | exploratory | ok | True | 16400.3s |
| pdnc_persuasion | muse-iq3xxs-gen3 | local-lmstudio | lmstudio | 32768 | lora | 219 | 89.5% | exploratory | ok | True | 16400.3s |
| pdnc_persuasion | muse-q4-rerun | local-lmstudio | lmstudio | 32768 | base | 93 | 96.8% | exploratory | ok | False | 9728.4s |
| pdnc_persuasion | muse-q4-rerun | local-lmstudio | lmstudio | 32768 | lora | 93 | 3.2% | exploratory | ok | False | 9728.4s |
| pdnc_persuasion | muse-window25b-iq3xxs | local-lmstudio | lmstudio | 32768 | base | 219 | 95.9% | exploratory | ok | True | 18242.7s |
| pdnc_persuasion | muse-window25b-iq3xxs | local-lmstudio | lmstudio | 32768 | lora | 219 | 97.3% | exploratory | ok | True | 18242.7s |
| pdnc_persuasion | muse-window25b-q4km | local-lmstudio | lmstudio | 32768 | base | 219 | 96.3% | exploratory | ok | True | 46982.2s |
| pdnc_persuasion | muse-window25b-q4km | local-lmstudio | lmstudio | 32768 | lora | 219 | 98.2% | exploratory | ok | True | 46982.2s |
| pdnc_persuasion | nemotron-3-ultra-550b-a55b | local-lmstudio | lmstudio | 262144 | base | 309 | 97.1% | exploratory | ok | False | 3002.0s |
| pdnc_persuasion | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 219 | 90.4% | exploratory | ok | False | 3368.2s |
| pdnc_persuasion | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 219 | 92.2% | exploratory | ok | False | 14244.5s |
| pdnc_persuasion | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 219 | 95.9% | exploratory | ok | False | 12732.0s |
| pdnc_persuasion | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 219 | 95.4% | exploratory | ok | False | 12748.7s |
| pdnc_persuasion | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 219 | 96.8% | exploratory | ok | False | 29403.1s |
| pdnc_persuasion | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 219 | 97.7% | exploratory | ok | True | 11894.8s |
| pdnc_persuasion | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 219 | 96.3% | exploratory | ok | False | 31964.4s |
| pdnc_persuasion | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 219 | 95.9% | exploratory | ok | False | 3368.2s |
| pdnc_persuasion | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 219 | 79.5% | exploratory | ok | False | 14244.5s |
| pdnc_persuasion | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 219 | 71.7% | exploratory | ok | False | 12732.0s |
| pdnc_persuasion | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 219 | 26.5% | exploratory | ok | False | 12748.7s |
| pdnc_persuasion | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 219 | 99.1% | exploratory | ok | False | 29403.1s |
| pdnc_persuasion | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 219 | 98.6% | exploratory | ok | True | 11894.8s |
| pdnc_persuasion | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 219 | 98.2% | exploratory | ok | False | 31964.4s |
| pdnc_persuasion | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 219 | 73.1% | exploratory | ok | True | 20929.1s |
| pdnc_persuasion | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 219 | 90.0% | exploratory | ok | True | 21169.7s |
| pdnc_persuasion | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 219 | 69.9% | exploratory | ok | True | 20929.1s |
| pdnc_persuasion | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 219 | 90.4% | exploratory | ok | True | 21169.7s |
| pdnc_persuasion | qwen3-8b | local-lmstudio | lmstudio | 32768 | base | 53 | 86.8% | historical_only | ok | False | 6259.3s |
| pdnc_persuasion | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 219 | 61.2% | exploratory | ok | True | 15086.3s |
| pdnc_persuasion | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 219 | 80.4% | exploratory | ok | True | 15086.3s |
| pdnc_persuasion | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 219 | 58.9% | exploratory | ok | True | 16937.4s |
| pdnc_persuasion | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 219 | 83.6% | exploratory | ok | True | 16937.4s |
| pdnc_persuasion | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 219 | 80.8% | exploratory | ok | True | 18596.5s |
| pdnc_persuasion | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 219 | 90.4% | exploratory | ok | True | 18596.5s |
| pdnc_persuasion | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 219 | 75.8% | exploratory | ok | True | 20067.2s |
| pdnc_persuasion | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 219 | 87.7% | exploratory | ok | True | 20067.2s |
| pdnc_persuasion | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 219 | 70.8% | exploratory | ok | True | 18462.7s |
| pdnc_persuasion | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 219 | 63.9% | exploratory | ok | True | 15152.5s |
| pdnc_persuasion | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 219 | 81.3% | exploratory | ok | True | 18462.7s |
| pdnc_persuasion | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 219 | 83.1% | exploratory | ok | True | 15152.5s |
| pdnc_persuasion | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 219 | 70.8% | exploratory | ok | True | 18075.0s |
| pdnc_persuasion | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 219 | 63.9% | exploratory | ok | True | 15365.9s |
| pdnc_persuasion | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 219 | 82.6% | exploratory | ok | True | 18075.0s |
| pdnc_persuasion | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 219 | 79.0% | exploratory | ok | True | 15365.9s |
| pdnc_persuasion | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 219 | 68.9% | exploratory | ok | True | 13546.7s |
| pdnc_persuasion | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 219 | 86.3% | exploratory | ok | True | 13546.7s |
| pdnc_persuasion | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 219 | 74.9% | exploratory | ok | True | 13447.2s |
| pdnc_persuasion | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 219 | 89.5% | exploratory | ok | True | 13447.2s |
| pdnc_persuasion | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 219 | 70.8% | exploratory | ok | True | 20476.2s |
| pdnc_persuasion | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 219 | 76.3% | exploratory | ok | True | 20476.2s |
| pdnc_persuasion | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 219 | 94.5% | exploratory | ok | True | 17907.4s |
| pdnc_persuasion | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 219 | 81.7% | exploratory | ok | True | 17433.7s |
| pdnc_persuasion | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 219 | 94.1% | exploratory | ok | True | 23771.8s |
| pdnc_persuasion | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 219 | 91.3% | exploratory | ok | True | 16506.1s |
| pdnc_persuasion | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 219 | 95.0% | exploratory | ok | True | 19422.4s |
| pdnc_persuasion | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 219 | 94.5% | exploratory | ok | True | 18842.9s |
| pdnc_persuasion | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 219 | 86.3% | exploratory | ok | True | 11215.0s |
| pdnc_persuasion | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 219 | 92.2% | exploratory | ok | True | 18806.6s |
| pdnc_persuasion | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 219 | 94.5% | exploratory | ok | True | 23199.7s |
| pdnc_persuasion | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 219 | 95.9% | exploratory | ok | True | 15210.3s |
| pdnc_persuasion | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | lora | 219 | 71.7% | exploratory | ok | True | 15210.3s |
| pdnc_persuasion | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 219 | 47.9% | exploratory | ok | True | 44060.3s |
| pdnc_persuasion | qwen35-9b-q4km | local-lmstudio | lmstudio | 12288 | base | 53 | 83.0% | historical_only | ok | False | 7830.3s |
| pdnc_persuasion | qwen35-9b-small6 | local-lmstudio | lmstudio | 4096 | base | 309 | 44.3% | exploratory | ok | True | 100765.6s |
| pdnc_persuasion | qwen38-q3kxl | local-lmstudio | lmstudio | 12288 | base | 53 | 92.5% | historical_only | ok | False | 16473.7s |
| pdnc_persuasion | qwen38-rightsclean-michel2 | local-lmstudio | lmstudio | 32768 | base | 219 | 89.5% | exploratory | ok | True | 27420.0s |
| pdnc_persuasion | qwen38-rightsclean-michel2 | local-lmstudio | lmstudio | 32768 | lora | 219 | 91.3% | exploratory | ok | True | 27420.0s |
| pdnc_prideandprejudice | a3b-iq1m | local-lmstudio | lmstudio | 12288 | base | 115 | 96.5% | historical_only | ok | False | 6635.6s |
| pdnc_prideandprejudice | a3b-iq2xxs | local-lmstudio | lmstudio | 12288 | base | 115 | 94.8% | historical_only | ok | False | 6787.4s |
| pdnc_prideandprejudice | deepseek-v4-pro | local-lmstudio | lmstudio | 131072 | base | 115 | 98.3% | historical_only | ok | False | 1396.4s |
| pdnc_prideandprejudice | followup | local-lmstudio | lmstudio | 32768 | base | 85 | 83.5% | exploratory | ok | False | 6735.5s |
| pdnc_prideandprejudice | followup | local-lmstudio | lmstudio | 32768 | base | 85 | 83.5% | exploratory | ok | False | 3551.8s |
| pdnc_prideandprejudice | followup | local-lmstudio | lmstudio | 32768 | base | 85 | 83.5% | exploratory | ok | False | 3521.7s |
| pdnc_prideandprejudice | followup | local-lmstudio | lmstudio | 32768 | base | 296 | 71.3% | exploratory | ok | False | 16284.8s |
| pdnc_prideandprejudice | followup | local-lmstudio | lmstudio | 32768 | base | 296 | 88.9% | exploratory | ok | False | 20629.2s |
| pdnc_prideandprejudice | followup | local-lmstudio | lmstudio | 32768 | lora | 85 | 85.9% | exploratory | ok | False | 6735.5s |
| pdnc_prideandprejudice | followup | local-lmstudio | lmstudio | 32768 | lora | 85 | 89.4% | exploratory | ok | False | 3551.8s |
| pdnc_prideandprejudice | followup | local-lmstudio | lmstudio | 32768 | lora | 85 | 82.4% | exploratory | ok | False | 3521.7s |
| pdnc_prideandprejudice | followup | local-lmstudio | lmstudio | 32768 | lora | 296 | 78.0% | exploratory | ok | False | 16284.8s |
| pdnc_prideandprejudice | followup | local-lmstudio | lmstudio | 32768 | lora | 296 | 88.9% | exploratory | ok | False | 20629.2s |
| pdnc_prideandprejudice | gemma4-e2b-w25-q4km | local-lmstudio | lmstudio | 32768 | base | 296 | 47.3% | exploratory | ok | True | 10719.3s |
| pdnc_prideandprejudice | gemma4-e2b-w25-q4km | local-lmstudio | lmstudio | 32768 | lora | 296 | 53.7% | exploratory | ok | True | 10719.3s |
| pdnc_prideandprejudice | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 296 | 0.0% | exploratory | ok | True | 25722.8s |
| pdnc_prideandprejudice | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 296 | 92.6% | exploratory | ok | True | 20725.3s |
| pdnc_prideandprejudice | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 296 | 92.2% | exploratory | ok | True | 14140.2s |
| pdnc_prideandprejudice | muse-glimmer-30b-q4 | local-lmstudio | lmstudio | 32768 | base | 296 | 93.2% | exploratory | ok | True | 12940.3s |
| pdnc_prideandprejudice | muse-iq3xxs-gen3 | local-lmstudio | lmstudio | 32768 | base | 296 | 90.2% | exploratory | ok | True | 16400.3s |
| pdnc_prideandprejudice | muse-iq3xxs-gen3 | local-lmstudio | lmstudio | 32768 | lora | 296 | 84.5% | exploratory | ok | True | 16400.3s |
| pdnc_prideandprejudice | muse-q4-rerun | local-lmstudio | lmstudio | 32768 | base | 113 | 92.9% | exploratory | ok | False | 9728.4s |
| pdnc_prideandprejudice | muse-q4-rerun | local-lmstudio | lmstudio | 32768 | lora | 113 | 15.9% | exploratory | ok | False | 9728.4s |
| pdnc_prideandprejudice | muse-window25b-iq3xxs | local-lmstudio | lmstudio | 32768 | base | 296 | 89.5% | exploratory | ok | True | 18242.7s |
| pdnc_prideandprejudice | muse-window25b-iq3xxs | local-lmstudio | lmstudio | 32768 | lora | 296 | 95.9% | exploratory | ok | True | 18242.7s |
| pdnc_prideandprejudice | muse-window25b-q4km | local-lmstudio | lmstudio | 32768 | base | 296 | 93.2% | exploratory | ok | True | 46982.2s |
| pdnc_prideandprejudice | muse-window25b-q4km | local-lmstudio | lmstudio | 32768 | lora | 296 | 95.3% | exploratory | ok | True | 46982.2s |
| pdnc_prideandprejudice | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 296 | 87.8% | exploratory | ok | False | 3368.2s |
| pdnc_prideandprejudice | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 296 | 91.6% | exploratory | ok | False | 14244.5s |
| pdnc_prideandprejudice | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 296 | 92.6% | exploratory | ok | False | 12732.0s |
| pdnc_prideandprejudice | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 296 | 94.9% | exploratory | ok | False | 12748.7s |
| pdnc_prideandprejudice | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 296 | 96.6% | exploratory | ok | False | 29403.1s |
| pdnc_prideandprejudice | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 296 | 95.9% | exploratory | ok | True | 11894.8s |
| pdnc_prideandprejudice | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 296 | 94.6% | exploratory | ok | False | 31964.4s |
| pdnc_prideandprejudice | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 296 | 89.2% | exploratory | ok | False | 3368.2s |
| pdnc_prideandprejudice | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 296 | 87.2% | exploratory | ok | False | 14244.5s |
| pdnc_prideandprejudice | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 296 | 87.8% | exploratory | ok | False | 12732.0s |
| pdnc_prideandprejudice | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 296 | 86.1% | exploratory | ok | False | 12748.7s |
| pdnc_prideandprejudice | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 296 | 96.3% | exploratory | ok | False | 29403.1s |
| pdnc_prideandprejudice | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 296 | 96.6% | exploratory | ok | True | 11894.8s |
| pdnc_prideandprejudice | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 296 | 97.0% | exploratory | ok | False | 31964.4s |
| pdnc_prideandprejudice | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 296 | 69.6% | exploratory | ok | True | 20929.1s |
| pdnc_prideandprejudice | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 296 | 88.9% | exploratory | ok | True | 21169.7s |
| pdnc_prideandprejudice | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 296 | 74.3% | exploratory | ok | True | 20929.1s |
| pdnc_prideandprejudice | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 296 | 77.0% | exploratory | ok | True | 21169.7s |
| pdnc_prideandprejudice | qwen3-8b | local-lmstudio | lmstudio | 32768 | base | 115 | 87.0% | historical_only | ok | False | 6259.3s |
| pdnc_prideandprejudice | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 296 | 65.2% | exploratory | ok | True | 15086.3s |
| pdnc_prideandprejudice | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 296 | 68.9% | exploratory | ok | True | 15086.3s |
| pdnc_prideandprejudice | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 296 | 60.1% | exploratory | ok | True | 16937.4s |
| pdnc_prideandprejudice | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 296 | 69.3% | exploratory | ok | True | 16937.4s |
| pdnc_prideandprejudice | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 296 | 72.6% | exploratory | ok | True | 18596.5s |
| pdnc_prideandprejudice | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 296 | 83.4% | exploratory | ok | True | 18596.5s |
| pdnc_prideandprejudice | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 296 | 71.3% | exploratory | ok | True | 20067.2s |
| pdnc_prideandprejudice | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 296 | 81.1% | exploratory | ok | True | 20067.2s |
| pdnc_prideandprejudice | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 296 | 59.5% | exploratory | ok | True | 18462.7s |
| pdnc_prideandprejudice | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 296 | 59.1% | exploratory | ok | True | 15152.5s |
| pdnc_prideandprejudice | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 296 | 76.4% | exploratory | ok | True | 18462.7s |
| pdnc_prideandprejudice | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 296 | 76.0% | exploratory | ok | True | 15152.5s |
| pdnc_prideandprejudice | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 296 | 59.5% | exploratory | ok | True | 18075.0s |
| pdnc_prideandprejudice | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 296 | 59.1% | exploratory | ok | True | 15365.9s |
| pdnc_prideandprejudice | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 296 | 72.0% | exploratory | ok | True | 18075.0s |
| pdnc_prideandprejudice | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 296 | 72.6% | exploratory | ok | True | 15365.9s |
| pdnc_prideandprejudice | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 296 | 58.1% | exploratory | ok | True | 13546.7s |
| pdnc_prideandprejudice | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 296 | 70.3% | exploratory | ok | True | 13546.7s |
| pdnc_prideandprejudice | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 296 | 61.1% | exploratory | ok | True | 13447.2s |
| pdnc_prideandprejudice | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 296 | 79.4% | exploratory | ok | True | 13447.2s |
| pdnc_prideandprejudice | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 296 | 59.5% | exploratory | ok | True | 20476.2s |
| pdnc_prideandprejudice | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 296 | 67.2% | exploratory | ok | True | 20476.2s |
| pdnc_prideandprejudice | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 296 | 92.6% | exploratory | ok | True | 17907.4s |
| pdnc_prideandprejudice | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 296 | 78.4% | exploratory | ok | True | 17433.7s |
| pdnc_prideandprejudice | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 296 | 84.8% | exploratory | ok | True | 23771.8s |
| pdnc_prideandprejudice | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 296 | 89.2% | exploratory | ok | True | 16506.1s |
| pdnc_prideandprejudice | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 296 | 91.6% | exploratory | ok | True | 19422.4s |
| pdnc_prideandprejudice | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 296 | 89.5% | exploratory | ok | True | 18842.9s |
| pdnc_prideandprejudice | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 296 | 80.4% | exploratory | ok | True | 11215.0s |
| pdnc_prideandprejudice | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 296 | 93.6% | exploratory | ok | True | 18806.6s |
| pdnc_prideandprejudice | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 296 | 93.2% | exploratory | ok | True | 23199.7s |
| pdnc_prideandprejudice | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 296 | 92.6% | exploratory | ok | True | 15210.3s |
| pdnc_prideandprejudice | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | lora | 296 | 87.8% | exploratory | ok | True | 15210.3s |
| pdnc_prideandprejudice | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 296 | 24.3% | exploratory | ok | True | 44060.3s |
| pdnc_prideandprejudice | qwen35-9b-q4km | local-lmstudio | lmstudio | 12288 | base | 115 | 84.3% | historical_only | ok | False | 7830.3s |
| pdnc_prideandprejudice | qwen35-9b-small6 | local-lmstudio | lmstudio | 4096 | base | 836 | 40.4% | exploratory | ok | True | 100765.6s |
| pdnc_prideandprejudice | qwen38-q3kxl | local-lmstudio | lmstudio | 12288 | base | 115 | 99.1% | historical_only | ok | False | 16473.7s |
| pdnc_prideandprejudice | qwen38-rightsclean-michel2 | local-lmstudio | lmstudio | 32768 | base | 296 | 88.9% | exploratory | ok | True | 27420.0s |
| pdnc_prideandprejudice | qwen38-rightsclean-michel2 | local-lmstudio | lmstudio | 32768 | lora | 296 | 88.9% | exploratory | ok | True | 27420.0s |
| pdnc_senseandsensibility | a3b-iq1m | local-lmstudio | lmstudio | 12288 | base | 69 | 95.7% | historical_only | ok | False | 6635.6s |
| pdnc_senseandsensibility | a3b-iq2xxs | local-lmstudio | lmstudio | 12288 | base | 69 | 95.7% | historical_only | ok | False | 6787.4s |
| pdnc_senseandsensibility | deepseek-v4-pro | local-lmstudio | lmstudio | 131072 | base | 69 | 100.0% | historical_only | ok | False | 1396.4s |
| pdnc_senseandsensibility | followup | local-lmstudio | lmstudio | 32768 | base | 72 | 95.8% | exploratory | ok | False | 6735.5s |
| pdnc_senseandsensibility | followup | local-lmstudio | lmstudio | 32768 | base | 72 | 95.8% | exploratory | ok | False | 3551.8s |
| pdnc_senseandsensibility | followup | local-lmstudio | lmstudio | 32768 | base | 72 | 95.8% | exploratory | ok | False | 3521.7s |
| pdnc_senseandsensibility | followup | local-lmstudio | lmstudio | 32768 | base | 223 | 73.5% | exploratory | ok | False | 16284.8s |
| pdnc_senseandsensibility | followup | local-lmstudio | lmstudio | 32768 | base | 223 | 93.3% | exploratory | ok | False | 20629.2s |
| pdnc_senseandsensibility | followup | local-lmstudio | lmstudio | 32768 | lora | 72 | 97.2% | exploratory | ok | False | 6735.5s |
| pdnc_senseandsensibility | followup | local-lmstudio | lmstudio | 32768 | lora | 72 | 86.1% | exploratory | ok | False | 3551.8s |
| pdnc_senseandsensibility | followup | local-lmstudio | lmstudio | 32768 | lora | 72 | 87.5% | exploratory | ok | False | 3521.7s |
| pdnc_senseandsensibility | followup | local-lmstudio | lmstudio | 32768 | lora | 223 | 75.8% | exploratory | ok | False | 16284.8s |
| pdnc_senseandsensibility | followup | local-lmstudio | lmstudio | 32768 | lora | 223 | 92.8% | exploratory | ok | False | 20629.2s |
| pdnc_senseandsensibility | gemma4-e2b-w25-q4km | local-lmstudio | lmstudio | 32768 | base | 223 | 50.2% | exploratory | ok | True | 10719.3s |
| pdnc_senseandsensibility | gemma4-e2b-w25-q4km | local-lmstudio | lmstudio | 32768 | lora | 223 | 58.3% | exploratory | ok | True | 10719.3s |
| pdnc_senseandsensibility | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 223 | 0.0% | exploratory | ok | True | 25722.8s |
| pdnc_senseandsensibility | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 223 | 96.0% | exploratory | ok | True | 20725.3s |
| pdnc_senseandsensibility | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 223 | 95.1% | exploratory | ok | True | 14140.2s |
| pdnc_senseandsensibility | muse-glimmer-30b-q4 | local-lmstudio | lmstudio | 32768 | base | 223 | 96.9% | exploratory | ok | True | 12940.3s |
| pdnc_senseandsensibility | muse-iq3xxs-gen3 | local-lmstudio | lmstudio | 32768 | base | 223 | 96.9% | exploratory | ok | True | 16400.3s |
| pdnc_senseandsensibility | muse-iq3xxs-gen3 | local-lmstudio | lmstudio | 32768 | lora | 223 | 90.6% | exploratory | ok | True | 16400.3s |
| pdnc_senseandsensibility | muse-q4-rerun | local-lmstudio | lmstudio | 32768 | base | 89 | 96.6% | exploratory | ok | False | 9728.4s |
| pdnc_senseandsensibility | muse-q4-rerun | local-lmstudio | lmstudio | 32768 | lora | 89 | 7.9% | exploratory | ok | False | 9728.4s |
| pdnc_senseandsensibility | muse-window25b-iq3xxs | local-lmstudio | lmstudio | 32768 | base | 223 | 96.4% | exploratory | ok | True | 18242.7s |
| pdnc_senseandsensibility | muse-window25b-iq3xxs | local-lmstudio | lmstudio | 32768 | lora | 223 | 97.3% | exploratory | ok | True | 18242.7s |
| pdnc_senseandsensibility | muse-window25b-q4km | local-lmstudio | lmstudio | 32768 | base | 223 | 96.9% | exploratory | ok | True | 46982.2s |
| pdnc_senseandsensibility | muse-window25b-q4km | local-lmstudio | lmstudio | 32768 | lora | 223 | 99.1% | exploratory | ok | True | 46982.2s |
| pdnc_senseandsensibility | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 223 | 91.9% | exploratory | ok | False | 3368.2s |
| pdnc_senseandsensibility | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 223 | 95.5% | exploratory | ok | False | 14244.5s |
| pdnc_senseandsensibility | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 223 | 96.0% | exploratory | ok | False | 12732.0s |
| pdnc_senseandsensibility | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 223 | 95.5% | exploratory | ok | False | 12748.7s |
| pdnc_senseandsensibility | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 223 | 96.9% | exploratory | ok | False | 29403.1s |
| pdnc_senseandsensibility | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 223 | 96.9% | exploratory | ok | True | 11894.8s |
| pdnc_senseandsensibility | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 223 | 96.9% | exploratory | ok | False | 31964.4s |
| pdnc_senseandsensibility | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 223 | 86.5% | exploratory | ok | False | 3368.2s |
| pdnc_senseandsensibility | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 223 | 94.2% | exploratory | ok | False | 14244.5s |
| pdnc_senseandsensibility | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 223 | 73.5% | exploratory | ok | False | 12732.0s |
| pdnc_senseandsensibility | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 223 | 70.0% | exploratory | ok | False | 12748.7s |
| pdnc_senseandsensibility | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 223 | 97.8% | exploratory | ok | False | 29403.1s |
| pdnc_senseandsensibility | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 223 | 97.3% | exploratory | ok | True | 11894.8s |
| pdnc_senseandsensibility | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 223 | 96.9% | exploratory | ok | False | 31964.4s |
| pdnc_senseandsensibility | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 223 | 71.7% | exploratory | ok | True | 20929.1s |
| pdnc_senseandsensibility | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 223 | 87.4% | exploratory | ok | True | 21169.7s |
| pdnc_senseandsensibility | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 223 | 84.3% | exploratory | ok | True | 20929.1s |
| pdnc_senseandsensibility | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 223 | 82.1% | exploratory | ok | True | 21169.7s |
| pdnc_senseandsensibility | qwen3-8b | local-lmstudio | lmstudio | 32768 | base | 69 | 75.4% | historical_only | ok | False | 6259.3s |
| pdnc_senseandsensibility | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 223 | 70.0% | exploratory | ok | True | 15086.3s |
| pdnc_senseandsensibility | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 223 | 74.4% | exploratory | ok | True | 15086.3s |
| pdnc_senseandsensibility | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 223 | 71.3% | exploratory | ok | True | 16937.4s |
| pdnc_senseandsensibility | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 223 | 70.0% | exploratory | ok | True | 16937.4s |
| pdnc_senseandsensibility | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 223 | 73.5% | exploratory | ok | True | 18596.5s |
| pdnc_senseandsensibility | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 223 | 86.5% | exploratory | ok | True | 18596.5s |
| pdnc_senseandsensibility | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 223 | 76.7% | exploratory | ok | True | 20067.2s |
| pdnc_senseandsensibility | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 223 | 87.4% | exploratory | ok | True | 20067.2s |
| pdnc_senseandsensibility | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 223 | 70.0% | exploratory | ok | True | 18462.7s |
| pdnc_senseandsensibility | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 223 | 58.7% | exploratory | ok | True | 15152.5s |
| pdnc_senseandsensibility | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 223 | 78.9% | exploratory | ok | True | 18462.7s |
| pdnc_senseandsensibility | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 223 | 74.9% | exploratory | ok | True | 15152.5s |
| pdnc_senseandsensibility | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 223 | 70.0% | exploratory | ok | True | 18075.0s |
| pdnc_senseandsensibility | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 223 | 58.7% | exploratory | ok | True | 15365.9s |
| pdnc_senseandsensibility | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 223 | 79.8% | exploratory | ok | True | 18075.0s |
| pdnc_senseandsensibility | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 223 | 79.4% | exploratory | ok | True | 15365.9s |
| pdnc_senseandsensibility | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 223 | 54.3% | exploratory | ok | True | 13546.7s |
| pdnc_senseandsensibility | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 223 | 75.8% | exploratory | ok | True | 13546.7s |
| pdnc_senseandsensibility | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 223 | 65.9% | exploratory | ok | True | 13447.2s |
| pdnc_senseandsensibility | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 223 | 77.1% | exploratory | ok | True | 13447.2s |
| pdnc_senseandsensibility | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 223 | 70.0% | exploratory | ok | True | 20476.2s |
| pdnc_senseandsensibility | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 223 | 76.7% | exploratory | ok | True | 20476.2s |
| pdnc_senseandsensibility | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 223 | 94.6% | exploratory | ok | True | 17907.4s |
| pdnc_senseandsensibility | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 223 | 78.5% | exploratory | ok | True | 17433.7s |
| pdnc_senseandsensibility | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 223 | 88.8% | exploratory | ok | True | 23771.8s |
| pdnc_senseandsensibility | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 223 | 89.7% | exploratory | ok | True | 16506.1s |
| pdnc_senseandsensibility | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 223 | 93.7% | exploratory | ok | True | 19422.4s |
| pdnc_senseandsensibility | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 223 | 92.4% | exploratory | ok | True | 18842.9s |
| pdnc_senseandsensibility | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 223 | 82.5% | exploratory | ok | True | 11215.0s |
| pdnc_senseandsensibility | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 223 | 89.7% | exploratory | ok | True | 18806.6s |
| pdnc_senseandsensibility | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 223 | 96.0% | exploratory | ok | True | 23199.7s |
| pdnc_senseandsensibility | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 223 | 96.0% | exploratory | ok | True | 15210.3s |
| pdnc_senseandsensibility | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | lora | 223 | 73.5% | exploratory | ok | True | 15210.3s |
| pdnc_senseandsensibility | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 223 | 48.9% | exploratory | ok | True | 44060.3s |
| pdnc_senseandsensibility | qwen35-9b-q4km | local-lmstudio | lmstudio | 12288 | base | 69 | 78.3% | historical_only | ok | False | 7830.3s |
| pdnc_senseandsensibility | qwen35-9b-small6 | local-lmstudio | lmstudio | 4096 | base | 609 | 42.9% | exploratory | ok | True | 100765.6s |
| pdnc_senseandsensibility | qwen38-q3kxl | local-lmstudio | lmstudio | 12288 | base | 69 | 98.6% | historical_only | ok | False | 16473.7s |
| pdnc_senseandsensibility | qwen38-rightsclean-michel2 | local-lmstudio | lmstudio | 32768 | base | 223 | 93.3% | exploratory | ok | True | 27420.0s |
| pdnc_senseandsensibility | qwen38-rightsclean-michel2 | local-lmstudio | lmstudio | 32768 | lora | 223 | 93.7% | exploratory | ok | True | 27420.0s |
| pdnc_theageofinnocence | a3b-iq1m | local-lmstudio | lmstudio | 12288 | base | 92 | 88.0% | historical_only | ok | False | 6635.6s |
| pdnc_theageofinnocence | a3b-iq2xxs | local-lmstudio | lmstudio | 12288 | base | 92 | 84.8% | historical_only | ok | False | 6787.4s |
| pdnc_theageofinnocence | deepseek-v4-pro | local-lmstudio | lmstudio | 131072 | base | 92 | 96.7% | historical_only | ok | False | 1396.4s |
| pdnc_theageofinnocence | qwen3-8b | local-lmstudio | lmstudio | 32768 | base | 92 | 95.7% | historical_only | ok | False | 6259.3s |
| pdnc_theageofinnocence | qwen35-9b-q4km | local-lmstudio | lmstudio | 12288 | base | 92 | 70.7% | historical_only | ok | False | 7830.3s |
| pdnc_theageofinnocence | qwen38-q3kxl | local-lmstudio | lmstudio | 12288 | base | 92 | 95.7% | historical_only | ok | False | 16473.7s |
| pdnc_theawakening | a3b-iq1m | local-lmstudio | lmstudio | 12288 | base | 102 | 98.0% | historical_only | ok | False | 6635.6s |
| pdnc_theawakening | a3b-iq2xxs | local-lmstudio | lmstudio | 12288 | base | 102 | 90.2% | historical_only | ok | False | 6787.4s |
| pdnc_theawakening | deepseek-v4-pro | local-lmstudio | lmstudio | 131072 | base | 102 | 97.1% | historical_only | ok | False | 1396.4s |
| pdnc_theawakening | followup | local-lmstudio | lmstudio | 32768 | base | 76 | 94.7% | exploratory | ok | False | 6735.5s |
| pdnc_theawakening | followup | local-lmstudio | lmstudio | 32768 | base | 76 | 94.7% | exploratory | ok | False | 3551.8s |
| pdnc_theawakening | followup | local-lmstudio | lmstudio | 32768 | base | 76 | 94.7% | exploratory | ok | False | 3521.7s |
| pdnc_theawakening | followup | local-lmstudio | lmstudio | 32768 | base | 290 | 75.2% | exploratory | ok | False | 16284.8s |
| pdnc_theawakening | followup | local-lmstudio | lmstudio | 32768 | base | 290 | 91.7% | exploratory | ok | False | 20629.2s |
| pdnc_theawakening | followup | local-lmstudio | lmstudio | 32768 | lora | 76 | 94.7% | exploratory | ok | False | 6735.5s |
| pdnc_theawakening | followup | local-lmstudio | lmstudio | 32768 | lora | 76 | 96.1% | exploratory | ok | False | 3551.8s |
| pdnc_theawakening | followup | local-lmstudio | lmstudio | 32768 | lora | 76 | 86.8% | exploratory | ok | False | 3521.7s |
| pdnc_theawakening | followup | local-lmstudio | lmstudio | 32768 | lora | 290 | 81.4% | exploratory | ok | False | 16284.8s |
| pdnc_theawakening | followup | local-lmstudio | lmstudio | 32768 | lora | 290 | 92.8% | exploratory | ok | False | 20629.2s |
| pdnc_theawakening | gemma4-e2b-w25-q4km | local-lmstudio | lmstudio | 32768 | base | 290 | 59.7% | exploratory | ok | True | 10719.3s |
| pdnc_theawakening | gemma4-e2b-w25-q4km | local-lmstudio | lmstudio | 32768 | lora | 290 | 67.6% | exploratory | ok | True | 10719.3s |
| pdnc_theawakening | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 290 | 0.0% | exploratory | ok | True | 25722.8s |
| pdnc_theawakening | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 290 | 93.8% | exploratory | ok | True | 20725.3s |
| pdnc_theawakening | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 290 | 94.8% | exploratory | ok | True | 14140.2s |
| pdnc_theawakening | muse-glimmer-30b-q4 | local-lmstudio | lmstudio | 32768 | base | 290 | 95.5% | exploratory | ok | True | 12940.3s |
| pdnc_theawakening | muse-iq3xxs-gen3 | local-lmstudio | lmstudio | 32768 | base | 290 | 94.1% | exploratory | ok | True | 16400.3s |
| pdnc_theawakening | muse-iq3xxs-gen3 | local-lmstudio | lmstudio | 32768 | lora | 290 | 94.5% | exploratory | ok | True | 16400.3s |
| pdnc_theawakening | muse-q4-rerun | local-lmstudio | lmstudio | 32768 | base | 97 | 94.8% | exploratory | ok | False | 9728.4s |
| pdnc_theawakening | muse-q4-rerun | local-lmstudio | lmstudio | 32768 | lora | 97 | 22.7% | exploratory | ok | False | 9728.4s |
| pdnc_theawakening | muse-window25b-iq3xxs | local-lmstudio | lmstudio | 32768 | base | 290 | 95.9% | exploratory | ok | True | 18242.7s |
| pdnc_theawakening | muse-window25b-iq3xxs | local-lmstudio | lmstudio | 32768 | lora | 290 | 94.8% | exploratory | ok | True | 18242.7s |
| pdnc_theawakening | muse-window25b-q4km | local-lmstudio | lmstudio | 32768 | base | 290 | 95.5% | exploratory | ok | True | 46982.2s |
| pdnc_theawakening | muse-window25b-q4km | local-lmstudio | lmstudio | 32768 | lora | 290 | 97.2% | exploratory | ok | True | 46982.2s |
| pdnc_theawakening | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 290 | 90.3% | exploratory | ok | False | 3368.2s |
| pdnc_theawakening | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 290 | 95.9% | exploratory | ok | False | 14244.5s |
| pdnc_theawakening | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 290 | 95.5% | exploratory | ok | False | 12732.0s |
| pdnc_theawakening | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 290 | 96.2% | exploratory | ok | False | 12748.7s |
| pdnc_theawakening | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 290 | 96.6% | exploratory | ok | False | 29403.1s |
| pdnc_theawakening | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 290 | 94.5% | exploratory | ok | True | 11894.8s |
| pdnc_theawakening | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 290 | 96.9% | exploratory | ok | False | 31964.4s |
| pdnc_theawakening | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 290 | 93.4% | exploratory | ok | False | 3368.2s |
| pdnc_theawakening | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 290 | 94.5% | exploratory | ok | False | 14244.5s |
| pdnc_theawakening | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 290 | 93.1% | exploratory | ok | False | 12732.0s |
| pdnc_theawakening | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 290 | 94.1% | exploratory | ok | False | 12748.7s |
| pdnc_theawakening | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 290 | 97.6% | exploratory | ok | False | 29403.1s |
| pdnc_theawakening | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 290 | 96.9% | exploratory | ok | True | 11894.8s |
| pdnc_theawakening | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 290 | 98.3% | exploratory | ok | False | 31964.4s |
| pdnc_theawakening | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 290 | 74.1% | exploratory | ok | True | 20929.1s |
| pdnc_theawakening | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 290 | 88.6% | exploratory | ok | True | 21169.7s |
| pdnc_theawakening | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 290 | 83.8% | exploratory | ok | True | 20929.1s |
| pdnc_theawakening | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 290 | 89.0% | exploratory | ok | True | 21169.7s |
| pdnc_theawakening | qwen3-8b | local-lmstudio | lmstudio | 32768 | base | 102 | 89.2% | historical_only | ok | False | 6259.3s |
| pdnc_theawakening | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 290 | 76.6% | exploratory | ok | True | 15086.3s |
| pdnc_theawakening | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 290 | 80.7% | exploratory | ok | True | 15086.3s |
| pdnc_theawakening | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 290 | 71.7% | exploratory | ok | True | 16937.4s |
| pdnc_theawakening | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 290 | 83.1% | exploratory | ok | True | 16937.4s |
| pdnc_theawakening | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 290 | 85.9% | exploratory | ok | True | 18596.5s |
| pdnc_theawakening | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 290 | 83.8% | exploratory | ok | True | 18596.5s |
| pdnc_theawakening | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 290 | 80.3% | exploratory | ok | True | 20067.2s |
| pdnc_theawakening | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 290 | 79.3% | exploratory | ok | True | 20067.2s |
| pdnc_theawakening | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 290 | 77.9% | exploratory | ok | True | 18462.7s |
| pdnc_theawakening | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 290 | 78.6% | exploratory | ok | True | 15152.5s |
| pdnc_theawakening | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 290 | 85.5% | exploratory | ok | True | 18462.7s |
| pdnc_theawakening | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 290 | 85.2% | exploratory | ok | True | 15152.5s |
| pdnc_theawakening | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 290 | 77.9% | exploratory | ok | True | 18075.0s |
| pdnc_theawakening | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 290 | 78.6% | exploratory | ok | True | 15365.9s |
| pdnc_theawakening | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 290 | 89.3% | exploratory | ok | True | 18075.0s |
| pdnc_theawakening | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 290 | 87.2% | exploratory | ok | True | 15365.9s |
| pdnc_theawakening | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 290 | 71.7% | exploratory | ok | True | 13546.7s |
| pdnc_theawakening | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 290 | 83.8% | exploratory | ok | True | 13546.7s |
| pdnc_theawakening | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 290 | 85.2% | exploratory | ok | True | 13447.2s |
| pdnc_theawakening | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 290 | 86.2% | exploratory | ok | True | 13447.2s |
| pdnc_theawakening | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 290 | 77.9% | exploratory | ok | True | 20476.2s |
| pdnc_theawakening | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 290 | 73.4% | exploratory | ok | True | 20476.2s |
| pdnc_theawakening | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 290 | 94.8% | exploratory | ok | True | 17907.4s |
| pdnc_theawakening | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 290 | 77.9% | exploratory | ok | True | 17433.7s |
| pdnc_theawakening | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 290 | 90.7% | exploratory | ok | True | 23771.8s |
| pdnc_theawakening | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 290 | 92.8% | exploratory | ok | True | 16506.1s |
| pdnc_theawakening | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 290 | 92.8% | exploratory | ok | True | 19422.4s |
| pdnc_theawakening | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 290 | 90.0% | exploratory | ok | True | 18842.9s |
| pdnc_theawakening | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 290 | 83.8% | exploratory | ok | True | 11215.0s |
| pdnc_theawakening | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 290 | 92.4% | exploratory | ok | True | 18806.6s |
| pdnc_theawakening | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 290 | 93.4% | exploratory | ok | True | 23199.7s |
| pdnc_theawakening | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 290 | 95.5% | exploratory | ok | True | 15210.3s |
| pdnc_theawakening | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | lora | 290 | 93.1% | exploratory | ok | True | 15210.3s |
| pdnc_theawakening | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 290 | 41.7% | exploratory | ok | True | 44060.3s |
| pdnc_theawakening | qwen35-9b-q4km | local-lmstudio | lmstudio | 12288 | base | 102 | 92.2% | historical_only | ok | False | 7830.3s |
| pdnc_theawakening | qwen35-9b-small6 | local-lmstudio | lmstudio | 4096 | base | 415 | 47.2% | exploratory | ok | True | 100765.6s |
| pdnc_theawakening | qwen38-q3kxl | local-lmstudio | lmstudio | 12288 | base | 102 | 100.0% | historical_only | ok | False | 16473.7s |
| pdnc_theawakening | qwen38-rightsclean-michel2 | local-lmstudio | lmstudio | 32768 | base | 290 | 91.7% | exploratory | ok | True | 27420.0s |
| pdnc_theawakening | qwen38-rightsclean-michel2 | local-lmstudio | lmstudio | 32768 | lora | 290 | 92.8% | exploratory | ok | True | 27420.0s |
| pdnc_thegambler | a3b-iq1m | local-lmstudio | lmstudio | 12288 | base | 70 | 97.1% | historical_only | ok | False | 6635.6s |
| pdnc_thegambler | a3b-iq2xxs | local-lmstudio | lmstudio | 12288 | base | 70 | 98.6% | historical_only | ok | False | 6787.4s |
| pdnc_thegambler | deepseek-v4-pro | local-lmstudio | lmstudio | 131072 | base | 70 | 100.0% | historical_only | ok | False | 1396.4s |
| pdnc_thegambler | qwen3-8b | local-lmstudio | lmstudio | 32768 | base | 70 | 80.0% | historical_only | ok | False | 6259.3s |
| pdnc_thegambler | qwen35-9b-q4km | local-lmstudio | lmstudio | 12288 | base | 70 | 90.0% | historical_only | ok | False | 7830.3s |
| pdnc_thegambler | qwen38-q3kxl | local-lmstudio | lmstudio | 12288 | base | 70 | 100.0% | historical_only | ok | False | 16473.7s |
| pdnc_theinvisibleman | a3b-iq1m | local-lmstudio | lmstudio | 12288 | base | 64 | 92.2% | historical_only | ok | False | 6635.6s |
| pdnc_theinvisibleman | a3b-iq2xxs | local-lmstudio | lmstudio | 12288 | base | 64 | 98.4% | historical_only | ok | False | 6787.4s |
| pdnc_theinvisibleman | deepseek-v4-pro | local-lmstudio | lmstudio | 131072 | base | 64 | 100.0% | historical_only | ok | False | 1396.4s |
| pdnc_theinvisibleman | qwen3-8b | local-lmstudio | lmstudio | 32768 | base | 64 | 93.8% | historical_only | ok | False | 6259.3s |
| pdnc_theinvisibleman | qwen35-9b-q4km | local-lmstudio | lmstudio | 12288 | base | 64 | 79.7% | historical_only | ok | False | 7830.3s |
| pdnc_theinvisibleman | qwen38-q3kxl | local-lmstudio | lmstudio | 12288 | base | 64 | 100.0% | historical_only | ok | False | 16473.7s |
| pdnc_themanwhowasthursday | a3b-iq1m | local-lmstudio | lmstudio | 12288 | base | 38 | 89.5% | historical_only | ok | False | 6635.6s |
| pdnc_themanwhowasthursday | a3b-iq2xxs | local-lmstudio | lmstudio | 12288 | base | 38 | 97.4% | historical_only | ok | False | 6787.4s |
| pdnc_themanwhowasthursday | deepseek-v4-pro | local-lmstudio | lmstudio | 131072 | base | 38 | 100.0% | historical_only | ok | False | 1396.4s |
| pdnc_themanwhowasthursday | qwen3-8b | local-lmstudio | lmstudio | 32768 | base | 38 | 76.3% | historical_only | ok | False | 6259.3s |
| pdnc_themanwhowasthursday | qwen35-9b-q4km | local-lmstudio | lmstudio | 12288 | base | 38 | 86.8% | historical_only | ok | False | 7830.3s |
| pdnc_themanwhowasthursday | qwen38-q3kxl | local-lmstudio | lmstudio | 12288 | base | 38 | 100.0% | historical_only | ok | False | 16473.7s |
| pdnc_themysteriousaffairatstyles | a3b-iq1m | local-lmstudio | lmstudio | 12288 | base | 103 | 89.3% | historical_only | ok | False | 6635.6s |
| pdnc_themysteriousaffairatstyles | a3b-iq2xxs | local-lmstudio | lmstudio | 12288 | base | 103 | 80.6% | historical_only | ok | False | 6787.4s |
| pdnc_themysteriousaffairatstyles | deepseek-v4-pro | local-lmstudio | lmstudio | 131072 | base | 103 | 96.1% | historical_only | ok | False | 1396.4s |
| pdnc_themysteriousaffairatstyles | qwen3-8b | local-lmstudio | lmstudio | 32768 | base | 103 | 79.6% | historical_only | ok | False | 6259.3s |
| pdnc_themysteriousaffairatstyles | qwen35-9b-q4km | local-lmstudio | lmstudio | 12288 | base | 103 | 79.6% | historical_only | ok | False | 7830.3s |
| pdnc_themysteriousaffairatstyles | qwen38-q3kxl | local-lmstudio | lmstudio | 12288 | base | 103 | 97.1% | historical_only | ok | False | 16473.7s |
| pdnc_thepictureofdoriangray | a3b-iq1m | local-lmstudio | lmstudio | 12288 | base | 126 | 96.8% | historical_only | ok | False | 6635.6s |
| pdnc_thepictureofdoriangray | a3b-iq2xxs | local-lmstudio | lmstudio | 12288 | base | 126 | 99.2% | historical_only | ok | False | 6787.4s |
| pdnc_thepictureofdoriangray | deepseek-v4-pro | local-lmstudio | lmstudio | 131072 | base | 126 | 97.6% | historical_only | ok | False | 1396.4s |
| pdnc_thepictureofdoriangray | qwen3-8b | local-lmstudio | lmstudio | 32768 | base | 126 | 81.0% | historical_only | ok | False | 6259.3s |
| pdnc_thepictureofdoriangray | qwen35-9b-q4km | local-lmstudio | lmstudio | 12288 | base | 126 | 69.8% | historical_only | ok | False | 7830.3s |
| pdnc_thepictureofdoriangray | qwen38-q3kxl | local-lmstudio | lmstudio | 12288 | base | 126 | 98.4% | historical_only | ok | False | 16473.7s |
| pdnc_thesignofthefour | a3b-iq1m | local-lmstudio | lmstudio | 12288 | base | 85 | 83.5% | historical_only | ok | False | 6635.6s |
| pdnc_thesignofthefour | a3b-iq2xxs | local-lmstudio | lmstudio | 12288 | base | 85 | 84.7% | historical_only | ok | False | 6787.4s |
| pdnc_thesignofthefour | deepseek-v4-pro | local-lmstudio | lmstudio | 131072 | base | 85 | 90.6% | historical_only | ok | False | 1396.4s |
| pdnc_thesignofthefour | followup | local-lmstudio | lmstudio | 32768 | base | 76 | 76.3% | exploratory | ok | False | 6735.5s |
| pdnc_thesignofthefour | followup | local-lmstudio | lmstudio | 32768 | base | 76 | 76.3% | exploratory | ok | False | 3551.8s |
| pdnc_thesignofthefour | followup | local-lmstudio | lmstudio | 32768 | base | 76 | 76.3% | exploratory | ok | False | 3521.7s |
| pdnc_thesignofthefour | followup | local-lmstudio | lmstudio | 32768 | base | 284 | 62.3% | exploratory | ok | False | 16284.8s |
| pdnc_thesignofthefour | followup | local-lmstudio | lmstudio | 32768 | base | 284 | 91.9% | exploratory | ok | False | 20629.2s |
| pdnc_thesignofthefour | followup | local-lmstudio | lmstudio | 32768 | lora | 76 | 94.7% | exploratory | ok | False | 6735.5s |
| pdnc_thesignofthefour | followup | local-lmstudio | lmstudio | 32768 | lora | 76 | 86.8% | exploratory | ok | False | 3551.8s |
| pdnc_thesignofthefour | followup | local-lmstudio | lmstudio | 32768 | lora | 76 | 73.7% | exploratory | ok | False | 3521.7s |
| pdnc_thesignofthefour | followup | local-lmstudio | lmstudio | 32768 | lora | 284 | 69.4% | exploratory | ok | False | 16284.8s |
| pdnc_thesignofthefour | followup | local-lmstudio | lmstudio | 32768 | lora | 284 | 92.6% | exploratory | ok | False | 20629.2s |
| pdnc_thesignofthefour | gemma4-e2b-w25-q4km | local-lmstudio | lmstudio | 32768 | base | 284 | 33.8% | exploratory | ok | True | 10719.3s |
| pdnc_thesignofthefour | gemma4-e2b-w25-q4km | local-lmstudio | lmstudio | 32768 | lora | 284 | 42.6% | exploratory | ok | True | 10719.3s |
| pdnc_thesignofthefour | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 284 | 0.0% | exploratory | ok | True | 25722.8s |
| pdnc_thesignofthefour | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 284 | 85.2% | exploratory | ok | True | 20725.3s |
| pdnc_thesignofthefour | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 284 | 83.8% | exploratory | ok | True | 14140.2s |
| pdnc_thesignofthefour | muse-glimmer-30b-q4 | local-lmstudio | lmstudio | 32768 | base | 284 | 94.7% | exploratory | ok | True | 12940.3s |
| pdnc_thesignofthefour | muse-iq3xxs-gen3 | local-lmstudio | lmstudio | 32768 | base | 284 | 96.1% | exploratory | ok | True | 16400.3s |
| pdnc_thesignofthefour | muse-iq3xxs-gen3 | local-lmstudio | lmstudio | 32768 | lora | 284 | 93.3% | exploratory | ok | True | 16400.3s |
| pdnc_thesignofthefour | muse-q4-rerun | local-lmstudio | lmstudio | 32768 | base | 121 | 81.0% | exploratory | ok | False | 9728.4s |
| pdnc_thesignofthefour | muse-q4-rerun | local-lmstudio | lmstudio | 32768 | lora | 121 | 8.3% | exploratory | ok | False | 9728.4s |
| pdnc_thesignofthefour | muse-window25b-iq3xxs | local-lmstudio | lmstudio | 32768 | base | 284 | 94.4% | exploratory | ok | True | 18242.7s |
| pdnc_thesignofthefour | muse-window25b-iq3xxs | local-lmstudio | lmstudio | 32768 | lora | 284 | 91.2% | exploratory | ok | True | 18242.7s |
| pdnc_thesignofthefour | muse-window25b-q4km | local-lmstudio | lmstudio | 32768 | base | 284 | 94.4% | exploratory | ok | True | 46982.2s |
| pdnc_thesignofthefour | muse-window25b-q4km | local-lmstudio | lmstudio | 32768 | lora | 284 | 92.6% | exploratory | ok | True | 46982.2s |
| pdnc_thesignofthefour | nemotron-3-ultra-550b-a55b | local-lmstudio | lmstudio | 262144 | base | 353 | 85.3% | exploratory | ok | False | 600.0s |
| pdnc_thesignofthefour | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 284 | 91.9% | exploratory | ok | False | 3368.2s |
| pdnc_thesignofthefour | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 284 | 82.7% | exploratory | ok | False | 14244.5s |
| pdnc_thesignofthefour | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 284 | 84.5% | exploratory | ok | False | 12732.0s |
| pdnc_thesignofthefour | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 284 | 83.1% | exploratory | ok | False | 12748.7s |
| pdnc_thesignofthefour | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 284 | 94.4% | exploratory | ok | False | 29403.1s |
| pdnc_thesignofthefour | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 284 | 87.7% | exploratory | ok | True | 11894.8s |
| pdnc_thesignofthefour | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 284 | 87.0% | exploratory | ok | False | 31964.4s |
| pdnc_thesignofthefour | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 284 | 80.3% | exploratory | ok | False | 3368.2s |
| pdnc_thesignofthefour | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 284 | 73.9% | exploratory | ok | False | 14244.5s |
| pdnc_thesignofthefour | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 284 | 82.4% | exploratory | ok | False | 12732.0s |
| pdnc_thesignofthefour | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 284 | 81.7% | exploratory | ok | False | 12748.7s |
| pdnc_thesignofthefour | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 284 | 97.2% | exploratory | ok | False | 29403.1s |
| pdnc_thesignofthefour | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 284 | 98.9% | exploratory | ok | True | 11894.8s |
| pdnc_thesignofthefour | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 284 | 94.4% | exploratory | ok | False | 31964.4s |
| pdnc_thesignofthefour | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 284 | 60.6% | exploratory | ok | True | 20929.1s |
| pdnc_thesignofthefour | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 284 | 79.9% | exploratory | ok | True | 21169.7s |
| pdnc_thesignofthefour | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 284 | 69.4% | exploratory | ok | True | 20929.1s |
| pdnc_thesignofthefour | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 284 | 82.0% | exploratory | ok | True | 21169.7s |
| pdnc_thesignofthefour | qwen3-8b | local-lmstudio | lmstudio | 32768 | base | 85 | 72.9% | historical_only | ok | False | 6259.3s |
| pdnc_thesignofthefour | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 284 | 54.2% | exploratory | ok | True | 15086.3s |
| pdnc_thesignofthefour | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 284 | 72.5% | exploratory | ok | True | 15086.3s |
| pdnc_thesignofthefour | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 284 | 60.2% | exploratory | ok | True | 16937.4s |
| pdnc_thesignofthefour | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 284 | 67.6% | exploratory | ok | True | 16937.4s |
| pdnc_thesignofthefour | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 284 | 68.7% | exploratory | ok | True | 18596.5s |
| pdnc_thesignofthefour | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 284 | 83.8% | exploratory | ok | True | 18596.5s |
| pdnc_thesignofthefour | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 284 | 66.2% | exploratory | ok | True | 20067.2s |
| pdnc_thesignofthefour | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 284 | 84.5% | exploratory | ok | True | 20067.2s |
| pdnc_thesignofthefour | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 284 | 65.8% | exploratory | ok | True | 18462.7s |
| pdnc_thesignofthefour | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 284 | 60.2% | exploratory | ok | True | 15152.5s |
| pdnc_thesignofthefour | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 284 | 74.6% | exploratory | ok | True | 18462.7s |
| pdnc_thesignofthefour | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 284 | 69.0% | exploratory | ok | True | 15152.5s |
| pdnc_thesignofthefour | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 284 | 65.8% | exploratory | ok | True | 18075.0s |
| pdnc_thesignofthefour | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 284 | 60.2% | exploratory | ok | True | 15365.9s |
| pdnc_thesignofthefour | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 284 | 76.1% | exploratory | ok | True | 18075.0s |
| pdnc_thesignofthefour | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 284 | 76.1% | exploratory | ok | True | 15365.9s |
| pdnc_thesignofthefour | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 284 | 59.5% | exploratory | ok | True | 13546.7s |
| pdnc_thesignofthefour | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 284 | 82.0% | exploratory | ok | True | 13546.7s |
| pdnc_thesignofthefour | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 284 | 59.5% | exploratory | ok | True | 13447.2s |
| pdnc_thesignofthefour | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 284 | 86.3% | exploratory | ok | True | 13447.2s |
| pdnc_thesignofthefour | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 284 | 65.8% | exploratory | ok | True | 20476.2s |
| pdnc_thesignofthefour | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 284 | 84.2% | exploratory | ok | True | 20476.2s |
| pdnc_thesignofthefour | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 284 | 78.9% | exploratory | ok | True | 17907.4s |
| pdnc_thesignofthefour | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 284 | 75.4% | exploratory | ok | True | 17433.7s |
| pdnc_thesignofthefour | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 284 | 82.7% | exploratory | ok | True | 23771.8s |
| pdnc_thesignofthefour | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 284 | 84.2% | exploratory | ok | True | 16506.1s |
| pdnc_thesignofthefour | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 284 | 84.5% | exploratory | ok | True | 19422.4s |
| pdnc_thesignofthefour | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 284 | 82.7% | exploratory | ok | True | 18842.9s |
| pdnc_thesignofthefour | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 284 | 76.8% | exploratory | ok | True | 11215.0s |
| pdnc_thesignofthefour | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 284 | 81.7% | exploratory | ok | True | 18806.6s |
| pdnc_thesignofthefour | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 284 | 82.0% | exploratory | ok | True | 23199.7s |
| pdnc_thesignofthefour | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 284 | 84.5% | exploratory | ok | True | 15210.3s |
| pdnc_thesignofthefour | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | lora | 284 | 82.4% | exploratory | ok | True | 15210.3s |
| pdnc_thesignofthefour | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 284 | 0.0% | exploratory | ok | True | 44060.3s |
| pdnc_thesignofthefour | qwen35-9b-q4km | local-lmstudio | lmstudio | 12288 | base | 85 | 77.6% | historical_only | ok | False | 7830.3s |
| pdnc_thesignofthefour | qwen35-9b-small6 | local-lmstudio | lmstudio | 4096 | base | 353 | 44.8% | exploratory | ok | True | 100765.6s |
| pdnc_thesignofthefour | qwen38-q3kxl | local-lmstudio | lmstudio | 12288 | base | 85 | 85.9% | historical_only | ok | False | 16473.7s |
| pdnc_thesignofthefour | qwen38-rightsclean-michel2 | local-lmstudio | lmstudio | 32768 | base | 284 | 91.9% | exploratory | ok | True | 27420.0s |
| pdnc_thesignofthefour | qwen38-rightsclean-michel2 | local-lmstudio | lmstudio | 32768 | lora | 284 | 92.6% | exploratory | ok | True | 27420.0s |
| pdnc_thesportofthegods | a3b-iq1m | local-lmstudio | lmstudio | 12288 | base | 96 | 87.5% | historical_only | ok | False | 6635.6s |
| pdnc_thesportofthegods | a3b-iq2xxs | local-lmstudio | lmstudio | 12288 | base | 96 | 94.8% | historical_only | ok | False | 6787.4s |
| pdnc_thesportofthegods | deepseek-v4-pro | local-lmstudio | lmstudio | 131072 | base | 96 | 96.9% | historical_only | ok | False | 1396.4s |
| pdnc_thesportofthegods | qwen3-8b | local-lmstudio | lmstudio | 32768 | base | 96 | 86.5% | historical_only | ok | False | 6259.3s |
| pdnc_thesportofthegods | qwen35-9b-q4km | local-lmstudio | lmstudio | 12288 | base | 96 | 81.2% | historical_only | ok | False | 7830.3s |
| pdnc_thesportofthegods | qwen38-q3kxl | local-lmstudio | lmstudio | 12288 | base | 96 | 94.8% | historical_only | ok | False | 16473.7s |
| pdnc_thesunalsorises | a3b-iq1m | local-lmstudio | lmstudio | 12288 | base | 108 | 75.9% | historical_only | ok | False | 6635.6s |
| pdnc_thesunalsorises | a3b-iq2xxs | local-lmstudio | lmstudio | 12288 | base | 108 | 73.1% | historical_only | ok | False | 6787.4s |
| pdnc_thesunalsorises | deepseek-v4-pro | local-lmstudio | lmstudio | 131072 | base | 1759 | 87.0% | exploratory | ok | True | 540.8s |
| pdnc_thesunalsorises | deepseek-v4-pro | local-lmstudio | lmstudio | 131072 | base | 1759 | 92.1% | exploratory | ok | True | 488.4s |
| pdnc_thesunalsorises | deepseek-v4-pro | local-lmstudio | lmstudio | 131072 | base | 108 | 89.8% | historical_only | ok | False | 1396.4s |
| pdnc_thesunalsorises | gemma4-e2b-w25-q4km | local-lmstudio | lmstudio | 32768 | base | 345 | 29.9% | exploratory | ok | True | 10719.3s |
| pdnc_thesunalsorises | gemma4-e2b-w25-q4km | local-lmstudio | lmstudio | 32768 | lora | 345 | 42.0% | exploratory | ok | True | 10719.3s |
| pdnc_thesunalsorises | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 345 | 8.4% | exploratory | ok | True | 25722.8s |
| pdnc_thesunalsorises | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 345 | 83.2% | exploratory | ok | True | 20725.3s |
| pdnc_thesunalsorises | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 345 | 90.4% | exploratory | ok | True | 14140.2s |
| pdnc_thesunalsorises | muse-glimmer-30b-q4 | local-lmstudio | lmstudio | 32768 | base | 345 | 93.0% | exploratory | ok | True | 12940.3s |
| pdnc_thesunalsorises | muse-iq3xxs-gen3 | local-lmstudio | lmstudio | 32768 | base | 345 | 87.2% | exploratory | ok | True | 16400.3s |
| pdnc_thesunalsorises | muse-iq3xxs-gen3 | local-lmstudio | lmstudio | 32768 | lora | 345 | 76.8% | exploratory | ok | True | 16400.3s |
| pdnc_thesunalsorises | muse-q4-rerun | local-lmstudio | lmstudio | 32768 | base | 118 | 91.5% | exploratory | ok | False | 9728.4s |
| pdnc_thesunalsorises | muse-q4-rerun | local-lmstudio | lmstudio | 32768 | lora | 118 | 11.9% | exploratory | ok | False | 9728.4s |
| pdnc_thesunalsorises | muse-window25b-iq3xxs | local-lmstudio | lmstudio | 32768 | base | 345 | 86.1% | exploratory | ok | True | 18242.7s |
| pdnc_thesunalsorises | muse-window25b-iq3xxs | local-lmstudio | lmstudio | 32768 | lora | 345 | 84.9% | exploratory | ok | True | 18242.7s |
| pdnc_thesunalsorises | muse-window25b-q4km | local-lmstudio | lmstudio | 32768 | base | 345 | 93.0% | exploratory | ok | True | 46982.2s |
| pdnc_thesunalsorises | muse-window25b-q4km | local-lmstudio | lmstudio | 32768 | lora | 345 | 83.8% | exploratory | ok | True | 46982.2s |
| pdnc_thesunalsorises | nemotron-3-ultra-550b-a55b | local-lmstudio | lmstudio | 262144 | base | 1759 | 87.3% | exploratory | ok | False | 4333.5s |
| pdnc_thesunalsorises | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 345 | 75.9% | exploratory | ok | False | 3368.2s |
| pdnc_thesunalsorises | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 345 | 84.3% | exploratory | ok | False | 14244.5s |
| pdnc_thesunalsorises | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 345 | 87.0% | exploratory | ok | False | 12732.0s |
| pdnc_thesunalsorises | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 345 | 83.5% | exploratory | ok | False | 12748.7s |
| pdnc_thesunalsorises | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 345 | 87.5% | exploratory | ok | False | 29403.1s |
| pdnc_thesunalsorises | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 345 | 83.8% | exploratory | ok | True | 11894.8s |
| pdnc_thesunalsorises | pdnc9 | local-lmstudio | lmstudio | 32768 | base | 345 | 93.3% | exploratory | ok | False | 31964.4s |
| pdnc_thesunalsorises | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 345 | 62.6% | exploratory | ok | False | 3368.2s |
| pdnc_thesunalsorises | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 345 | 85.5% | exploratory | ok | False | 14244.5s |
| pdnc_thesunalsorises | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 345 | 84.6% | exploratory | ok | False | 12732.0s |
| pdnc_thesunalsorises | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 345 | 50.7% | exploratory | ok | False | 12748.7s |
| pdnc_thesunalsorises | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 345 | 87.0% | exploratory | ok | False | 29403.1s |
| pdnc_thesunalsorises | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 345 | 87.2% | exploratory | ok | True | 11894.8s |
| pdnc_thesunalsorises | pdnc9 | local-lmstudio | lmstudio | 32768 | lora | 345 | 90.4% | exploratory | ok | False | 31964.4s |
| pdnc_thesunalsorises | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 345 | 50.4% | exploratory | ok | True | 20929.1s |
| pdnc_thesunalsorises | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 345 | 70.7% | exploratory | ok | True | 21169.7s |
| pdnc_thesunalsorises | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 345 | 55.7% | exploratory | ok | True | 20929.1s |
| pdnc_thesunalsorises | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 345 | 76.8% | exploratory | ok | True | 21169.7s |
| pdnc_thesunalsorises | qwen3-8b | local-lmstudio | lmstudio | 32768 | base | 108 | 63.9% | historical_only | ok | False | 6259.3s |
| pdnc_thesunalsorises | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 345 | 48.1% | exploratory | ok | True | 15086.3s |
| pdnc_thesunalsorises | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 345 | 63.2% | exploratory | ok | True | 15086.3s |
| pdnc_thesunalsorises | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 345 | 50.1% | exploratory | ok | True | 16937.4s |
| pdnc_thesunalsorises | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 345 | 55.4% | exploratory | ok | True | 16937.4s |
| pdnc_thesunalsorises | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 345 | 58.8% | exploratory | ok | True | 18596.5s |
| pdnc_thesunalsorises | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 345 | 75.7% | exploratory | ok | True | 18596.5s |
| pdnc_thesunalsorises | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 345 | 53.0% | exploratory | ok | True | 20067.2s |
| pdnc_thesunalsorises | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 345 | 68.4% | exploratory | ok | True | 20067.2s |
| pdnc_thesunalsorises | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 345 | 51.6% | exploratory | ok | True | 18462.7s |
| pdnc_thesunalsorises | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 345 | 48.1% | exploratory | ok | True | 15152.5s |
| pdnc_thesunalsorises | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 345 | 69.3% | exploratory | ok | True | 18462.7s |
| pdnc_thesunalsorises | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 345 | 67.8% | exploratory | ok | True | 15152.5s |
| pdnc_thesunalsorises | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 345 | 51.6% | exploratory | ok | True | 18075.0s |
| pdnc_thesunalsorises | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 345 | 48.1% | exploratory | ok | True | 15365.9s |
| pdnc_thesunalsorises | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 345 | 70.1% | exploratory | ok | True | 18075.0s |
| pdnc_thesunalsorises | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 345 | 68.4% | exploratory | ok | True | 15365.9s |
| pdnc_thesunalsorises | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 345 | 51.6% | exploratory | ok | True | 13546.7s |
| pdnc_thesunalsorises | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 345 | 68.4% | exploratory | ok | True | 13546.7s |
| pdnc_thesunalsorises | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 345 | 57.1% | exploratory | ok | True | 13447.2s |
| pdnc_thesunalsorises | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 345 | 63.2% | exploratory | ok | True | 13447.2s |
| pdnc_thesunalsorises | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | base | 345 | 51.6% | exploratory | ok | True | 20476.2s |
| pdnc_thesunalsorises | qwen3-8b-window25-michel2v | local-lmstudio | lmstudio | 32768 | lora | 345 | 59.4% | exploratory | ok | True | 20476.2s |
| pdnc_thesunalsorises | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 345 | 79.4% | exploratory | ok | True | 17907.4s |
| pdnc_thesunalsorises | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 345 | 57.4% | exploratory | ok | True | 17433.7s |
| pdnc_thesunalsorises | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 345 | 66.4% | exploratory | ok | True | 23771.8s |
| pdnc_thesunalsorises | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 345 | 74.2% | exploratory | ok | True | 16506.1s |
| pdnc_thesunalsorises | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 345 | 80.6% | exploratory | ok | True | 19422.4s |
| pdnc_thesunalsorises | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 345 | 73.6% | exploratory | ok | True | 18842.9s |
| pdnc_thesunalsorises | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 345 | 66.4% | exploratory | ok | True | 11215.0s |
| pdnc_thesunalsorises | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 345 | 78.3% | exploratory | ok | True | 18806.6s |
| pdnc_thesunalsorises | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 16384 | base | 345 | 81.2% | exploratory | ok | True | 23199.7s |
| pdnc_thesunalsorises | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 345 | 87.0% | exploratory | ok | True | 15210.3s |
| pdnc_thesunalsorises | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 345 | 71.6% | exploratory | ok | True | 1165.2s |
| pdnc_thesunalsorises | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 345 | 82.3% | exploratory | ok | True | 3516.6s |
| pdnc_thesunalsorises | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 345 | 80.3% | exploratory | ok | True | 3525.0s |
| pdnc_thesunalsorises | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 345 | 80.9% | exploratory | ok | True | 3755.0s |
| pdnc_thesunalsorises | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 345 | 83.5% | exploratory | ok | True | 3705.3s |
| pdnc_thesunalsorises | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | lora | 345 | 84.6% | exploratory | ok | True | 15210.3s |
| pdnc_thesunalsorises | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | lora | 345 | 67.0% | exploratory | ok | True | 1165.2s |
| pdnc_thesunalsorises | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | lora | 345 | 84.1% | exploratory | ok | True | 3516.6s |
| pdnc_thesunalsorises | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | lora | 345 | 80.6% | exploratory | ok | True | 3525.0s |
| pdnc_thesunalsorises | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | lora | 345 | 72.8% | exploratory | ok | True | 3755.0s |
| pdnc_thesunalsorises | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | lora | 345 | 81.4% | exploratory | ok | True | 3705.3s |
| pdnc_thesunalsorises | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 345 | 82.3% | exploratory | ok | True | 6000.6s |
| pdnc_thesunalsorises | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 345 | 26.1% | exploratory | ok | True | 44060.3s |
| pdnc_thesunalsorises | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 345 | 87.5% | exploratory | ok | True | 5943.7s |
| pdnc_thesunalsorises | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 345 | 83.8% | exploratory | ok | True | 2788.1s |
| pdnc_thesunalsorises | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 345 | 93.3% | exploratory | ok | True | 7247.4s |
| pdnc_thesunalsorises | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 345 | 81.2% | exploratory | ok | True | 6000.6s |
| pdnc_thesunalsorises | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 345 | 87.0% | exploratory | ok | True | 5943.7s |
| pdnc_thesunalsorises | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 345 | 87.2% | exploratory | ok | True | 2788.1s |
| pdnc_thesunalsorises | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 345 | 90.4% | exploratory | ok | True | 7247.4s |
| pdnc_thesunalsorises | qwen35-9b-q4km | local-lmstudio | lmstudio | 12288 | base | 108 | 55.6% | historical_only | ok | False | 7830.3s |
| pdnc_thesunalsorises | qwen35-9b-small6 | local-lmstudio | lmstudio | 4096 | base | 1759 | 21.3% | exploratory | ok | True | 100765.6s |
| pdnc_thesunalsorises | qwen38-q3kxl | local-lmstudio | lmstudio | 12288 | base | 108 | 86.1% | historical_only | ok | False | 16473.7s |
| pdnc_thesunalsorises | qwen38-rightsclean-michel2 | local-lmstudio | lmstudio | 32768 | base | 345 | 82.3% | exploratory | ok | True | 27420.0s |
| pdnc_thesunalsorises | qwen38-rightsclean-michel2 | local-lmstudio | lmstudio | 32768 | lora | 345 | 81.7% | exploratory | ok | True | 27420.0s |
| pdnc_whereangelsfeartotread | a3b-iq1m | local-lmstudio | lmstudio | 12288 | base | 118 | 89.8% | historical_only | ok | False | 6635.6s |
| pdnc_whereangelsfeartotread | a3b-iq2xxs | local-lmstudio | lmstudio | 12288 | base | 118 | 92.4% | historical_only | ok | False | 6787.4s |
| pdnc_whereangelsfeartotread | deepseek-v4-pro | local-lmstudio | lmstudio | 131072 | base | 118 | 98.3% | historical_only | ok | False | 1396.4s |
| pdnc_whereangelsfeartotread | qwen3-8b | local-lmstudio | lmstudio | 32768 | base | 118 | 77.1% | historical_only | ok | False | 6259.3s |
| pdnc_whereangelsfeartotread | qwen35-9b-q4km | local-lmstudio | lmstudio | 12288 | base | 118 | 79.7% | historical_only | ok | False | 7830.3s |
| pdnc_whereangelsfeartotread | qwen38-q3kxl | local-lmstudio | lmstudio | 12288 | base | 118 | 84.7% | historical_only | ok | False | 16473.7s |
| pdnc_winniethepooh | a3b-iq1m | local-lmstudio | lmstudio | 12288 | base | 78 | 75.6% | historical_only | ok | False | 6635.6s |
| pdnc_winniethepooh | a3b-iq2xxs | local-lmstudio | lmstudio | 12288 | base | 78 | 82.1% | historical_only | ok | False | 6787.4s |
| pdnc_winniethepooh | deepseek-v4-pro | local-lmstudio | lmstudio | 131072 | base | 78 | 96.2% | historical_only | ok | False | 1396.4s |
| pdnc_winniethepooh | qwen3-8b | local-lmstudio | lmstudio | 32768 | base | 78 | 51.3% | historical_only | ok | False | 6259.3s |
| pdnc_winniethepooh | qwen35-9b-q4km | local-lmstudio | lmstudio | 12288 | base | 78 | 67.9% | historical_only | ok | False | 7830.3s |
| pdnc_winniethepooh | qwen38-q3kxl | local-lmstudio | lmstudio | 12288 | base | 78 | 84.6% | historical_only | ok | False | 16473.7s |

## pdnc_context_evidence

| book | model | env | backend | ctx | arm | n | acc | evidence | valid | dirty | elapsed |
|---|---|---|---|---:|---|---:|---:|---|---|---|---:|
| AnneOfGreenGables | qwen3-14b | local-lmstudio | lmstudio | 32768 | baseline | 120 | 58.3% | supported_measurement | ok | False | 767.9s |
| AnneOfGreenGables | qwen3-14b | local-lmstudio | lmstudio | 32768 | evidence | 120 | 60.0% | supported_measurement | ok | False | 767.9s |
| MansfieldPark | qwen3-14b | local-lmstudio | lmstudio | 32768 | baseline | 120 | 62.5% | supported_measurement | ok | False | 767.9s |
| MansfieldPark | qwen3-14b | local-lmstudio | lmstudio | 32768 | evidence | 120 | 64.2% | supported_measurement | ok | False | 767.9s |
| Persuasion | qwen3-14b | local-lmstudio | lmstudio | 32768 | baseline | 120 | 61.7% | supported_measurement | ok | False | 767.9s |
| Persuasion | qwen3-14b | local-lmstudio | lmstudio | 32768 | evidence | 120 | 51.7% | supported_measurement | ok | False | 767.9s |
| TheGambler | qwen3-14b | local-lmstudio | lmstudio | 32768 | baseline | 120 | 51.7% | supported_measurement | ok | False | 767.9s |
| TheGambler | qwen3-14b | local-lmstudio | lmstudio | 32768 | evidence | 120 | 51.7% | supported_measurement | ok | False | 767.9s |
| TheSunAlsoRises | qwen3-14b | local-lmstudio | lmstudio | 32768 | baseline | 120 | 54.2% | supported_measurement | ok | False | 767.9s |
| TheSunAlsoRises | qwen3-14b | local-lmstudio | lmstudio | 32768 | evidence | 120 | 65.0% | supported_measurement | ok | False | 767.9s |

## pdnc_evidence

| book | model | env | backend | ctx | arm | n | acc | evidence | valid | dirty | elapsed |
|---|---|---|---|---:|---|---:|---:|---|---|---|---:|
| AnneOfGreenGables | qwen3-14b | local-lmstudio | lmstudio | 32768 | baseline | 120 | 59.2% | supported_measurement | ok | False | 791.6s |
| AnneOfGreenGables | qwen3-14b | local-lmstudio | lmstudio | 32768 | evidence | 120 | 69.2% | supported_measurement | ok | False | 791.6s |
| MansfieldPark | qwen3-14b | local-lmstudio | lmstudio | 32768 | baseline | 120 | 62.5% | supported_measurement | ok | False | 791.6s |
| MansfieldPark | qwen3-14b | local-lmstudio | lmstudio | 32768 | evidence | 120 | 60.0% | supported_measurement | ok | False | 791.6s |
| Persuasion | qwen3-14b | local-lmstudio | lmstudio | 32768 | baseline | 120 | 60.0% | supported_measurement | ok | False | 791.6s |
| Persuasion | qwen3-14b | local-lmstudio | lmstudio | 32768 | evidence | 120 | 53.3% | supported_measurement | ok | False | 791.6s |
| TheGambler | qwen3-14b | local-lmstudio | lmstudio | 32768 | baseline | 120 | 50.0% | supported_measurement | ok | False | 791.6s |
| TheGambler | qwen3-14b | local-lmstudio | lmstudio | 32768 | evidence | 120 | 51.7% | supported_measurement | ok | False | 791.6s |
| TheSunAlsoRises | qwen3-14b | local-lmstudio | lmstudio | 32768 | baseline | 120 | 60.8% | supported_measurement | ok | False | 791.6s |
| TheSunAlsoRises | qwen3-14b | local-lmstudio | lmstudio | 32768 | evidence | 120 | 63.3% | supported_measurement | ok | False | 791.6s |

## pdnc_narrator_prior

| book | model | env | backend | ctx | arm | n | acc | evidence | valid | dirty | elapsed |
|---|---|---|---|---:|---|---:|---:|---|---|---|---:|
| TheGambler | qwen3-14b | local-lmstudio | lmstudio | 32768 | baseline | 120 | 50.0% | supported_measurement | ok | False | 422.2s |
| TheGambler | qwen3-14b | local-lmstudio | lmstudio | 32768 | baseline | 120 | 51.7% | provisional | ok | True | 294.0s |
| TheGambler | qwen3-14b | local-lmstudio | lmstudio | 32768 | generic | 120 | 51.7% | provisional | ok | True | 140.0s |
| TheGambler | qwen3-14b | local-lmstudio | lmstudio | 32768 | narrator | 120 | 77.5% | supported_measurement | ok | False | 422.2s |
| TheGambler | qwen3-14b | local-lmstudio | lmstudio | 32768 | narrator | 120 | 77.5% | provisional | ok | True | 294.0s |
| TheMysteriousAffairAtStyles | qwen3-14b | local-lmstudio | lmstudio | 32768 | baseline | 120 | 80.8% | supported_measurement | ok | False | 422.2s |
| TheMysteriousAffairAtStyles | qwen3-14b | local-lmstudio | lmstudio | 32768 | narrator | 120 | 85.0% | supported_measurement | ok | False | 422.2s |
| TheSunAlsoRises | qwen3-14b | local-lmstudio | lmstudio | 32768 | baseline | 120 | 54.2% | supported_measurement | ok | False | 422.2s |
| TheSunAlsoRises | qwen3-14b | local-lmstudio | lmstudio | 32768 | baseline | 120 | 54.2% | provisional | ok | True | 294.0s |
| TheSunAlsoRises | qwen3-14b | local-lmstudio | lmstudio | 32768 | generic | 120 | 53.3% | provisional | ok | True | 140.0s |
| TheSunAlsoRises | qwen3-14b | local-lmstudio | lmstudio | 32768 | narrator | 120 | 75.8% | supported_measurement | ok | False | 422.2s |
| TheSunAlsoRises | qwen3-14b | local-lmstudio | lmstudio | 32768 | narrator | 120 | 75.8% | provisional | ok | True | 294.0s |

## pdnc_sequence

| book | model | env | backend | ctx | arm | n | acc | evidence | valid | dirty | elapsed |
|---|---|---|---|---:|---|---:|---:|---|---|---|---:|
| AnneOfGreenGables | qwen3-14b | local-lmstudio | lmstudio | 32768 | baseline | 120 | 58.3% | supported_measurement | ok | False | 741.2s |
| AnneOfGreenGables | qwen3-14b | local-lmstudio | lmstudio | 32768 | baseline | 120 | 70.0% | supported_measurement | ok | False | 823.6s |
| AnneOfGreenGables | qwen3-14b | local-lmstudio | lmstudio | 32768 | sequence | 120 | 64.2% | supported_measurement | ok | False | 741.2s |
| AnneOfGreenGables | qwen3-14b | local-lmstudio | lmstudio | 32768 | sequence | 120 | 70.0% | supported_measurement | ok | False | 823.6s |
| MansfieldPark | qwen3-14b | local-lmstudio | lmstudio | 32768 | baseline | 120 | 62.5% | supported_measurement | ok | False | 741.2s |
| MansfieldPark | qwen3-14b | local-lmstudio | lmstudio | 32768 | baseline | 120 | 62.5% | supported_measurement | ok | False | 823.6s |
| MansfieldPark | qwen3-14b | local-lmstudio | lmstudio | 32768 | sequence | 120 | 58.3% | supported_measurement | ok | False | 741.2s |
| MansfieldPark | qwen3-14b | local-lmstudio | lmstudio | 32768 | sequence | 120 | 60.0% | supported_measurement | ok | False | 823.6s |
| Persuasion | qwen3-14b | local-lmstudio | lmstudio | 32768 | baseline | 120 | 61.7% | supported_measurement | ok | False | 741.2s |
| Persuasion | qwen3-14b | local-lmstudio | lmstudio | 32768 | baseline | 120 | 55.0% | supported_measurement | ok | False | 823.6s |
| Persuasion | qwen3-14b | local-lmstudio | lmstudio | 32768 | sequence | 120 | 62.5% | supported_measurement | ok | False | 741.2s |
| Persuasion | qwen3-14b | local-lmstudio | lmstudio | 32768 | sequence | 120 | 49.2% | supported_measurement | ok | False | 823.6s |
| TheGambler | qwen3-14b | local-lmstudio | lmstudio | 32768 | baseline | 120 | 51.7% | supported_measurement | ok | False | 741.2s |
| TheGambler | qwen3-14b | local-lmstudio | lmstudio | 32768 | baseline | 120 | 49.2% | supported_measurement | ok | False | 823.6s |
| TheGambler | qwen3-14b | local-lmstudio | lmstudio | 32768 | sequence | 120 | 51.7% | supported_measurement | ok | False | 741.2s |
| TheGambler | qwen3-14b | local-lmstudio | lmstudio | 32768 | sequence | 120 | 51.7% | supported_measurement | ok | False | 823.6s |
| TheSunAlsoRises | qwen3-14b | local-lmstudio | lmstudio | 32768 | baseline | 120 | 54.2% | supported_measurement | ok | False | 741.2s |
| TheSunAlsoRises | qwen3-14b | local-lmstudio | lmstudio | 32768 | baseline | 120 | 62.5% | supported_measurement | ok | False | 823.6s |
| TheSunAlsoRises | qwen3-14b | local-lmstudio | lmstudio | 32768 | sequence | 120 | 63.3% | supported_measurement | ok | False | 741.2s |
| TheSunAlsoRises | qwen3-14b | local-lmstudio | lmstudio | 32768 | sequence | 120 | 62.5% | supported_measurement | ok | False | 823.6s |

## pdnc_targeted_sequence

| book | model | env | backend | ctx | arm | n | acc | evidence | valid | dirty | elapsed |
|---|---|---|---|---:|---|---:|---:|---|---|---|---:|
| AHandfulOfDust | qwen3-14b | local-lmstudio | lmstudio | 32768 | baseline | 120 | 77.5% | supported_measurement | ok | False | 679.2s |
| AHandfulOfDust | qwen3-14b | local-lmstudio | lmstudio | 32768 | sequence | 120 | 75.8% | supported_measurement | ok | False | 679.2s |
| AHandfulOfDust | qwen3-14b | local-lmstudio | lmstudio | 32768 | targeted_sequence | 120 | 78.3% | supported_measurement | ok | False | 679.2s |
| APassageToIndia | qwen3-14b | local-lmstudio | lmstudio | 32768 | baseline | 120 | 65.0% | supported_measurement | ok | False | 679.2s |
| APassageToIndia | qwen3-14b | local-lmstudio | lmstudio | 32768 | sequence | 120 | 61.7% | supported_measurement | ok | False | 679.2s |
| APassageToIndia | qwen3-14b | local-lmstudio | lmstudio | 32768 | targeted_sequence | 120 | 60.8% | supported_measurement | ok | False | 679.2s |
| ARoomWithAView | qwen3-14b | local-lmstudio | lmstudio | 32768 | baseline | 120 | 72.5% | supported_measurement | ok | False | 679.2s |
| ARoomWithAView | qwen3-14b | local-lmstudio | lmstudio | 32768 | sequence | 120 | 75.0% | supported_measurement | ok | False | 679.2s |
| ARoomWithAView | qwen3-14b | local-lmstudio | lmstudio | 32768 | targeted_sequence | 120 | 76.7% | supported_measurement | ok | False | 679.2s |
| AlicesAdventuresInWonderland | qwen3-14b | local-lmstudio | lmstudio | 32768 | baseline | 120 | 83.3% | supported_measurement | ok | False | 679.2s |
| AlicesAdventuresInWonderland | qwen3-14b | local-lmstudio | lmstudio | 32768 | sequence | 120 | 90.8% | supported_measurement | ok | False | 679.2s |
| AlicesAdventuresInWonderland | qwen3-14b | local-lmstudio | lmstudio | 32768 | targeted_sequence | 120 | 89.2% | supported_measurement | ok | False | 679.2s |
| DaisyMiller | qwen3-14b | local-lmstudio | lmstudio | 32768 | baseline | 120 | 69.2% | supported_measurement | ok | False | 679.2s |
| DaisyMiller | qwen3-14b | local-lmstudio | lmstudio | 32768 | sequence | 120 | 69.2% | supported_measurement | ok | False | 679.2s |
| DaisyMiller | qwen3-14b | local-lmstudio | lmstudio | 32768 | targeted_sequence | 120 | 69.2% | supported_measurement | ok | False | 679.2s |

## pipeline_repeat

| book | model | env | backend | ctx | arm | n | acc | evidence | valid | dirty | elapsed |
|---|---|---|---|---:|---|---:|---:|---|---|---|---:|
| seriesb03 | qwen3-14b | local-lmstudio | lmstudio | 16384 | run1 | 396 | 56.1% | not_audited | n/a (pipeline output, not an ExperimentRecord) |  | s |
| seriesb03 | qwen3-14b | local-lmstudio | lmstudio | 16384 | run2 | 396 | 56.1% | not_audited | n/a (pipeline output, not an ExperimentRecord) |  | s |
| seriesb03 | qwen3-14b | local-lmstudio | lmstudio | 16384 | run3 | 396 | 56.1% | not_audited | n/a (pipeline output, not an ExperimentRecord) |  | s |
| seriesb03 | qwen3-14b | local-lmstudio | lmstudio | 16384 | run4 | 396 | 56.1% | not_audited | n/a (pipeline output, not an ExperimentRecord) |  | s |
| seriesb03 | qwen3-14b | local-lmstudio | lmstudio | 16384 | run5 | 396 | 56.1% | not_audited | n/a (pipeline output, not an ExperimentRecord) |  | s |
| seriesb03 | qwen3-14b | local-lmstudio | lmstudio | 16384 | run6 | 396 | 56.1% | not_audited | n/a (pipeline output, not an ExperimentRecord) |  | s |
| seriesb03 | qwen3-14b | local-lmstudio | lmstudio | 16384 | run7 | 396 | 56.1% | not_audited | n/a (pipeline output, not an ExperimentRecord) |  | s |
| seriesb03 | qwen3-14b | local-lmstudio | lmstudio | 16384 | run8 | 396 | 56.1% | not_audited | n/a (pipeline output, not an ExperimentRecord) |  | s |

## two_stage_attribution

| book | model | env | backend | ctx | arm | n | acc | evidence | valid | dirty | elapsed |
|---|---|---|---|---:|---|---:|---:|---|---|---|---:|
| attribution_gold_pdnc_ahandfulofdust | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 409 | 56.0% | historical_only | ok | False | 891.2s |
| attribution_gold_pdnc_ahandfulofdust | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 409 | 57.0% | historical_only | ok | False | 917.3s |
| attribution_gold_pdnc_ahandfulofdust | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 409 | 56.0% | historical_only | ok | False | 876.1s |
| attribution_gold_pdnc_ahandfulofdust | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 409 | 60.4% | historical_only | ok | False | 1450.7s |
| attribution_gold_pdnc_ahandfulofdust | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 409 | 56.2% | historical_only | ok | False | 940.4s |
| attribution_gold_pdnc_emma_w3200 | qwen3-14b | local-lmstudio | lmstudio | 8192 | single | 1593 | 68.0% | historical_only | ok | False | 9216.7s |
| attribution_gold_pdnc_mansfieldpark_w3200 | qwen3-14b | local-lmstudio | lmstudio | 8192 | single | 1141 | 64.2% | historical_only | ok | False | 9216.7s |
| attribution_gold_pdnc_northangerabbey_w3200 | qwen3-14b | local-lmstudio | lmstudio | 8192 | single | 842 | 74.7% | historical_only | ok | False | 9216.7s |
| attribution_gold_pdnc_persuasion_w3200 | qwen3-14b | local-lmstudio | lmstudio | 8192 | single | 488 | 71.7% | historical_only | ok | False | 9216.7s |
| attribution_gold_pdnc_prideandprejudice | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 327 | 47.4% | historical_only | ok | False | 891.2s |
| attribution_gold_pdnc_prideandprejudice | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 327 | 47.7% | historical_only | ok | False | 917.3s |
| attribution_gold_pdnc_prideandprejudice | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 327 | 47.4% | historical_only | ok | False | 876.1s |
| attribution_gold_pdnc_prideandprejudice | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 327 | 48.3% | historical_only | ok | False | 1450.7s |
| attribution_gold_pdnc_prideandprejudice | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 327 | 46.8% | historical_only | ok | False | 940.4s |
| attribution_gold_pdnc_prideandprejudice | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 30 | 50.0% | historical_only | ok | False | 25.9s |
| attribution_gold_pdnc_prideandprejudice | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 1270 | 53.8% | historical_only | ok | False | 718.1s |
| attribution_gold_pdnc_prideandprejudice_w16000 | qwen3-14b | local-lmstudio | lmstudio | 16384 | single | 200 | 56.0% | exploratory | ok | False | 4705.7s |
| attribution_gold_pdnc_prideandprejudice_w3200 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | single | 725 | 86.8% | historical_only | ok | False | 13690.8s |
| attribution_gold_pdnc_prideandprejudice_w3200 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 1270 | 67.9% | historical_only | ok | True | 2645.3s |
| attribution_gold_pdnc_prideandprejudice_w3200 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 327 | 62.4% | historical_only | ok | False | 891.2s |
| attribution_gold_pdnc_prideandprejudice_w3200 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 327 | 62.7% | historical_only | ok | False | 917.3s |
| attribution_gold_pdnc_prideandprejudice_w3200 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 327 | 81.7% | historical_only | ok | False | 876.1s |
| attribution_gold_pdnc_prideandprejudice_w3200 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 327 | 59.9% | historical_only | ok | False | 1450.7s |
| attribution_gold_pdnc_prideandprejudice_w3200 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 327 | 63.0% | historical_only | ok | False | 940.4s |
| attribution_gold_pdnc_prideandprejudice_w3200 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 725 | 62.8% | historical_only | ok | True | 677.8s |
| attribution_gold_pdnc_prideandprejudice_w3200 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 725 | 68.1% | historical_only | ok | True | 1267.8s |
| attribution_gold_pdnc_prideandprejudice_w3200 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 725 | 66.2% | historical_only | ok | True | 1365.8s |
| attribution_gold_pdnc_prideandprejudice_w3200 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 725 | 65.8% | exploratory | ok | False | 14191.7s |
| attribution_gold_pdnc_prideandprejudice_w3200 | qwen3-14b | local-lmstudio | lmstudio | 8192 | single | 1270 | 61.6% | historical_only | ok | False | 3306.2s |
| attribution_gold_pdnc_prideandprejudice_w3200 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 1270 | 68.2% | historical_only | ok | False | 2662.3s |
| attribution_gold_pdnc_prideandprejudice_w3200 | qwen3-14b | local-lmstudio | lmstudio | 8192 | single | 1270 | 68.3% | historical_only | ok | False | 9216.7s |
| attribution_gold_pdnc_prideandprejudice_w8000 | qwen3-14b | local-lmstudio | lmstudio | 16384 | single | 200 | 63.0% | exploratory | ok | False | 1780.8s |
| attribution_gold_pdnc_senseandsensibility_w3200 | qwen3-14b | local-lmstudio | lmstudio | 8192 | single | 1085 | 70.5% | historical_only | ok | False | 9216.7s |
| attribution_gold_pdnc_theawakening | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 135 | 59.3% | historical_only | ok | False | 891.2s |
| attribution_gold_pdnc_theawakening | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 135 | 62.2% | historical_only | ok | False | 917.3s |
| attribution_gold_pdnc_theawakening | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 135 | 59.3% | historical_only | ok | False | 876.1s |
| attribution_gold_pdnc_theawakening | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 135 | 62.2% | historical_only | ok | False | 1450.7s |
| attribution_gold_pdnc_theawakening | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 135 | 60.0% | historical_only | ok | False | 940.4s |
| attribution_gold_pdnc_theawakening | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 30 | 70.0% | historical_only | ok | False | 25.9s |
| attribution_gold_pdnc_theawakening | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 584 | 60.4% | historical_only | ok | False | 718.1s |
| attribution_gold_pdnc_theawakening_w16000 | qwen3-14b | local-lmstudio | lmstudio | 16384 | single | 200 | 62.0% | exploratory | ok | False | 4705.7s |
| attribution_gold_pdnc_theawakening_w3200 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | single | 233 | 96.6% | historical_only | ok | False | 13690.8s |
| attribution_gold_pdnc_theawakening_w3200 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 584 | 71.2% | historical_only | ok | True | 2645.3s |
| attribution_gold_pdnc_theawakening_w3200 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 135 | 74.8% | historical_only | ok | False | 891.2s |
| attribution_gold_pdnc_theawakening_w3200 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 135 | 73.3% | historical_only | ok | False | 917.3s |
| attribution_gold_pdnc_theawakening_w3200 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 135 | 78.5% | historical_only | ok | False | 876.1s |
| attribution_gold_pdnc_theawakening_w3200 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 135 | 70.4% | historical_only | ok | False | 1450.7s |
| attribution_gold_pdnc_theawakening_w3200 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 135 | 69.6% | historical_only | ok | False | 940.4s |
| attribution_gold_pdnc_theawakening_w3200 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 233 | 55.4% | historical_only | ok | True | 677.8s |
| attribution_gold_pdnc_theawakening_w3200 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 233 | 62.7% | historical_only | ok | True | 1267.8s |
| attribution_gold_pdnc_theawakening_w3200 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 233 | 54.5% | historical_only | ok | True | 1365.8s |
| attribution_gold_pdnc_theawakening_w3200 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 233 | 63.9% | exploratory | ok | False | 14191.7s |
| attribution_gold_pdnc_theawakening_w3200 | qwen3-14b | local-lmstudio | lmstudio | 8192 | single | 584 | 69.2% | historical_only | ok | False | 3306.2s |
| attribution_gold_pdnc_theawakening_w3200 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 584 | 70.5% | historical_only | ok | False | 2662.3s |
| attribution_gold_pdnc_theawakening_w3200 | qwen3-14b | local-lmstudio | lmstudio | 8192 | single | 584 | 71.7% | historical_only | ok | False | 9216.7s |
| attribution_gold_pdnc_theawakening_w8000 | qwen3-14b | local-lmstudio | lmstudio | 16384 | single | 200 | 64.5% | exploratory | ok | False | 1780.8s |
| attribution_gold_pdnc_thegambler | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 89 | 42.7% | historical_only | ok | False | 891.2s |
| attribution_gold_pdnc_thegambler | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 89 | 37.1% | historical_only | ok | False | 917.3s |
| attribution_gold_pdnc_thegambler | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 89 | 42.7% | historical_only | ok | False | 876.1s |
| attribution_gold_pdnc_thegambler | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 89 | 44.9% | historical_only | ok | False | 1450.7s |
| attribution_gold_pdnc_thegambler | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 89 | 42.7% | historical_only | ok | False | 940.4s |
| attribution_gold_pdnc_themysteriousaffairatstyles | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 239 | 57.7% | historical_only | ok | False | 891.2s |
| attribution_gold_pdnc_themysteriousaffairatstyles | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 239 | 56.5% | historical_only | ok | False | 917.3s |
| attribution_gold_pdnc_themysteriousaffairatstyles | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 239 | 57.7% | historical_only | ok | False | 876.1s |
| attribution_gold_pdnc_themysteriousaffairatstyles | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 239 | 56.9% | historical_only | ok | False | 1450.7s |
| attribution_gold_pdnc_themysteriousaffairatstyles | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 239 | 56.9% | historical_only | ok | False | 940.4s |
| attribution_gold_pdnc_thesignofthefour | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 81 | 59.3% | historical_only | ok | False | 891.2s |
| attribution_gold_pdnc_thesignofthefour | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 81 | 58.0% | historical_only | ok | False | 917.3s |
| attribution_gold_pdnc_thesignofthefour | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 81 | 59.3% | historical_only | ok | False | 876.1s |
| attribution_gold_pdnc_thesignofthefour | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 81 | 51.9% | historical_only | ok | False | 1450.7s |
| attribution_gold_pdnc_thesignofthefour | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 81 | 61.7% | historical_only | ok | False | 940.4s |
| attribution_gold_pdnc_thesignofthefour | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 30 | 60.0% | historical_only | ok | False | 25.9s |
| attribution_gold_pdnc_thesignofthefour | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 640 | 50.6% | historical_only | ok | False | 718.1s |
| attribution_gold_pdnc_thesignofthefour_w16000 | qwen3-14b | local-lmstudio | lmstudio | 16384 | single | 200 | 52.5% | exploratory | ok | False | 4705.7s |
| attribution_gold_pdnc_thesignofthefour_w3200 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | single | 255 | 78.4% | historical_only | ok | False | 13690.8s |
| attribution_gold_pdnc_thesignofthefour_w3200 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 640 | 57.3% | historical_only | ok | True | 2645.3s |
| attribution_gold_pdnc_thesignofthefour_w3200 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 81 | 49.4% | historical_only | ok | False | 891.2s |
| attribution_gold_pdnc_thesignofthefour_w3200 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 81 | 58.0% | historical_only | ok | False | 917.3s |
| attribution_gold_pdnc_thesignofthefour_w3200 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 81 | 76.5% | historical_only | ok | False | 876.1s |
| attribution_gold_pdnc_thesignofthefour_w3200 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 81 | 54.3% | historical_only | ok | False | 1450.7s |
| attribution_gold_pdnc_thesignofthefour_w3200 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 81 | 59.3% | historical_only | ok | False | 940.4s |
| attribution_gold_pdnc_thesignofthefour_w3200 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 255 | 43.1% | historical_only | ok | True | 677.8s |
| attribution_gold_pdnc_thesignofthefour_w3200 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 255 | 52.2% | historical_only | ok | True | 1267.8s |
| attribution_gold_pdnc_thesignofthefour_w3200 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 255 | 43.1% | historical_only | ok | True | 1365.8s |
| attribution_gold_pdnc_thesignofthefour_w3200 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 255 | 53.7% | exploratory | ok | False | 14191.7s |
| attribution_gold_pdnc_thesignofthefour_w3200 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 200 | 42.5% | historical_only | ok | False | 212.6s |
| attribution_gold_pdnc_thesignofthefour_w3200 | qwen3-14b | local-lmstudio | lmstudio | 8192 | single | 640 | 55.6% | historical_only | ok | False | 3306.2s |
| attribution_gold_pdnc_thesignofthefour_w3200 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 640 | 56.1% | historical_only | ok | False | 2662.3s |
| attribution_gold_pdnc_thesignofthefour_w3200 | qwen3-14b | local-lmstudio | lmstudio | 8192 | single | 640 | 55.8% | historical_only | ok | False | 9216.7s |
| attribution_gold_pdnc_thesignofthefour_w8000 | qwen3-14b | local-lmstudio | lmstudio | 16384 | single | 200 | 54.0% | exploratory | ok | False | 1780.8s |
| attribution_gold_riqua_austen_emma_1 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 23 | 78.3% | supported_measurement | ok | False | 1179.0s |
| attribution_gold_riqua_austen_emma_1 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 23 | 78.3% | exploratory | ok | False | 1399.2s |
| attribution_gold_riqua_austen_emma_1 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 23 | 82.6% | exploratory | ok | False | 1455.5s |
| attribution_gold_riqua_austen_emma_1 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 23 | 78.3% | exploratory | ok | False | 1496.5s |
| attribution_gold_riqua_austen_emma_1 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 23 | 78.3% | exploratory | ok | False | 1501.2s |
| attribution_gold_riqua_austen_emma_1 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 23 | 73.9% | exploratory | ok | False | 1552.0s |
| attribution_gold_riqua_austen_emma_2 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 103 | 76.7% | supported_measurement | ok | False | 1179.0s |
| attribution_gold_riqua_austen_emma_2 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 103 | 76.7% | exploratory | ok | False | 1399.2s |
| attribution_gold_riqua_austen_emma_2 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 103 | 79.6% | exploratory | ok | False | 1455.5s |
| attribution_gold_riqua_austen_emma_2 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 103 | 76.7% | exploratory | ok | False | 1496.5s |
| attribution_gold_riqua_austen_emma_2 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 103 | 75.7% | exploratory | ok | False | 1501.2s |
| attribution_gold_riqua_austen_emma_2 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 103 | 75.7% | exploratory | ok | False | 1552.0s |
| attribution_gold_riqua_austen_emma_3 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 189 | 77.2% | supported_measurement | ok | False | 1179.0s |
| attribution_gold_riqua_austen_emma_3 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 189 | 77.2% | exploratory | ok | False | 1399.2s |
| attribution_gold_riqua_austen_emma_3 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 189 | 73.5% | exploratory | ok | False | 1455.5s |
| attribution_gold_riqua_austen_emma_3 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 189 | 77.2% | exploratory | ok | False | 1496.5s |
| attribution_gold_riqua_austen_emma_3 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 189 | 74.6% | exploratory | ok | False | 1501.2s |
| attribution_gold_riqua_austen_emma_3 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 189 | 75.1% | exploratory | ok | False | 1552.0s |
| attribution_gold_riqua_chekhov_lady | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 6 | 16.7% | supported_measurement | ok | False | 1179.0s |
| attribution_gold_riqua_chekhov_lady | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 6 | 16.7% | exploratory | ok | False | 1399.2s |
| attribution_gold_riqua_chekhov_lady | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 6 | 16.7% | exploratory | ok | False | 1455.5s |
| attribution_gold_riqua_chekhov_lady | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 6 | 16.7% | exploratory | ok | False | 1496.5s |
| attribution_gold_riqua_chekhov_lady | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 6 | 16.7% | exploratory | ok | False | 1501.2s |
| attribution_gold_riqua_chekhov_lady | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 6 | 33.3% | exploratory | ok | False | 1552.0s |
| attribution_gold_riqua_chekhov_monk | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 20 | 85.0% | supported_measurement | ok | False | 1179.0s |
| attribution_gold_riqua_chekhov_monk | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 20 | 85.0% | exploratory | ok | False | 1399.2s |
| attribution_gold_riqua_chekhov_monk | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 20 | 90.0% | exploratory | ok | False | 1455.5s |
| attribution_gold_riqua_chekhov_monk | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 20 | 85.0% | exploratory | ok | False | 1496.5s |
| attribution_gold_riqua_chekhov_monk | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 20 | 85.0% | exploratory | ok | False | 1501.2s |
| attribution_gold_riqua_chekhov_monk | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 20 | 90.0% | exploratory | ok | False | 1552.0s |
| attribution_gold_riqua_chekhov_steppe | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 200 | 70.0% | supported_measurement | ok | False | 1179.0s |
| attribution_gold_riqua_chekhov_steppe | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 252 | 69.8% | exploratory | ok | False | 1399.2s |
| attribution_gold_riqua_chekhov_steppe | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 252 | 72.2% | exploratory | ok | False | 1455.5s |
| attribution_gold_riqua_chekhov_steppe | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 252 | 69.8% | exploratory | ok | False | 1496.5s |
| attribution_gold_riqua_chekhov_steppe | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 252 | 68.7% | exploratory | ok | False | 1501.2s |
| attribution_gold_riqua_chekhov_steppe | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 252 | 71.8% | exploratory | ok | False | 1552.0s |
| attribution_gold_riqua_dickens_xmas | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 200 | 63.5% | supported_measurement | ok | False | 1179.0s |
| attribution_gold_riqua_dickens_xmas | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 320 | 61.3% | exploratory | ok | False | 1399.2s |
| attribution_gold_riqua_dickens_xmas | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 320 | 65.6% | exploratory | ok | False | 1455.5s |
| attribution_gold_riqua_dickens_xmas | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 320 | 61.3% | exploratory | ok | False | 1496.5s |
| attribution_gold_riqua_dickens_xmas | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 320 | 65.3% | exploratory | ok | False | 1501.2s |
| attribution_gold_riqua_dickens_xmas | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 320 | 65.0% | exploratory | ok | False | 1552.0s |
| attribution_gold_riqua_doyle_boscombe | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 55 | 38.2% | supported_measurement | ok | False | 1179.0s |
| attribution_gold_riqua_doyle_boscombe | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 55 | 38.2% | exploratory | ok | False | 1399.2s |
| attribution_gold_riqua_doyle_boscombe | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 55 | 49.1% | exploratory | ok | False | 1455.5s |
| attribution_gold_riqua_doyle_boscombe | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 55 | 38.2% | exploratory | ok | False | 1496.5s |
| attribution_gold_riqua_doyle_boscombe | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 55 | 45.5% | exploratory | ok | False | 1501.2s |
| attribution_gold_riqua_doyle_boscombe | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 55 | 38.2% | exploratory | ok | False | 1552.0s |
| attribution_gold_riqua_doyle_identity | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 7 | 71.4% | supported_measurement | ok | False | 1179.0s |
| attribution_gold_riqua_doyle_identity | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 7 | 71.4% | exploratory | ok | False | 1399.2s |
| attribution_gold_riqua_doyle_identity | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 7 | 71.4% | exploratory | ok | False | 1455.5s |
| attribution_gold_riqua_doyle_identity | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 7 | 71.4% | exploratory | ok | False | 1496.5s |
| attribution_gold_riqua_doyle_identity | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 7 | 71.4% | exploratory | ok | False | 1501.2s |
| attribution_gold_riqua_doyle_identity | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 7 | 71.4% | exploratory | ok | False | 1552.0s |
| attribution_gold_riqua_doyle_league | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 46 | 50.0% | supported_measurement | ok | False | 1179.0s |
| attribution_gold_riqua_doyle_league | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 46 | 50.0% | exploratory | ok | False | 1399.2s |
| attribution_gold_riqua_doyle_league | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 46 | 52.2% | exploratory | ok | False | 1455.5s |
| attribution_gold_riqua_doyle_league | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 46 | 50.0% | exploratory | ok | False | 1496.5s |
| attribution_gold_riqua_doyle_league | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 46 | 39.1% | exploratory | ok | False | 1501.2s |
| attribution_gold_riqua_doyle_league | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 46 | 47.8% | exploratory | ok | False | 1552.0s |
| attribution_gold_riqua_doyle_scandal | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 18 | 5.6% | supported_measurement | ok | False | 1179.0s |
| attribution_gold_riqua_doyle_scandal | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 18 | 5.6% | exploratory | ok | False | 1399.2s |
| attribution_gold_riqua_doyle_scandal | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 18 | 11.1% | exploratory | ok | False | 1455.5s |
| attribution_gold_riqua_doyle_scandal | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 18 | 5.6% | exploratory | ok | False | 1496.5s |
| attribution_gold_riqua_doyle_scandal | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 18 | 11.1% | exploratory | ok | False | 1501.2s |
| attribution_gold_riqua_doyle_scandal | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 18 | 16.7% | exploratory | ok | False | 1552.0s |
| attribution_gold_riqua_flaubert_bovary_1 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 95 | 65.3% | supported_measurement | ok | False | 1179.0s |
| attribution_gold_riqua_flaubert_bovary_1 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 95 | 65.3% | exploratory | ok | False | 1399.2s |
| attribution_gold_riqua_flaubert_bovary_1 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 95 | 69.5% | exploratory | ok | False | 1455.5s |
| attribution_gold_riqua_flaubert_bovary_1 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 95 | 65.3% | exploratory | ok | False | 1496.5s |
| attribution_gold_riqua_flaubert_bovary_1 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 95 | 64.2% | exploratory | ok | False | 1501.2s |
| attribution_gold_riqua_flaubert_bovary_1 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 95 | 69.5% | exploratory | ok | False | 1552.0s |
| attribution_gold_riqua_flaubert_bovary_2 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 68 | 66.2% | supported_measurement | ok | False | 1179.0s |
| attribution_gold_riqua_flaubert_bovary_2 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 68 | 66.2% | exploratory | ok | False | 1399.2s |
| attribution_gold_riqua_flaubert_bovary_2 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 68 | 75.0% | exploratory | ok | False | 1455.5s |
| attribution_gold_riqua_flaubert_bovary_2 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 68 | 66.2% | exploratory | ok | False | 1496.5s |
| attribution_gold_riqua_flaubert_bovary_2 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 68 | 66.2% | exploratory | ok | False | 1501.2s |
| attribution_gold_riqua_flaubert_bovary_2 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 68 | 73.5% | exploratory | ok | False | 1552.0s |
| attribution_gold_riqua_twain_sawyer_1 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 57 | 54.4% | supported_measurement | ok | False | 1179.0s |
| attribution_gold_riqua_twain_sawyer_1 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 57 | 54.4% | exploratory | ok | False | 1399.2s |
| attribution_gold_riqua_twain_sawyer_1 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 57 | 54.4% | exploratory | ok | False | 1455.5s |
| attribution_gold_riqua_twain_sawyer_1 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 57 | 54.4% | exploratory | ok | False | 1496.5s |
| attribution_gold_riqua_twain_sawyer_1 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 57 | 57.9% | exploratory | ok | False | 1501.2s |
| attribution_gold_riqua_twain_sawyer_1 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 57 | 63.2% | exploratory | ok | False | 1552.0s |
| attribution_gold_riqua_twain_sawyer_2 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 200 | 62.5% | supported_measurement | ok | False | 1179.0s |
| attribution_gold_riqua_twain_sawyer_2 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 278 | 60.8% | exploratory | ok | False | 1399.2s |
| attribution_gold_riqua_twain_sawyer_2 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 278 | 61.9% | exploratory | ok | False | 1455.5s |
| attribution_gold_riqua_twain_sawyer_2 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 278 | 60.8% | exploratory | ok | False | 1496.5s |
| attribution_gold_riqua_twain_sawyer_2 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 278 | 60.1% | exploratory | ok | False | 1501.2s |
| attribution_gold_riqua_twain_sawyer_2 | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 278 | 62.6% | exploratory | ok | False | 1552.0s |
| attribution_gold_wp2021_dev | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 180 | 0.0% | exploratory | ok | False | 116.7s |
| attribution_gold_wp2021_dev | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 180 | 80.6% | exploratory | ok | False | 545.2s |
| attribution_gold_wp2021_dev | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 180 | 82.8% | exploratory | ok | False | 602.0s |
| attribution_gold_wp2021_dev | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 180 | 80.6% | exploratory | ok | False | 662.2s |
| attribution_gold_wp2021_dev | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 180 | 80.6% | exploratory | ok | False | 1378.1s |
| attribution_gold_wp2021_dev | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 180 | 82.8% | exploratory | ok | False | 613.5s |
| attribution_gold_wp2021_test | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 200 | 0.0% | exploratory | ok | False | 116.7s |
| attribution_gold_wp2021_test | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 215 | 84.2% | exploratory | ok | False | 545.2s |
| attribution_gold_wp2021_test | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 215 | 90.7% | exploratory | ok | False | 602.0s |
| attribution_gold_wp2021_test | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 215 | 84.2% | exploratory | ok | False | 662.2s |
| attribution_gold_wp2021_test | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 215 | 85.6% | exploratory | ok | False | 1378.1s |
| attribution_gold_wp2021_test | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 215 | 89.3% | exploratory | ok | False | 613.5s |
| attribution_gold_wp2021_train | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 200 | 0.0% | exploratory | ok | False | 59.2s |
| attribution_gold_wp2021_train | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 1440 | 83.1% | exploratory | ok | False | 545.2s |
| attribution_gold_wp2021_train | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 1440 | 84.7% | exploratory | ok | False | 602.0s |
| attribution_gold_wp2021_train | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 1440 | 83.1% | exploratory | ok | False | 662.2s |
| attribution_gold_wp2021_train | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 1440 | 83.2% | exploratory | ok | False | 1378.1s |
| attribution_gold_wp2021_train | qwen3-14b | local-lmstudio | lmstudio | 32768 | single | 1440 | 84.2% | exploratory | ok | False | 613.5s |

## Historical counts

The source rows are private. These scores cannot be revalidated here.

| artifact | book | arm | n | correct | accuracy |
|---|---|---|---:|---:|---:|
| `batch_alignment__seriesb03__qwen__qwen3-14b__thunder-a6000-align.json` | seriesb03 | aligned | 385 | 273 | 70.9% |
| `batch_alignment__seriesb03__qwen__qwen3-14b__thunder-a6000-align.json` | seriesb03 | fixed | 385 | 275 | 71.4% |
| `batch_contiguity__seriesa16__qwen__qwen3-14b__local-rocm-contig.json` | seriesa16 | contiguous | 133 | 91 | 68.4% |
| `batch_contiguity__seriesa16__qwen__qwen3-14b__local-rocm-contig.json` | seriesa16 | scattered | 133 | 42 | 31.6% |
| `batch_contiguity__seriesb03__qwen__qwen3-14b__thunder-a6000-cuda.json` | seriesb03 | contiguous | 385 | 287 | 74.5% |
| `batch_contiguity__seriesb03__qwen__qwen3-14b__thunder-a6000-cuda.json` | seriesb03 | scattered | 385 | 223 | 57.9% |
| `batch_contiguity__seriesd3__qwen__qwen3-14b__local-rocm-contig.json` | seriesd3 | contiguous | 162 | 87 | 53.7% |
| `batch_contiguity__seriesd3__qwen__qwen3-14b__local-rocm-contig.json` | seriesd3 | scattered | 162 | 57 | 35.2% |
| `batch_contiguity__setcx18__qwen__qwen3-14b__local-rocm-contig.json` | setcx18 | contiguous | 92 | 69 | 75.0% |
| `batch_contiguity__setcx18__qwen__qwen3-14b__local-rocm-contig.json` | setcx18 | scattered | 92 | 62 | 67.4% |
| `batch_size__seriesa16__qwen__qwen3-14b__local-llamacpp-wide.json` | seriesa16 | b100 | 139 | 69 | 49.6% |
| `batch_size__seriesa16__qwen__qwen3-14b__local-llamacpp-wide.json` | seriesa16 | b25 | 139 | 72 | 51.8% |
| `batch_size__seriesa16__qwen__qwen3-14b__local-llamacpp-wide.json` | seriesa16 | b50 | 139 | 68 | 48.9% |
| `batch_size__seriesa16__qwen__qwen3-14b__local-llamacpp.json` | seriesa16 | b1 | 139 | 42 | 30.2% |
| `batch_size__seriesa16__qwen__qwen3-14b__local-llamacpp.json` | seriesa16 | b10 | 139 | 64 | 46.0% |
| `batch_size__seriesa16__qwen__qwen3-14b__local-llamacpp.json` | seriesa16 | b25 | 139 | 69 | 49.6% |
| `batch_size__seriesa16__qwen__qwen3-14b__local-llamacpp.json` | seriesa16 | b5 | 139 | 56 | 40.3% |
| `batch_size__seriesa16__qwen__qwen3-14b__thunder-a6000.json` | seriesa16 | b1 | 139 | 40 | 28.8% |
| `batch_size__seriesa16__qwen__qwen3-14b__thunder-a6000.json` | seriesa16 | b10 | 139 | 53 | 38.1% |
| `batch_size__seriesa16__qwen__qwen3-14b__thunder-a6000.json` | seriesa16 | b25 | 139 | 65 | 46.8% |
| `batch_size__seriesa16__qwen__qwen3-14b__thunder-a6000.json` | seriesa16 | b5 | 139 | 52 | 37.4% |
| `batch_size__seriesb03__llama-3.3-70b__thunder-a6000-70b.json` | seriesb03 | b1 | 400 | 242 | 60.5% |
| `batch_size__seriesb03__llama-3.3-70b__thunder-a6000-70b.json` | seriesb03 | b25 | 400 | 317 | 79.2% |
| `batch_size__seriesb03__llama-3.3-70b__thunder-a6000-70b.json` | seriesb03 | b5 | 400 | 276 | 69.0% |
| `batch_size__seriesb03__qwen__qwen3-14b__local-llamacpp-wide.json` | seriesb03 | b100 | 400 | 249 | 62.3% |
| `batch_size__seriesb03__qwen__qwen3-14b__local-llamacpp-wide.json` | seriesb03 | b25 | 400 | 239 | 59.8% |
| `batch_size__seriesb03__qwen__qwen3-14b__local-llamacpp-wide.json` | seriesb03 | b50 | 400 | 255 | 63.7% |
| `batch_size__seriesb03__qwen__qwen3-14b__local-llamacpp.json` | seriesb03 | b1 | 400 | 216 | 54.0% |
| `batch_size__seriesb03__qwen__qwen3-14b__local-llamacpp.json` | seriesb03 | b10 | 400 | 216 | 54.0% |
| `batch_size__seriesb03__qwen__qwen3-14b__local-llamacpp.json` | seriesb03 | b25 | 400 | 222 | 55.5% |
| `batch_size__seriesb03__qwen__qwen3-14b__local-llamacpp.json` | seriesb03 | b5 | 400 | 216 | 54.0% |
| `batch_size__seriesb03__qwen__qwen3-14b__thunder-a6000.json` | seriesb03 | b1 | 400 | 211 | 52.8% |
| `batch_size__seriesb03__qwen__qwen3-14b__thunder-a6000.json` | seriesb03 | b10 | 400 | 208 | 52.0% |
| `batch_size__seriesb03__qwen__qwen3-14b__thunder-a6000.json` | seriesb03 | b25 | 400 | 223 | 55.8% |
| `batch_size__seriesb03__qwen__qwen3-14b__thunder-a6000.json` | seriesb03 | b5 | 400 | 208 | 52.0% |
| `batch_size__seriesd3__qwen__qwen3-14b__local-llamacpp-rep1.json` | seriesd3 | b100 | 162 | 75 | 46.3% |
| `batch_size__seriesd3__qwen__qwen3-14b__local-llamacpp-rep1.json` | seriesd3 | b25 | 162 | 66 | 40.7% |
| `batch_size__seriesd3__qwen__qwen3-14b__local-llamacpp-rep1.json` | seriesd3 | b50 | 162 | 77 | 47.5% |
| `batch_size__seriesd3__qwen__qwen3-14b__local-llamacpp-rep2.json` | seriesd3 | b100 | 162 | 75 | 46.3% |
| `batch_size__seriesd3__qwen__qwen3-14b__local-llamacpp-rep2.json` | seriesd3 | b25 | 162 | 66 | 40.7% |
| `batch_size__seriesd3__qwen__qwen3-14b__local-llamacpp-rep2.json` | seriesd3 | b50 | 162 | 77 | 47.5% |
| `batch_size__seriesd3__qwen__qwen3-14b__local-llamacpp.json` | seriesd3 | b10 | 162 | 59 | 36.4% |
| `batch_size__seriesd3__qwen__qwen3-14b__local-llamacpp.json` | seriesd3 | b25 | 162 | 64 | 39.5% |
| `batch_size__seriesd3__qwen__qwen3-14b__local-llamacpp.json` | seriesd3 | b5 | 162 | 43 | 26.5% |
| `batch_size__seriesd3__qwen__qwen3-14b__local-llamacpp.json` | seriesd3 | b50 | 162 | 75 | 46.3% |
| `batch_size__setcx18__qwen__qwen3-14b__local-llamacpp.json` | setcx18 | b10 | 99 | 68 | 68.7% |
| `batch_size__setcx18__qwen__qwen3-14b__local-llamacpp.json` | setcx18 | b25 | 99 | 66 | 66.7% |
| `batch_size__setcx18__qwen__qwen3-14b__local-llamacpp.json` | setcx18 | b5 | 99 | 54 | 54.5% |
| `batch_size__setcx18__qwen__qwen3-14b__local-llamacpp.json` | setcx18 | b50 | 99 | 54 | 54.5% |
| `because_production__qwen__qwen3-14b.json` | seriesa16 | baseline | 139 | 69 | 49.6% |
| `because_production__qwen__qwen3-14b.json` | seriesa16 | because | 139 | 59 | 42.4% |
| `because_production__qwen__qwen3-14b.json` | seriesa16 | scaffold_thinking | 139 | 60 | 43.2% |
| `because_production__seriesa16__qwen__qwen3-14b__local.json` | seriesa16 | baseline | 139 | 69 | 49.6% |
| `because_production__seriesa16__qwen__qwen3-14b__local.json` | seriesa16 | thinking | 139 | 73 | 52.5% |
| `because_production__seriesb03__qwen__qwen3-14b__local.json` | seriesb03 | baseline | 400 | 222 | 55.5% |
| `because_production__seriesb03__qwen__qwen3-14b__local.json` | seriesb03 | thinking | 400 | 255 | 63.7% |
| `candidate_id__qwen__qwen3-14b.json` | seriesa16 | id | 147 | 52 | 35.4% |
| `candidate_id__qwen__qwen3-14b.json` | seriesa16 | name | 147 | 72 | 49.0% |
| `cascade__seriesa16__llama-3.3-70b__a6000-batchtrig.json` | seriesa16 | cascade | 136 | 87 | 64.0% |
| `cascade__seriesa16__llama-3.3-70b__a6000-batchtrig.json` | seriesa16 | cheap-w1 | 136 | 68 | 50.0% |
| `cascade__seriesa16__llama-3.3-70b__a6000-contig.json` | seriesa16 | cascade | 139 | 89 | 64.0% |
| `cascade__seriesa16__llama-3.3-70b__a6000-contig.json` | seriesa16 | cheap-w1 | 139 | 66 | 47.5% |
| `cascade__seriesa16__llama-3.3-70b__tuned-cheap-arm.json` | seriesa16 | cascade | 136 | 84 | 61.8% |
| `cascade__seriesa16__llama-3.3-70b__tuned-cheap-arm.json` | seriesa16 | cheap-w1 | 136 | 75 | 55.1% |
| `cascade__seriesa16__qwen__qwen3-32b__a6000-contig.json` | seriesa16 | cascade | 139 | 63 | 45.3% |
| `cascade__seriesa16__qwen__qwen3-32b__a6000-contig.json` | seriesa16 | cheap-w1 | 139 | 66 | 47.5% |
| `cascade__seriesb03__llama-3.3-70b__a6000-batchtrig.json` | seriesb03 | cascade | 396 | 292 | 73.7% |
| `cascade__seriesb03__llama-3.3-70b__a6000-batchtrig.json` | seriesb03 | cheap-w1 | 396 | 227 | 57.3% |
| `cascade__seriesb03__llama-3.3-70b__a6000-contig.json` | seriesb03 | cascade | 400 | 311 | 77.8% |
| `cascade__seriesb03__llama-3.3-70b__a6000-contig.json` | seriesb03 | cheap-w1 | 400 | 223 | 55.8% |
| `cascade__seriesb03__llama-3.3-70b__tuned-cheap-arm.json` | seriesb03 | cascade | 396 | 335 | 84.6% |
| `cascade__seriesb03__llama-3.3-70b__tuned-cheap-arm.json` | seriesb03 | cheap-w1 | 396 | 326 | 82.3% |
| `cascade__seriesd3__google__gemma-3-27b__a6000-newbook.json` | seriesd3 | cascade | 162 | 75 | 46.3% |
| `cascade__seriesd3__google__gemma-3-27b__a6000-newbook.json` | seriesd3 | cheap-w1 | 162 | 69 | 42.6% |
| `cascade__seriesd3__llama-3.3-70b__a6000-batchtrig.json` | seriesd3 | cascade | 162 | 89 | 54.9% |
| `cascade__seriesd3__llama-3.3-70b__a6000-batchtrig.json` | seriesd3 | cheap-w1 | 162 | 65 | 40.1% |
| `cascade__seriesd3__llama-3.3-70b__a6000-newbook.json` | seriesd3 | cascade | 162 | 91 | 56.2% |
| `cascade__seriesd3__llama-3.3-70b__a6000-newbook.json` | seriesd3 | cheap-w1 | 162 | 68 | 42.0% |
| `cascade__seriesd3__llama-3.3-70b__tuned-cheap-arm.json` | seriesd3 | cascade | 162 | 97 | 59.9% |
| `cascade__seriesd3__llama-3.3-70b__tuned-cheap-arm.json` | seriesd3 | cheap-w1 | 162 | 88 | 54.3% |
| `cascade__setcx18__google__gemma-3-27b__a6000-newbook.json` | setcx18 | cascade | 99 | 65 | 65.7% |
| `cascade__setcx18__google__gemma-3-27b__a6000-newbook.json` | setcx18 | cheap-w1 | 99 | 62 | 62.6% |
| `cascade__setcx18__llama-3.3-70b__a6000-batchtrig.json` | setcx18 | cascade | 99 | 69 | 69.7% |
| `cascade__setcx18__llama-3.3-70b__a6000-batchtrig.json` | setcx18 | cheap-w1 | 99 | 62 | 62.6% |
| `cascade__setcx18__llama-3.3-70b__a6000-newbook.json` | setcx18 | cascade | 99 | 73 | 73.7% |
| `cascade__setcx18__llama-3.3-70b__a6000-newbook.json` | setcx18 | cheap-w1 | 99 | 62 | 62.6% |
| `cascade__setcx18__llama-3.3-70b__tuned-cheap-arm.json` | setcx18 | cascade | 99 | 63 | 63.6% |
| `cascade__setcx18__llama-3.3-70b__tuned-cheap-arm.json` | setcx18 | cheap-w1 | 99 | 57 | 57.6% |
| `closed_set.json` | seriesa16 | closed-6 | 147 | 51 | 34.7% |
| `closed_set.json` | seriesa16 | closed-oracle | 147 | 72 | 49.0% |
| `closed_set.json` | seriesa16 | open | 147 | 52 | 35.4% |
| `closed_set__gemma-4-e4b-uncensored-hauhaucs-aggressive.json` | seriesa16 | closed-6 | 147 | 57 | 38.8% |
| `closed_set__gemma-4-e4b-uncensored-hauhaucs-aggressive.json` | seriesa16 | closed-oracle | 147 | 73 | 49.7% |
| `closed_set__gemma-4-e4b-uncensored-hauhaucs-aggressive.json` | seriesa16 | open | 147 | 58 | 39.5% |
| `closed_set__microsoft__phi-4.json` | seriesa16 | closed-6 | 147 | 48 | 32.7% |
| `closed_set__microsoft__phi-4.json` | seriesa16 | closed-oracle | 147 | 87 | 59.2% |
| `closed_set__microsoft__phi-4.json` | seriesa16 | open | 147 | 67 | 45.6% |
| `closed_set__ministral-3-14b-instruct-2512-absolute-heresy-i1.json` | seriesa16 | closed-6 | 147 | 60 | 40.8% |
| `closed_set__ministral-3-14b-instruct-2512-absolute-heresy-i1.json` | seriesa16 | closed-oracle | 147 | 87 | 59.2% |
| `closed_set__ministral-3-14b-instruct-2512-absolute-heresy-i1.json` | seriesa16 | open | 147 | 69 | 46.9% |
| `closed_set__ministral-3-14b-instruct-2512.json` | seriesa16 | closed-6 | 147 | 61 | 41.5% |
| `closed_set__ministral-3-14b-instruct-2512.json` | seriesa16 | closed-oracle | 147 | 90 | 61.2% |
| `closed_set__ministral-3-14b-instruct-2512.json` | seriesa16 | open | 147 | 70 | 47.6% |
| `closed_set__qwen3.5-9b-uncensored-hauhaucs-aggressive.json` | seriesa16 | closed-6 | 147 | 51 | 34.7% |
| `closed_set__qwen3.5-9b-uncensored-hauhaucs-aggressive.json` | seriesa16 | closed-oracle | 147 | 72 | 49.0% |
| `closed_set__qwen3.5-9b-uncensored-hauhaucs-aggressive.json` | seriesa16 | open | 147 | 52 | 35.4% |
| `closed_set__qwen__qwen3-14b.json` | seriesa16 | closed-6 | 147 | 54 | 36.7% |
| `closed_set__qwen__qwen3-14b.json` | seriesa16 | closed-oracle | 147 | 97 | 66.0% |
| `closed_set__qwen__qwen3-14b.json` | seriesa16 | open | 147 | 71 | 48.3% |
| `closed_set__seriesa16__google__gemma-3-27b__thunder-a6000.json` | seriesa16 | closed-6 | 139 | 62 | 44.6% |
| `closed_set__seriesa16__google__gemma-3-27b__thunder-a6000.json` | seriesa16 | closed-oracle | 139 | 82 | 59.0% |
| `closed_set__seriesa16__google__gemma-3-27b__thunder-a6000.json` | seriesa16 | open | 139 | 77 | 55.4% |
| `closed_set__seriesa16__llama-3.3-70b__thunder-a6000-loopback.json` | seriesa16 | closed-6 | 139 | 84 | 60.4% |
| `closed_set__seriesa16__llama-3.3-70b__thunder-a6000-loopback.json` | seriesa16 | closed-oracle | 139 | 104 | 74.8% |
| `closed_set__seriesa16__llama-3.3-70b__thunder-a6000-loopback.json` | seriesa16 | open | 139 | 83 | 59.7% |
| `closed_set__seriesa16__mistralai__magistral-small__local-llamacpp.json` | seriesa16 | closed-6 | 139 | 63 | 45.3% |
| `closed_set__seriesa16__mistralai__magistral-small__local-llamacpp.json` | seriesa16 | closed-oracle | 139 | 80 | 57.6% |
| `closed_set__seriesa16__mistralai__magistral-small__local-llamacpp.json` | seriesa16 | open | 139 | 74 | 53.2% |
| `closed_set__seriesa16__mistralai__magistral-small__thunder-a6000.json` | seriesa16 | closed-6 | 139 | 63 | 45.3% |
| `closed_set__seriesa16__mistralai__magistral-small__thunder-a6000.json` | seriesa16 | closed-oracle | 139 | 79 | 56.8% |
| `closed_set__seriesa16__mistralai__magistral-small__thunder-a6000.json` | seriesa16 | open | 139 | 73 | 52.5% |
| `closed_set__seriesa16__qwen__qwen3-14b.json` | seriesa16 | closed-6 | 139 | 54 | 38.8% |
| `closed_set__seriesa16__qwen__qwen3-14b.json` | seriesa16 | closed-oracle | 139 | 93 | 66.9% |
| `closed_set__seriesa16__qwen__qwen3-14b.json` | seriesa16 | open | 139 | 70 | 50.4% |
| `closed_set__seriesa16__qwen__qwen3-14b__local-llamacpp-regold.json` | seriesa16 | closed-6 | 136 | 55 | 40.4% |
| `closed_set__seriesa16__qwen__qwen3-14b__local-llamacpp-regold.json` | seriesa16 | closed-oracle | 136 | 90 | 66.2% |
| `closed_set__seriesa16__qwen__qwen3-14b__local-llamacpp-regold.json` | seriesa16 | open | 136 | 72 | 52.9% |
| `closed_set__seriesa16__qwen__qwen3-14b__local-llamacpp.json` | seriesa16 | closed-6 | 139 | 54 | 38.8% |
| `closed_set__seriesa16__qwen__qwen3-14b__local-llamacpp.json` | seriesa16 | closed-oracle | 139 | 93 | 66.9% |
| `closed_set__seriesa16__qwen__qwen3-14b__local-llamacpp.json` | seriesa16 | open | 139 | 67 | 48.2% |
| `closed_set__seriesa16__qwen__qwen3-14b__local-lmstudio.json` | seriesa16 | closed-6 | 139 | 55 | 39.6% |
| `closed_set__seriesa16__qwen__qwen3-14b__local-lmstudio.json` | seriesa16 | closed-oracle | 139 | 92 | 66.2% |
| `closed_set__seriesa16__qwen__qwen3-14b__local-lmstudio.json` | seriesa16 | open | 139 | 69 | 49.6% |
| `closed_set__seriesa16__qwen__qwen3-14b__local-vulkan.json` | seriesa16 | closed-6 | 139 | 55 | 39.6% |
| `closed_set__seriesa16__qwen__qwen3-14b__local-vulkan.json` | seriesa16 | closed-oracle | 139 | 93 | 66.9% |
| `closed_set__seriesa16__qwen__qwen3-14b__local-vulkan.json` | seriesa16 | open | 139 | 69 | 49.6% |
| `closed_set__seriesa16__qwen__qwen3-32b__thunder-a6000.json` | seriesa16 | closed-6 | 139 | 65 | 46.8% |
| `closed_set__seriesa16__qwen__qwen3-32b__thunder-a6000.json` | seriesa16 | closed-oracle | 139 | 89 | 64.0% |
| `closed_set__seriesa16__qwen__qwen3-32b__thunder-a6000.json` | seriesa16 | open | 139 | 73 | 52.5% |
| `closed_set__seriesb03__gemma-4-e4b-uncensored-hauhaucs-aggressive.json` | seriesb03 | closed-6 | 400 | 239 | 59.8% |
| `closed_set__seriesb03__gemma-4-e4b-uncensored-hauhaucs-aggressive.json` | seriesb03 | closed-oracle | 400 | 262 | 65.5% |
| `closed_set__seriesb03__gemma-4-e4b-uncensored-hauhaucs-aggressive.json` | seriesb03 | open | 400 | 229 | 57.2% |
| `closed_set__seriesb03__google__gemma-3-27b__thunder-a6000.json` | seriesb03 | closed-6 | 400 | 249 | 62.3% |
| `closed_set__seriesb03__google__gemma-3-27b__thunder-a6000.json` | seriesb03 | closed-oracle | 400 | 282 | 70.5% |
| `closed_set__seriesb03__google__gemma-3-27b__thunder-a6000.json` | seriesb03 | open | 400 | 246 | 61.5% |
| `closed_set__seriesb03__llama-3.3-70b__thunder-a6000-loopback.json` | seriesb03 | closed-6 | 400 | 306 | 76.5% |
| `closed_set__seriesb03__llama-3.3-70b__thunder-a6000-loopback.json` | seriesb03 | closed-oracle | 400 | 332 | 83.0% |
| `closed_set__seriesb03__llama-3.3-70b__thunder-a6000-loopback.json` | seriesb03 | open | 400 | 303 | 75.8% |
| `closed_set__seriesb03__ministral-3-14b-instruct-2512.json` | seriesb03 | closed-6 | 400 | 210 | 52.5% |
| `closed_set__seriesb03__ministral-3-14b-instruct-2512.json` | seriesb03 | closed-oracle | 400 | 233 | 58.2% |
| `closed_set__seriesb03__ministral-3-14b-instruct-2512.json` | seriesb03 | open | 400 | 206 | 51.5% |
| `closed_set__seriesb03__mistralai__magistral-small__local-llamacpp.json` | seriesb03 | closed-6 | 396 | 255 | 64.4% |
| `closed_set__seriesb03__mistralai__magistral-small__local-llamacpp.json` | seriesb03 | closed-oracle | 396 | 306 | 77.3% |
| `closed_set__seriesb03__mistralai__magistral-small__local-llamacpp.json` | seriesb03 | open | 396 | 254 | 64.1% |
| `closed_set__seriesb03__mistralai__magistral-small__thunder-a6000.json` | seriesb03 | closed-6 | 400 | 232 | 58.0% |
| `closed_set__seriesb03__mistralai__magistral-small__thunder-a6000.json` | seriesb03 | closed-oracle | 400 | 283 | 70.8% |
| `closed_set__seriesb03__mistralai__magistral-small__thunder-a6000.json` | seriesb03 | open | 400 | 245 | 61.3% |
| `closed_set__seriesb03__qwen__qwen3-14b.CLOUD-a6000.json` | seriesb03 | closed-6 | 400 | 243 | 60.8% |
| `closed_set__seriesb03__qwen__qwen3-14b.CLOUD-a6000.json` | seriesb03 | closed-oracle | 400 | 291 | 72.8% |
| `closed_set__seriesb03__qwen__qwen3-14b.CLOUD-a6000.json` | seriesb03 | open | 400 | 245 | 61.3% |
| `closed_set__seriesb03__qwen__qwen3-14b.LOCAL-9070xt.json` | seriesb03 | closed-6 | 400 | 242 | 60.5% |
| `closed_set__seriesb03__qwen__qwen3-14b.LOCAL-9070xt.json` | seriesb03 | closed-oracle | 400 | 290 | 72.5% |
| `closed_set__seriesb03__qwen__qwen3-14b.LOCAL-9070xt.json` | seriesb03 | open | 400 | 243 | 60.8% |
| `closed_set__seriesb03__qwen__qwen3-14b.json` | seriesb03 | closed-6 | 400 | 243 | 60.8% |
| `closed_set__seriesb03__qwen__qwen3-14b.json` | seriesb03 | closed-oracle | 400 | 291 | 72.8% |
| `closed_set__seriesb03__qwen__qwen3-14b.json` | seriesb03 | open | 400 | 245 | 61.3% |
| `closed_set__seriesb03__qwen__qwen3-14b__local-llamacpp-regold.json` | seriesb03 | closed-6 | 396 | 255 | 64.4% |
| `closed_set__seriesb03__qwen__qwen3-14b__local-llamacpp-regold.json` | seriesb03 | closed-oracle | 396 | 292 | 73.7% |
| `closed_set__seriesb03__qwen__qwen3-14b__local-llamacpp-regold.json` | seriesb03 | open | 396 | 248 | 62.6% |
| `closed_set__seriesb03__qwen__qwen3-32b__thunder-a6000.json` | seriesb03 | closed-6 | 400 | 246 | 61.5% |
| `closed_set__seriesb03__qwen__qwen3-32b__thunder-a6000.json` | seriesb03 | closed-oracle | 400 | 305 | 76.2% |
| `closed_set__seriesb03__qwen__qwen3-32b__thunder-a6000.json` | seriesb03 | open | 400 | 247 | 61.8% |
| `closed_set__seriesd3__mistralai__magistral-small__local-llamacpp.json` | seriesd3 | closed-6 | 162 | 67 | 41.4% |
| `closed_set__seriesd3__mistralai__magistral-small__local-llamacpp.json` | seriesd3 | closed-oracle | 162 | 93 | 57.4% |
| `closed_set__seriesd3__mistralai__magistral-small__local-llamacpp.json` | seriesd3 | open | 162 | 76 | 46.9% |
| `closed_set__seriesd3__qwen__qwen3-14b__local-llamacpp-regold.json` | seriesd3 | closed-6 | 162 | 69 | 42.6% |
| `closed_set__seriesd3__qwen__qwen3-14b__local-llamacpp-regold.json` | seriesd3 | closed-oracle | 162 | 84 | 51.9% |
| `closed_set__seriesd3__qwen__qwen3-14b__local-llamacpp-regold.json` | seriesd3 | open | 162 | 77 | 47.5% |
| `closed_set__setcx18__mistralai__magistral-small__local-llamacpp.json` | setcx18 | closed-6 | 99 | 70 | 70.7% |
| `closed_set__setcx18__mistralai__magistral-small__local-llamacpp.json` | setcx18 | closed-oracle | 99 | 78 | 78.8% |
| `closed_set__setcx18__mistralai__magistral-small__local-llamacpp.json` | setcx18 | open | 99 | 65 | 65.7% |
| `closed_set__setcx18__qwen__qwen3-14b__local-llamacpp-regold.json` | setcx18 | closed-6 | 99 | 60 | 60.6% |
| `closed_set__setcx18__qwen__qwen3-14b__local-llamacpp-regold.json` | setcx18 | closed-oracle | 99 | 72 | 72.7% |
| `closed_set__setcx18__qwen__qwen3-14b__local-llamacpp-regold.json` | setcx18 | open | 99 | 66 | 66.7% |
| `committed_history__seriesa16__qwen__qwen3-14b__local-llamacpp.json` | seriesa16 | none | 136 | 69 | 50.7% |
| `committed_history__seriesa16__qwen__qwen3-14b__local-llamacpp.json` | seriesa16 | oracle | 136 | 74 | 54.4% |
| `committed_history__seriesa16__qwen__qwen3-14b__local-llamacpp.json` | seriesa16 | predicted | 136 | 65 | 47.8% |
| `committed_history__seriesb03__qwen__qwen3-14b__local-llamacpp.json` | seriesb03 | none | 400 | 254 | 63.5% |
| `committed_history__seriesb03__qwen__qwen3-14b__local-llamacpp.json` | seriesb03 | oracle | 400 | 254 | 63.5% |
| `committed_history__seriesb03__qwen__qwen3-14b__local-llamacpp.json` | seriesb03 | predicted | 400 | 249 | 62.3% |
| `committed_history__seriesd3__qwen__qwen3-14b__local-llamacpp.json` | seriesd3 | none | 162 | 81 | 50.0% |
| `committed_history__seriesd3__qwen__qwen3-14b__local-llamacpp.json` | seriesd3 | oracle | 162 | 96 | 59.3% |
| `committed_history__seriesd3__qwen__qwen3-14b__local-llamacpp.json` | seriesd3 | predicted | 162 | 76 | 46.9% |
| `committed_history__seriesd3__qwen__qwen3-14b__thunder-a6000-gated.json` | seriesd3 | gated | 162 | 79 | 48.8% |
| `committed_history__seriesd3__qwen__qwen3-14b__thunder-a6000-gated.json` | seriesd3 | none | 162 | 81 | 50.0% |
| `committed_history__seriesd3__qwen__qwen3-14b__thunder-a6000-gated.json` | seriesd3 | oracle | 162 | 96 | 59.3% |
| `committed_history__seriesd3__qwen__qwen3-14b__thunder-a6000-gated.json` | seriesd3 | predicted | 162 | 78 | 48.1% |
| `committed_history__seriesd3__qwen__qwen3-14b__thunder-a6000-gated2.json` | seriesd3 | gated | 162 | 79 | 48.8% |
| `committed_history__seriesd3__qwen__qwen3-14b__thunder-a6000-gated2.json` | seriesd3 | none | 162 | 81 | 50.0% |
| `committed_history__seriesd3__qwen__qwen3-14b__thunder-a6000-gated2.json` | seriesd3 | oracle | 162 | 96 | 59.3% |
| `committed_history__seriesd3__qwen__qwen3-14b__thunder-a6000-gated2.json` | seriesd3 | predicted | 162 | 78 | 48.1% |
| `committed_history__setcx18__qwen__qwen3-14b__local-llamacpp.json` | setcx18 | none | 99 | 63 | 63.6% |
| `committed_history__setcx18__qwen__qwen3-14b__local-llamacpp.json` | setcx18 | oracle | 99 | 60 | 60.6% |
| `committed_history__setcx18__qwen__qwen3-14b__local-llamacpp.json` | setcx18 | predicted | 99 | 63 | 63.6% |
| `context_width__seriesa16__qwen__qwen3-14b__local-llamacpp.json` | seriesa16 | w1 | 136 | 52 | 38.2% |
| `context_width__seriesa16__qwen__qwen3-14b__local-llamacpp.json` | seriesa16 | w15 | 136 | 62 | 45.6% |
| `context_width__seriesa16__qwen__qwen3-14b__local-llamacpp.json` | seriesa16 | w4 | 136 | 76 | 55.9% |
| `context_width__seriesb03__qwen__qwen3-14b__local-llamacpp.json` | seriesb03 | w1 | 400 | 223 | 55.8% |
| `context_width__seriesb03__qwen__qwen3-14b__local-llamacpp.json` | seriesb03 | w15 | 400 | 246 | 61.5% |
| `context_width__seriesb03__qwen__qwen3-14b__local-llamacpp.json` | seriesb03 | w4 | 400 | 248 | 62.0% |
| `context_width__seriesb03__qwen__qwen3-14b__local-llamacpp.json` | seriesb03 | w40 | 400 | 242 | 60.5% |
| `context_width__seriesd3__qwen__qwen3-14b__local-llamacpp.json` | seriesd3 | w1 | 162 | 67 | 41.4% |
| `context_width__seriesd3__qwen__qwen3-14b__local-llamacpp.json` | seriesd3 | w15 | 162 | 75 | 46.3% |
| `context_width__seriesd3__qwen__qwen3-14b__local-llamacpp.json` | seriesd3 | w4 | 162 | 76 | 46.9% |
| `context_width__setcx18__qwen__qwen3-14b__local-llamacpp.json` | setcx18 | w1 | 99 | 48 | 48.5% |
| `context_width__setcx18__qwen__qwen3-14b__local-llamacpp.json` | setcx18 | w15 | 99 | 63 | 63.6% |
| `context_width__setcx18__qwen__qwen3-14b__local-llamacpp.json` | setcx18 | w4 | 99 | 65 | 65.7% |
| `context_width_production__seriesa16__llama-3.3-70b__thunder-a6000-70b.json` | seriesa16 | w1 | 139 | 93 | 66.9% |
| `context_width_production__seriesa16__llama-3.3-70b__thunder-a6000-70b.json` | seriesa16 | w4 | 139 | 82 | 59.0% |
| `context_width_production__seriesa16__qwen__qwen3-14b__local.json` | seriesa16 | w1 | 139 | 69 | 49.6% |
| `context_width_production__seriesa16__qwen__qwen3-14b__local.json` | seriesa16 | w4 | 139 | 62 | 44.6% |
| `context_width_production__seriesb03__llama-3.3-70b__thunder-a6000-70b.json` | seriesb03 | w1 | 400 | 317 | 79.2% |
| `context_width_production__seriesb03__llama-3.3-70b__thunder-a6000-70b.json` | seriesb03 | w4 | 400 | 307 | 76.8% |
| `context_width_production__seriesb03__qwen__qwen3-14b__local-llamacpp-rep1.json` | seriesb03 | w1 | 400 | 239 | 59.8% |
| `context_width_production__seriesb03__qwen__qwen3-14b__local-llamacpp-rep1.json` | seriesb03 | w4 | 400 | 279 | 69.8% |
| `context_width_production__seriesb03__qwen__qwen3-14b__local-llamacpp-rep2.json` | seriesb03 | w1 | 400 | 232 | 58.0% |
| `context_width_production__seriesb03__qwen__qwen3-14b__local-llamacpp-rep2.json` | seriesb03 | w4 | 400 | 279 | 69.8% |
| `context_width_production__seriesb03__qwen__qwen3-14b__local-llamacpp-rep3.json` | seriesb03 | w1 | 400 | 232 | 58.0% |
| `context_width_production__seriesb03__qwen__qwen3-14b__local-llamacpp-rep3.json` | seriesb03 | w4 | 400 | 279 | 69.8% |
| `context_width_production__seriesb03__qwen__qwen3-14b__local.json` | seriesb03 | w1 | 400 | 228 | 57.0% |
| `context_width_production__seriesb03__qwen__qwen3-14b__local.json` | seriesb03 | w4 | 400 | 270 | 67.5% |
| `context_width_production__seriesd3__llama-3.3-70b__thunder-a6000-70b.json` | seriesd3 | w1 | 162 | 96 | 59.3% |
| `context_width_production__seriesd3__llama-3.3-70b__thunder-a6000-70b.json` | seriesd3 | w4 | 162 | 101 | 62.3% |
| `context_width_production__seriesd3__qwen__qwen3-14b__local-llamacpp.json` | seriesd3 | w1 | 162 | 65 | 40.1% |
| `context_width_production__seriesd3__qwen__qwen3-14b__local-llamacpp.json` | seriesd3 | w4 | 162 | 65 | 40.1% |
| `context_width_production__setcx18__llama-3.3-70b__thunder-a6000-70b.json` | setcx18 | w1 | 99 | 70 | 70.7% |
| `context_width_production__setcx18__llama-3.3-70b__thunder-a6000-70b.json` | setcx18 | w4 | 99 | 72 | 72.7% |
| `context_width_production__setcx18__qwen__qwen3-14b__local-llamacpp.json` | setcx18 | w1 | 99 | 65 | 65.7% |
| `context_width_production__setcx18__qwen__qwen3-14b__local-llamacpp.json` | setcx18 | w4 | 99 | 68 | 68.7% |
| `crossover__seriesb03__local.json` | seriesb03 | seg=gemma,attr=gemma,t=0.0,rep=1 | 399 | 234 | 58.6% |
| `crossover__seriesb03__local.json` | seriesb03 | seg=gemma,attr=gemma,t=0.0,rep=2 | 399 | 234 | 58.6% |
| `crossover__seriesb03__local.json` | seriesb03 | seg=gemma,attr=gemma,t=0.6,rep=1 | 399 | 228 | 57.1% |
| `crossover__seriesb03__local.json` | seriesb03 | seg=gemma,attr=gemma,t=0.6,rep=2 | 399 | 231 | 57.9% |
| `crossover__seriesb03__local.json` | seriesb03 | seg=gemma,attr=gemma,t=0.6,rep=3 | 399 | 237 | 59.4% |
| `crossover__seriesb03__local.json` | seriesb03 | seg=gemma,attr=qwen,t=0.0,rep=1 | 399 | 243 | 60.9% |
| `crossover__seriesb03__local.json` | seriesb03 | seg=gemma,attr=qwen,t=0.0,rep=2 | 399 | 243 | 60.9% |
| `crossover__seriesb03__local.json` | seriesb03 | seg=gemma,attr=qwen,t=0.6,rep=1 | 399 | 242 | 60.7% |
| `crossover__seriesb03__local.json` | seriesb03 | seg=gemma,attr=qwen,t=0.6,rep=2 | 399 | 242 | 60.7% |
| `crossover__seriesb03__local.json` | seriesb03 | seg=gemma,attr=qwen,t=0.6,rep=3 | 399 | 239 | 59.9% |
| `crossover__seriesb03__local.json` | seriesb03 | seg=qwen,attr=gemma,t=0.0,rep=1 | 399 | 226 | 56.6% |
| `crossover__seriesb03__local.json` | seriesb03 | seg=qwen,attr=gemma,t=0.0,rep=2 | 399 | 226 | 56.6% |
| `crossover__seriesb03__local.json` | seriesb03 | seg=qwen,attr=gemma,t=0.6,rep=1 | 399 | 223 | 55.9% |
| `crossover__seriesb03__local.json` | seriesb03 | seg=qwen,attr=gemma,t=0.6,rep=2 | 399 | 226 | 56.6% |
| `crossover__seriesb03__local.json` | seriesb03 | seg=qwen,attr=gemma,t=0.6,rep=3 | 399 | 229 | 57.4% |
| `crossover__seriesb03__local.json` | seriesb03 | seg=qwen,attr=qwen,t=0.0,rep=1 | 399 | 233 | 58.4% |
| `crossover__seriesb03__local.json` | seriesb03 | seg=qwen,attr=qwen,t=0.0,rep=2 | 399 | 233 | 58.4% |
| `crossover__seriesb03__local.json` | seriesb03 | seg=qwen,attr=qwen,t=0.6,rep=1 | 399 | 234 | 58.6% |
| `crossover__seriesb03__local.json` | seriesb03 | seg=qwen,attr=qwen,t=0.6,rep=2 | 399 | 231 | 57.9% |
| `crossover__seriesb03__local.json` | seriesb03 | seg=qwen,attr=qwen,t=0.6,rep=3 | 399 | 232 | 58.1% |
| `distill_eval__mixed_register.json` | seriesa16 | base | 133 | 67 | 50.4% |
| `distill_eval__mixed_register.json` | seriesa16 | tuned | 133 | 97 | 72.9% |
| `distill_eval__mixed_register.json` | seriesb03 | base | 385 | 265 | 68.8% |
| `distill_eval__mixed_register.json` | seriesb03 | tuned | 385 | 325 | 84.4% |
| `distill_eval__mixed_register.json` | seriesd3 | base | 162 | 65 | 40.1% |
| `distill_eval__mixed_register.json` | seriesd3 | tuned | 162 | 112 | 69.1% |
| `distill_eval__mixed_register.json` | setcx18 | base | 92 | 66 | 71.7% |
| `distill_eval__mixed_register.json` | setcx18 | tuned | 92 | 69 | 75.0% |
| `distill_eval__pdnc_only.json` | seriesa16 | base | 133 | 67 | 50.4% |
| `distill_eval__pdnc_only.json` | seriesa16 | tuned | 133 | 83 | 62.4% |
| `distill_eval__pdnc_only.json` | seriesb03 | base | 385 | 265 | 68.8% |
| `distill_eval__pdnc_only.json` | seriesb03 | tuned | 385 | 303 | 78.7% |
| `distill_eval__pdnc_only.json` | seriesd3 | base | 162 | 65 | 40.1% |
| `distill_eval__pdnc_only.json` | seriesd3 | tuned | 162 | 84 | 51.9% |
| `distill_eval__pdnc_only.json` | setcx18 | base | 92 | 66 | 71.7% |
| `distill_eval__pdnc_only.json` | setcx18 | tuned | 92 | 69 | 75.0% |
| `distill_eval__qwen3-14b-apos-damaged-h100-20260903.json` | setcx18 | base | 88 | 54 | 61.4% |
| `distill_eval__qwen3-14b-apos-damaged-h100-20260903.json` | setcx18 | tuned | 88 | 62 | 70.5% |
| `distill_eval__qwen3-14b-apos-repaired-h100-20260903.json` | setcx18 | base | 88 | 54 | 61.4% |
| `distill_eval__qwen3-14b-apos-repaired-h100-20260903.json` | setcx18 | tuned | 88 | 59 | 67.0% |
| `distill_eval__qwen3-14b-lr2e4_r16-h100-20260901.json` | setcx18 | base | 88 | 54 | 61.4% |
| `distill_eval__qwen3-14b-lr2e4_r16-h100-20260901.json` | setcx18 | tuned | 88 | 60 | 68.2% |
| `distill_eval__qwen3-14b-lr2e5_r16-h100-20260901.json` | setcx18 | base | 88 | 55 | 62.5% |
| `distill_eval__qwen3-14b-lr2e5_r16-h100-20260901.json` | setcx18 | tuned | 88 | 63 | 71.6% |
| `distill_eval__qwen3-14b-lr2e5_r16-seriesa16-h100-20260903.json` | seriesa16 | base | 133 | 68 | 51.1% |
| `distill_eval__qwen3-14b-lr2e5_r16-seriesa16-h100-20260903.json` | seriesa16 | tuned | 133 | 79 | 59.4% |
| `distill_eval__qwen3-14b-lr2e5_r16-seriesd3-h100-20260903.json` | seriesd3 | base | 162 | 64 | 39.5% |
| `distill_eval__qwen3-14b-lr2e5_r16-seriesd3-h100-20260903.json` | seriesd3 | tuned | 162 | 68 | 42.0% |
| `distill_eval__qwen3-14b-lr2e5_r32-h100-20260901.json` | setcx18 | base | 88 | 53 | 60.2% |
| `distill_eval__qwen3-14b-lr2e5_r32-h100-20260901.json` | setcx18 | tuned | 88 | 66 | 75.0% |
| `distill_eval__qwen3-14b-lr2e5_r32-seriesa16-h100-20260903.json` | seriesa16 | base | 133 | 70 | 52.6% |
| `distill_eval__qwen3-14b-lr2e5_r32-seriesa16-h100-20260903.json` | seriesa16 | tuned | 133 | 78 | 58.6% |
| `distill_eval__qwen3-14b-lr2e5_r32-seriesd3-h100-20260903.json` | seriesd3 | base | 162 | 63 | 38.9% |
| `distill_eval__qwen3-14b-lr2e5_r32-seriesd3-h100-20260903.json` | seriesd3 | tuned | 162 | 83 | 51.2% |
| `distill_eval__qwen3-14b-lr2e5_r64-h100-20260901.json` | setcx18 | base | 88 | 54 | 61.4% |
| `distill_eval__qwen3-14b-lr2e5_r64-h100-20260901.json` | setcx18 | tuned | 88 | 67 | 76.1% |
| `distill_eval__qwen3-14b-lr2e5_r64-seriesa16-tnr2-20260904.json` | seriesa16 | base | 133 | 66 | 49.6% |
| `distill_eval__qwen3-14b-lr2e5_r64-seriesa16-tnr2-20260904.json` | seriesa16 | tuned | 133 | 79 | 59.4% |
| `distill_eval__qwen3-14b-lr2e5_r64-seriesd3-tnr2-20260904.json` | seriesd3 | base | 162 | 63 | 38.9% |
| `distill_eval__qwen3-14b-lr2e5_r64-seriesd3-tnr2-20260904.json` | seriesd3 | tuned | 162 | 90 | 55.6% |
| `distill_eval__qwen3-14b-lr2e5_r8-h100-20260901.json` | setcx18 | base | 88 | 55 | 62.5% |
| `distill_eval__qwen3-14b-lr2e5_r8-h100-20260901.json` | setcx18 | tuned | 88 | 66 | 75.0% |
| `distill_eval__qwen3-14b-lr2e5_r8-seriesa16-tnr2-20260904.json` | seriesa16 | base | 133 | 66 | 49.6% |
| `distill_eval__qwen3-14b-lr2e5_r8-seriesa16-tnr2-20260904.json` | seriesa16 | tuned | 133 | 75 | 56.4% |
| `distill_eval__qwen3-14b-lr2e5_r8-seriesd3-tnr2-20260904.json` | seriesd3 | base | 162 | 63 | 38.9% |
| `distill_eval__qwen3-14b-lr2e5_r8-seriesd3-tnr2-20260904.json` | seriesd3 | tuned | 162 | 59 | 36.4% |
| `distill_eval__qwen3-14b-lr5e5_r16-h100-20260901.json` | setcx18 | base | 88 | 54 | 61.4% |
| `distill_eval__qwen3-14b-lr5e5_r16-h100-20260901.json` | setcx18 | tuned | 88 | 65 | 73.9% |
| `distill_eval__qwen3-14b-lr5e5_r16-seriesa16-tnr2-20260904.json` | seriesa16 | base | 133 | 66 | 49.6% |
| `distill_eval__qwen3-14b-lr5e5_r16-seriesa16-tnr2-20260904.json` | seriesa16 | tuned | 133 | 79 | 59.4% |
| `distill_eval__qwen3-14b-lr5e5_r16-seriesd3-tnr2-20260904.json` | seriesd3 | base | 162 | 63 | 38.9% |
| `distill_eval__qwen3-14b-lr5e5_r16-seriesd3-tnr2-20260904.json` | seriesd3 | tuned | 162 | 83 | 51.2% |
| `distill_eval__qwen3-14b-lr5e5_r64_combined-h100-20260902.json` | setcx18 | base | 88 | 53 | 60.2% |
| `distill_eval__qwen3-14b-lr5e5_r64_combined-h100-20260902.json` | setcx18 | tuned | 88 | 60 | 68.2% |
| `distill_eval__qwen3-14b-lr5e5_r64_orderseed20260902-h100-20260902.json` | setcx18 | base | 88 | 55 | 62.5% |
| `distill_eval__qwen3-14b-lr5e5_r64_orderseed20260902-h100-20260902.json` | setcx18 | tuned | 88 | 68 | 77.3% |
| `distill_eval__qwen3-14b-lr5e6_r16-h100-20260901.json` | setcx18 | base | 88 | 54 | 61.4% |
| `distill_eval__qwen3-14b-lr5e6_r16-h100-20260901.json` | setcx18 | tuned | 88 | 56 | 63.6% |
| `distill_eval__qwen35-27b-lightnovel-teacher-production-off-diagnostic-full-a6000-20260901.json` | seriesa16 | base | 133 | 95 | 71.4% |
| `distill_eval__qwen35-27b-lightnovel-teacher-production-off-diagnostic-full-a6000-20260901.json` | seriesa16 | tuned | 133 | 100 | 75.2% |
| `distill_eval__qwen35-27b-lightnovel-teacher-production-off-diagnostic-full-a6000-20260901.json` | seriesd3 | base | 162 | 114 | 70.4% |
| `distill_eval__qwen35-27b-lightnovel-teacher-production-off-diagnostic-full-a6000-20260901.json` | seriesd3 | tuned | 162 | 114 | 70.4% |
| `distill_eval__qwen35-27b-lightnovel-teacher-production-off-diagnostic-full-a6000-20260901.json` | setcx18 | base | 88 | 69 | 78.4% |
| `distill_eval__qwen35-27b-lightnovel-teacher-production-off-diagnostic-full-a6000-20260901.json` | setcx18 | tuned | 88 | 67 | 76.1% |
| `distill_eval__qwen35-27b-lightnovel-teacher-production-off-diagnostic-n10-a6000-20260831.json` | seriesa16 | base | 10 | 8 | 80.0% |
| `distill_eval__qwen35-27b-lightnovel-teacher-production-off-diagnostic-n10-a6000-20260831.json` | seriesa16 | tuned | 10 | 10 | 100.0% |
| `distill_eval__qwen35-27b-lightnovel-teacher-production-off-diagnostic-n10-a6000-20260831.json` | seriesd3 | base | 10 | 9 | 90.0% |
| `distill_eval__qwen35-27b-lightnovel-teacher-production-off-diagnostic-n10-a6000-20260831.json` | seriesd3 | tuned | 10 | 9 | 90.0% |
| `distill_eval__qwen35-27b-lightnovel-teacher-production-off-diagnostic-n10-a6000-20260831.json` | setcx18 | base | 10 | 9 | 90.0% |
| `distill_eval__qwen35-27b-lightnovel-teacher-production-off-diagnostic-n10-a6000-20260831.json` | setcx18 | tuned | 10 | 8 | 80.0% |
| `distill_eval__qwen35-9b-apos-damaged-a6000-20260904.json` | setcx18 | base | 88 | 57 | 64.8% |
| `distill_eval__qwen35-9b-apos-damaged-a6000-20260904.json` | setcx18 | tuned | 88 | 55 | 62.5% |
| `distill_eval__qwen35-9b-apos-repaired-a6000-20260904.json` | setcx18 | base | 88 | 57 | 64.8% |
| `distill_eval__qwen35-9b-apos-repaired-a6000-20260904.json` | setcx18 | tuned | 88 | 52 | 59.1% |
| `distill_eval__qwen35_27b_nf4_author_heldout_balanced-corrected-gold-a6000-20260828.json` | seriesa16 | base | 133 | 95 | 71.4% |
| `distill_eval__qwen35_27b_nf4_author_heldout_balanced-corrected-gold-a6000-20260828.json` | seriesa16 | tuned | 133 | 96 | 72.2% |
| `distill_eval__qwen35_27b_nf4_author_heldout_balanced-corrected-gold-a6000-20260828.json` | seriesd3 | base | 162 | 114 | 70.4% |
| `distill_eval__qwen35_27b_nf4_author_heldout_balanced-corrected-gold-a6000-20260828.json` | seriesd3 | tuned | 162 | 109 | 67.3% |
| `distill_eval__qwen35_27b_nf4_author_heldout_balanced-corrected-gold-a6000-20260828.json` | setcx18 | base | 88 | 69 | 78.4% |
| `distill_eval__qwen35_27b_nf4_author_heldout_balanced-corrected-gold-a6000-20260828.json` | setcx18 | tuned | 88 | 69 | 78.4% |
| `distill_eval__qwen35_27b_nf4_lightnovel75_pdnc25_70bteacher_1epoch-corrected-gold-a6000-20260829.json` | seriesa16 | base | 133 | 95 | 71.4% |
| `distill_eval__qwen35_27b_nf4_lightnovel75_pdnc25_70bteacher_1epoch-corrected-gold-a6000-20260829.json` | seriesa16 | tuned | 133 | 100 | 75.2% |
| `distill_eval__qwen35_27b_nf4_lightnovel75_pdnc25_70bteacher_1epoch-corrected-gold-a6000-20260829.json` | seriesd3 | base | 162 | 114 | 70.4% |
| `distill_eval__qwen35_27b_nf4_lightnovel75_pdnc25_70bteacher_1epoch-corrected-gold-a6000-20260829.json` | seriesd3 | tuned | 162 | 114 | 70.4% |
| `distill_eval__qwen35_27b_nf4_lightnovel75_pdnc25_70bteacher_1epoch-corrected-gold-a6000-20260829.json` | setcx18 | base | 88 | 69 | 78.4% |
| `distill_eval__qwen35_27b_nf4_lightnovel75_pdnc25_70bteacher_1epoch-corrected-gold-a6000-20260829.json` | setcx18 | tuned | 88 | 67 | 76.1% |
| `distill_eval__qwen35_27b_nf4_speaker_hardcases_split_nonmajor-corrected-gold-a6000-20260828.json` | seriesa16 | base | 133 | 95 | 71.4% |
| `distill_eval__qwen35_27b_nf4_speaker_hardcases_split_nonmajor-corrected-gold-a6000-20260828.json` | seriesa16 | tuned | 133 | 104 | 78.2% |
| `distill_eval__qwen35_27b_nf4_speaker_hardcases_split_nonmajor-corrected-gold-a6000-20260828.json` | seriesd3 | base | 162 | 114 | 70.4% |
| `distill_eval__qwen35_27b_nf4_speaker_hardcases_split_nonmajor-corrected-gold-a6000-20260828.json` | seriesd3 | tuned | 162 | 107 | 66.0% |
| `distill_eval__qwen35_27b_nf4_speaker_hardcases_split_nonmajor-corrected-gold-a6000-20260828.json` | setcx18 | base | 88 | 69 | 78.4% |
| `distill_eval__qwen35_27b_nf4_speaker_hardcases_split_nonmajor-corrected-gold-a6000-20260828.json` | setcx18 | tuned | 88 | 68 | 77.3% |
| `distill_eval__qwen35_27b_nf4_speaker_longcontext_tophalf_5epoch-corrected-gold-a6000-20260828.json` | seriesa16 | base | 133 | 95 | 71.4% |
| `distill_eval__qwen35_27b_nf4_speaker_longcontext_tophalf_5epoch-corrected-gold-a6000-20260828.json` | seriesa16 | tuned | 133 | 104 | 78.2% |
| `distill_eval__qwen35_27b_nf4_speaker_longcontext_tophalf_5epoch-corrected-gold-a6000-20260828.json` | seriesd3 | base | 162 | 114 | 70.4% |
| `distill_eval__qwen35_27b_nf4_speaker_longcontext_tophalf_5epoch-corrected-gold-a6000-20260828.json` | seriesd3 | tuned | 162 | 118 | 72.8% |
| `distill_eval__qwen35_27b_nf4_speaker_longcontext_tophalf_5epoch-corrected-gold-a6000-20260828.json` | setcx18 | base | 88 | 69 | 78.4% |
| `distill_eval__qwen35_27b_nf4_speaker_longcontext_tophalf_5epoch-corrected-gold-a6000-20260828.json` | setcx18 | tuned | 88 | 67 | 76.1% |
| `distill_eval__qwen35_35b_a3b_bf16_author_heldout_balanced-corrected-gold-a100-20260827.json` | seriesa16 | base | 133 | 82 | 61.7% |
| `distill_eval__qwen35_35b_a3b_bf16_author_heldout_balanced-corrected-gold-a100-20260827.json` | seriesa16 | tuned | 133 | 82 | 61.7% |
| `distill_eval__qwen35_35b_a3b_bf16_author_heldout_balanced-corrected-gold-a100-20260827.json` | seriesd3 | base | 162 | 99 | 61.1% |
| `distill_eval__qwen35_35b_a3b_bf16_author_heldout_balanced-corrected-gold-a100-20260827.json` | seriesd3 | tuned | 162 | 99 | 61.1% |
| `distill_eval__qwen35_35b_a3b_bf16_author_heldout_balanced-corrected-gold-a100-20260827.json` | setcx18 | base | 88 | 67 | 76.1% |
| `distill_eval__qwen35_35b_a3b_bf16_author_heldout_balanced-corrected-gold-a100-20260827.json` | setcx18 | tuned | 88 | 67 | 76.1% |
| `distill_eval__qwen35_35b_a3b_bf16_author_heldout_balanced-corrected-gold-a100-loaderfix-20260828.json` | seriesa16 | base | 133 | 82 | 61.7% |
| `distill_eval__qwen35_35b_a3b_bf16_author_heldout_balanced-corrected-gold-a100-loaderfix-20260828.json` | seriesa16 | tuned | 133 | 98 | 73.7% |
| `distill_eval__qwen35_35b_a3b_bf16_author_heldout_balanced-corrected-gold-a100-loaderfix-20260828.json` | seriesd3 | base | 162 | 99 | 61.1% |
| `distill_eval__qwen35_35b_a3b_bf16_author_heldout_balanced-corrected-gold-a100-loaderfix-20260828.json` | seriesd3 | tuned | 162 | 110 | 67.9% |
| `distill_eval__qwen35_35b_a3b_bf16_author_heldout_balanced-corrected-gold-a100-loaderfix-20260828.json` | setcx18 | base | 88 | 67 | 76.1% |
| `distill_eval__qwen35_35b_a3b_bf16_author_heldout_balanced-corrected-gold-a100-loaderfix-20260828.json` | setcx18 | tuned | 88 | 57 | 64.8% |
| `distill_eval__qwen35_35b_a3b_bf16_speaker_hardcases_split_nonmajor-corrected-gold-a100-20260827.json` | seriesa16 | base | 133 | 82 | 61.7% |
| `distill_eval__qwen35_35b_a3b_bf16_speaker_hardcases_split_nonmajor-corrected-gold-a100-20260827.json` | seriesa16 | tuned | 133 | 82 | 61.7% |
| `distill_eval__qwen35_35b_a3b_bf16_speaker_hardcases_split_nonmajor-corrected-gold-a100-20260827.json` | seriesd3 | base | 162 | 99 | 61.1% |
| `distill_eval__qwen35_35b_a3b_bf16_speaker_hardcases_split_nonmajor-corrected-gold-a100-20260827.json` | seriesd3 | tuned | 162 | 99 | 61.1% |
| `distill_eval__qwen35_35b_a3b_bf16_speaker_hardcases_split_nonmajor-corrected-gold-a100-20260827.json` | setcx18 | base | 88 | 67 | 76.1% |
| `distill_eval__qwen35_35b_a3b_bf16_speaker_hardcases_split_nonmajor-corrected-gold-a100-20260827.json` | setcx18 | tuned | 88 | 67 | 76.1% |
| `distill_eval__qwen35_35b_a3b_bf16_speaker_hardcases_split_nonmajor-corrected-gold-a100-loaderfix-20260828.json` | seriesa16 | base | 133 | 82 | 61.7% |
| `distill_eval__qwen35_35b_a3b_bf16_speaker_hardcases_split_nonmajor-corrected-gold-a100-loaderfix-20260828.json` | seriesa16 | tuned | 133 | 93 | 69.9% |
| `distill_eval__qwen35_35b_a3b_bf16_speaker_hardcases_split_nonmajor-corrected-gold-a100-loaderfix-20260828.json` | seriesd3 | base | 162 | 99 | 61.1% |
| `distill_eval__qwen35_35b_a3b_bf16_speaker_hardcases_split_nonmajor-corrected-gold-a100-loaderfix-20260828.json` | seriesd3 | tuned | 162 | 105 | 64.8% |
| `distill_eval__qwen35_35b_a3b_bf16_speaker_hardcases_split_nonmajor-corrected-gold-a100-loaderfix-20260828.json` | setcx18 | base | 88 | 67 | 76.1% |
| `distill_eval__qwen35_35b_a3b_bf16_speaker_hardcases_split_nonmajor-corrected-gold-a100-loaderfix-20260828.json` | setcx18 | tuned | 88 | 63 | 71.6% |
| `distill_eval__qwen35_35b_a3b_bf16_speaker_longcontext_tophalf_5epoch-corrected-gold-a100-20260827.json` | seriesa16 | base | 133 | 82 | 61.7% |
| `distill_eval__qwen35_35b_a3b_bf16_speaker_longcontext_tophalf_5epoch-corrected-gold-a100-20260827.json` | seriesa16 | tuned | 133 | 82 | 61.7% |
| `distill_eval__qwen35_35b_a3b_bf16_speaker_longcontext_tophalf_5epoch-corrected-gold-a100-20260827.json` | seriesd3 | base | 162 | 99 | 61.1% |
| `distill_eval__qwen35_35b_a3b_bf16_speaker_longcontext_tophalf_5epoch-corrected-gold-a100-20260827.json` | seriesd3 | tuned | 162 | 99 | 61.1% |
| `distill_eval__qwen35_35b_a3b_bf16_speaker_longcontext_tophalf_5epoch-corrected-gold-a100-20260827.json` | setcx18 | base | 88 | 67 | 76.1% |
| `distill_eval__qwen35_35b_a3b_bf16_speaker_longcontext_tophalf_5epoch-corrected-gold-a100-20260827.json` | setcx18 | tuned | 88 | 67 | 76.1% |
| `distill_eval__qwen35_35b_a3b_bf16_speaker_longcontext_tophalf_5epoch-corrected-gold-a100-loaderfix-20260828.json` | seriesa16 | base | 133 | 82 | 61.7% |
| `distill_eval__qwen35_35b_a3b_bf16_speaker_longcontext_tophalf_5epoch-corrected-gold-a100-loaderfix-20260828.json` | seriesa16 | tuned | 133 | 30 | 22.6% |
| `distill_eval__qwen35_35b_a3b_bf16_speaker_longcontext_tophalf_5epoch-corrected-gold-a100-loaderfix-20260828.json` | seriesd3 | base | 162 | 99 | 61.1% |
| `distill_eval__qwen35_35b_a3b_bf16_speaker_longcontext_tophalf_5epoch-corrected-gold-a100-loaderfix-20260828.json` | seriesd3 | tuned | 162 | 46 | 28.4% |
| `distill_eval__qwen35_35b_a3b_bf16_speaker_longcontext_tophalf_5epoch-corrected-gold-a100-loaderfix-20260828.json` | setcx18 | base | 88 | 67 | 76.1% |
| `distill_eval__qwen35_35b_a3b_bf16_speaker_longcontext_tophalf_5epoch-corrected-gold-a100-loaderfix-20260828.json` | setcx18 | tuned | 88 | 22 | 25.0% |
| `distill_eval__qwen35_9b_bf16_author_heldout_balanced-corrected-gold-production-off-diagnostic-a6000-20260901.json` | seriesa16 | base | 133 | 60 | 45.1% |
| `distill_eval__qwen35_9b_bf16_author_heldout_balanced-corrected-gold-production-off-diagnostic-a6000-20260901.json` | seriesa16 | tuned | 133 | 70 | 52.6% |
| `distill_eval__qwen35_9b_bf16_author_heldout_balanced-corrected-gold-production-off-diagnostic-a6000-20260901.json` | seriesd3 | base | 162 | 49 | 30.2% |
| `distill_eval__qwen35_9b_bf16_author_heldout_balanced-corrected-gold-production-off-diagnostic-a6000-20260901.json` | seriesd3 | tuned | 162 | 54 | 33.3% |
| `distill_eval__qwen35_9b_bf16_author_heldout_balanced-corrected-gold-production-off-diagnostic-a6000-20260901.json` | setcx18 | base | 88 | 57 | 64.8% |
| `distill_eval__qwen35_9b_bf16_author_heldout_balanced-corrected-gold-production-off-diagnostic-a6000-20260901.json` | setcx18 | tuned | 88 | 53 | 60.2% |
| `distill_eval__qwen35_9b_bf16_speaker_hardcases_split_nonmajor-corrected-gold-production-off-diagnostic-a6000-20260901.json` | seriesa16 | base | 133 | 60 | 45.1% |
| `distill_eval__qwen35_9b_bf16_speaker_hardcases_split_nonmajor-corrected-gold-production-off-diagnostic-a6000-20260901.json` | seriesa16 | tuned | 133 | 73 | 54.9% |
| `distill_eval__qwen35_9b_bf16_speaker_hardcases_split_nonmajor-corrected-gold-production-off-diagnostic-a6000-20260901.json` | seriesd3 | base | 162 | 49 | 30.2% |
| `distill_eval__qwen35_9b_bf16_speaker_hardcases_split_nonmajor-corrected-gold-production-off-diagnostic-a6000-20260901.json` | seriesd3 | tuned | 162 | 61 | 37.7% |
| `distill_eval__qwen35_9b_bf16_speaker_hardcases_split_nonmajor-corrected-gold-production-off-diagnostic-a6000-20260901.json` | setcx18 | base | 88 | 57 | 64.8% |
| `distill_eval__qwen35_9b_bf16_speaker_hardcases_split_nonmajor-corrected-gold-production-off-diagnostic-a6000-20260901.json` | setcx18 | tuned | 88 | 52 | 59.1% |
| `distill_eval__qwen35_9b_bf16_speaker_longcontext_tophalf_5epoch-corrected-gold-production-off-diagnostic-a6000-20260901.json` | seriesa16 | base | 133 | 60 | 45.1% |
| `distill_eval__qwen35_9b_bf16_speaker_longcontext_tophalf_5epoch-corrected-gold-production-off-diagnostic-a6000-20260901.json` | seriesa16 | tuned | 133 | 68 | 51.1% |
| `distill_eval__qwen35_9b_bf16_speaker_longcontext_tophalf_5epoch-corrected-gold-production-off-diagnostic-a6000-20260901.json` | seriesd3 | base | 162 | 49 | 30.2% |
| `distill_eval__qwen35_9b_bf16_speaker_longcontext_tophalf_5epoch-corrected-gold-production-off-diagnostic-a6000-20260901.json` | seriesd3 | tuned | 162 | 53 | 32.7% |
| `distill_eval__qwen35_9b_bf16_speaker_longcontext_tophalf_5epoch-corrected-gold-production-off-diagnostic-a6000-20260901.json` | setcx18 | base | 88 | 57 | 64.8% |
| `distill_eval__qwen35_9b_bf16_speaker_longcontext_tophalf_5epoch-corrected-gold-production-off-diagnostic-a6000-20260901.json` | setcx18 | tuned | 88 | 51 | 58.0% |
| `distill_eval__qwen38-27b-bf16-author-balanced-lr2e5-r16-1epoch-h100-20260902.json` | seriesa16 | base | 133 | 96 | 72.2% |
| `distill_eval__qwen38-27b-bf16-author-balanced-lr2e5-r16-1epoch-h100-20260902.json` | seriesa16 | tuned | 133 | 101 | 75.9% |
| `distill_eval__qwen38-27b-bf16-author-balanced-lr2e5-r16-1epoch-h100-20260902.json` | seriesd3 | base | 162 | 110 | 67.9% |
| `distill_eval__qwen38-27b-bf16-author-balanced-lr2e5-r16-1epoch-h100-20260902.json` | seriesd3 | tuned | 162 | 103 | 63.6% |
| `distill_eval__qwen38-27b-bf16-author-balanced-lr2e5-r16-1epoch-h100-20260902.json` | setcx18 | base | 88 | 66 | 75.0% |
| `distill_eval__qwen38-27b-bf16-author-balanced-lr2e5-r16-1epoch-h100-20260902.json` | setcx18 | tuned | 88 | 64 | 72.7% |
| `distill_eval__qwen38-h100-smoke-accelerated-20260901.json` | seriesa16 | base | 3 | 0 | 0.0% |
| `distill_eval__qwen38-h100-smoke-accelerated-20260901.json` | seriesa16 | tuned | 3 | 0 | 0.0% |
| `distill_eval__qwen38-h100-smoke-accelerated-20260901.json` | seriesd3 | base | 2 | 0 | 0.0% |
| `distill_eval__qwen38-h100-smoke-accelerated-20260901.json` | seriesd3 | tuned | 2 | 0 | 0.0% |
| `distill_eval__qwen38-h100-smoke-accelerated-20260901.json` | setcx18 | base | 1 | 0 | 0.0% |
| `distill_eval__qwen38-h100-smoke-accelerated-20260901.json` | setcx18 | tuned | 1 | 0 | 0.0% |
| `distill_eval__qwen38-h100-smoke-kernels-20260901.json` | seriesa16 | base | 3 | 0 | 0.0% |
| `distill_eval__qwen38-h100-smoke-kernels-20260901.json` | seriesa16 | tuned | 3 | 0 | 0.0% |
| `distill_eval__qwen38-h100-smoke-kernels-20260901.json` | seriesd3 | base | 2 | 0 | 0.0% |
| `distill_eval__qwen38-h100-smoke-kernels-20260901.json` | seriesd3 | tuned | 2 | 0 | 0.0% |
| `distill_eval__qwen38-h100-smoke-kernels-20260901.json` | setcx18 | base | 1 | 0 | 0.0% |
| `distill_eval__qwen38-h100-smoke-kernels-20260901.json` | setcx18 | tuned | 1 | 0 | 0.0% |
| `distill_eval__qwen38-multientry-thinking-off-full-a100-20260901.json` | seriesa16 | base | 133 | 96 | 72.2% |
| `distill_eval__qwen38-multientry-thinking-off-full-a100-20260901.json` | seriesa16 | tuned | 133 | 88 | 66.2% |
| `distill_eval__qwen38-multientry-thinking-off-full-a100-20260901.json` | seriesd3 | base | 162 | 109 | 67.3% |
| `distill_eval__qwen38-multientry-thinking-off-full-a100-20260901.json` | seriesd3 | tuned | 162 | 76 | 46.9% |
| `distill_eval__qwen38-multientry-thinking-off-full-a100-20260901.json` | setcx18 | base | 88 | 67 | 76.1% |
| `distill_eval__qwen38-multientry-thinking-off-full-a100-20260901.json` | setcx18 | tuned | 88 | 54 | 61.4% |
| `distill_eval__qwen38-multientry-thinking-off-n10-a100-20260831.json` | seriesa16 | base | 10 | 10 | 100.0% |
| `distill_eval__qwen38-multientry-thinking-off-n10-a100-20260831.json` | seriesa16 | tuned | 10 | 10 | 100.0% |
| `distill_eval__qwen38-multientry-thinking-off-n10-a100-20260831.json` | seriesd3 | base | 10 | 8 | 80.0% |
| `distill_eval__qwen38-multientry-thinking-off-n10-a100-20260831.json` | seriesd3 | tuned | 10 | 0 | 0.0% |
| `distill_eval__qwen38-multientry-thinking-off-n10-a100-20260831.json` | setcx18 | base | 10 | 9 | 90.0% |
| `distill_eval__qwen38-multientry-thinking-off-n10-a100-20260831.json` | setcx18 | tuned | 10 | 9 | 90.0% |
| `distill_eval__qwen38-nf4-heldout-one_pass-setcx18-tnr2-20260904.json` | setcx18 | base | 88 | 64 | 72.7% |
| `distill_eval__qwen38-nf4-heldout-one_pass-setcx18-tnr2-20260904.json` | setcx18 | tuned | 88 | 68 | 77.3% |
| `distill_eval__qwen38-nf4-heldout-stage1_only-setcx18-tnr2-20260904.json` | setcx18 | base | 88 | 0 | 0.0% |
| `distill_eval__qwen38-nf4-heldout-stage1_only-setcx18-tnr2-20260904.json` | setcx18 | tuned | 88 | 0 | 0.0% |
| `distill_eval__qwen38-ratio-mix75-tnr0-20260904.json` | setcx18 | base | 88 | 64 | 72.7% |
| `distill_eval__qwen38-ratio-mix75-tnr0-20260904.json` | setcx18 | tuned | 88 | 70 | 79.5% |
| `distill_eval__qwen38-ratio-task4k-tnr0-20260904.json` | setcx18 | base | 88 | 64 | 72.7% |
| `distill_eval__qwen38-ratio-task4k-tnr0-20260904.json` | setcx18 | tuned | 88 | 61 | 69.3% |
| `distill_eval__qwen38_27b_bf16_author_balanced_r32_lr2e5_1epoch-corrected-gold-a100-20260901.json` | seriesa16 | base | 133 | 95 | 71.4% |
| `distill_eval__qwen38_27b_bf16_author_balanced_r32_lr2e5_1epoch-corrected-gold-a100-20260901.json` | seriesa16 | tuned | 133 | 98 | 73.7% |
| `distill_eval__qwen38_27b_bf16_author_balanced_r32_lr2e5_1epoch-corrected-gold-a100-20260901.json` | seriesd3 | base | 162 | 109 | 67.3% |
| `distill_eval__qwen38_27b_bf16_author_balanced_r32_lr2e5_1epoch-corrected-gold-a100-20260901.json` | seriesd3 | tuned | 162 | 106 | 65.4% |
| `distill_eval__qwen38_27b_bf16_author_balanced_r32_lr2e5_1epoch-corrected-gold-a100-20260901.json` | setcx18 | base | 88 | 65 | 73.9% |
| `distill_eval__qwen38_27b_bf16_author_balanced_r32_lr2e5_1epoch-corrected-gold-a100-20260901.json` | setcx18 | tuned | 88 | 65 | 73.9% |
| `distill_eval__qwen38_27b_bf16_author_balanced_r4_lr2e5_1epoch-corrected-gold-a100-20260901.json` | seriesa16 | base | 133 | 95 | 71.4% |
| `distill_eval__qwen38_27b_bf16_author_balanced_r4_lr2e5_1epoch-corrected-gold-a100-20260901.json` | seriesa16 | tuned | 133 | 101 | 75.9% |
| `distill_eval__qwen38_27b_bf16_author_balanced_r4_lr2e5_1epoch-corrected-gold-a100-20260901.json` | seriesd3 | base | 162 | 109 | 67.3% |
| `distill_eval__qwen38_27b_bf16_author_balanced_r4_lr2e5_1epoch-corrected-gold-a100-20260901.json` | seriesd3 | tuned | 162 | 101 | 62.3% |
| `distill_eval__qwen38_27b_bf16_author_balanced_r4_lr2e5_1epoch-corrected-gold-a100-20260901.json` | setcx18 | base | 88 | 65 | 73.9% |
| `distill_eval__qwen38_27b_bf16_author_balanced_r4_lr2e5_1epoch-corrected-gold-a100-20260901.json` | setcx18 | tuned | 88 | 63 | 71.6% |
| `distill_eval__qwen38_27b_bf16_author_balanced_r8_lr2e5_1epoch-corrected-gold-a100-20260901.json` | seriesa16 | base | 133 | 95 | 71.4% |
| `distill_eval__qwen38_27b_bf16_author_balanced_r8_lr2e5_1epoch-corrected-gold-a100-20260901.json` | seriesa16 | tuned | 133 | 103 | 77.4% |
| `distill_eval__qwen38_27b_bf16_author_balanced_r8_lr2e5_1epoch-corrected-gold-a100-20260901.json` | seriesd3 | base | 162 | 109 | 67.3% |
| `distill_eval__qwen38_27b_bf16_author_balanced_r8_lr2e5_1epoch-corrected-gold-a100-20260901.json` | seriesd3 | tuned | 162 | 107 | 66.0% |
| `distill_eval__qwen38_27b_bf16_author_balanced_r8_lr2e5_1epoch-corrected-gold-a100-20260901.json` | setcx18 | base | 88 | 65 | 73.9% |
| `distill_eval__qwen38_27b_bf16_author_balanced_r8_lr2e5_1epoch-corrected-gold-a100-20260901.json` | setcx18 | tuned | 88 | 62 | 70.5% |
| `distill_eval__qwen38_27b_bf16_hybrid_r16_lr1e5_1epoch-corrected-gold-a100-20260901.json` | seriesa16 | base | 133 | 95 | 71.4% |
| `distill_eval__qwen38_27b_bf16_hybrid_r16_lr1e5_1epoch-corrected-gold-a100-20260901.json` | seriesa16 | tuned | 133 | 103 | 77.4% |
| `distill_eval__qwen38_27b_bf16_hybrid_r16_lr1e5_1epoch-corrected-gold-a100-20260901.json` | seriesd3 | base | 162 | 109 | 67.3% |
| `distill_eval__qwen38_27b_bf16_hybrid_r16_lr1e5_1epoch-corrected-gold-a100-20260901.json` | seriesd3 | tuned | 162 | 109 | 67.3% |
| `distill_eval__qwen38_27b_bf16_hybrid_r16_lr1e5_1epoch-corrected-gold-a100-20260901.json` | setcx18 | base | 88 | 65 | 73.9% |
| `distill_eval__qwen38_27b_bf16_hybrid_r16_lr1e5_1epoch-corrected-gold-a100-20260901.json` | setcx18 | tuned | 88 | 61 | 69.3% |
| `distill_eval__qwen38_27b_bf16_hybrid_r16_lr2e5_2epoch-corrected-gold-a100-20260901.json` | seriesa16 | base | 133 | 95 | 71.4% |
| `distill_eval__qwen38_27b_bf16_hybrid_r16_lr2e5_2epoch-corrected-gold-a100-20260901.json` | seriesa16 | tuned | 133 | 102 | 76.7% |
| `distill_eval__qwen38_27b_bf16_hybrid_r16_lr2e5_2epoch-corrected-gold-a100-20260901.json` | seriesd3 | base | 162 | 109 | 67.3% |
| `distill_eval__qwen38_27b_bf16_hybrid_r16_lr2e5_2epoch-corrected-gold-a100-20260901.json` | seriesd3 | tuned | 162 | 105 | 64.8% |
| `distill_eval__qwen38_27b_bf16_hybrid_r16_lr2e5_2epoch-corrected-gold-a100-20260901.json` | setcx18 | base | 88 | 65 | 73.9% |
| `distill_eval__qwen38_27b_bf16_hybrid_r16_lr2e5_2epoch-corrected-gold-a100-20260901.json` | setcx18 | tuned | 88 | 62 | 70.5% |
| `distill_eval__qwen38_27b_bf16_hybrid_rank32_lr2e5_1epoch-corrected-gold-a100-20260901.json` | seriesa16 | base | 133 | 95 | 71.4% |
| `distill_eval__qwen38_27b_bf16_hybrid_rank32_lr2e5_1epoch-corrected-gold-a100-20260901.json` | seriesa16 | tuned | 133 | 98 | 73.7% |
| `distill_eval__qwen38_27b_bf16_hybrid_rank32_lr2e5_1epoch-corrected-gold-a100-20260901.json` | seriesd3 | base | 162 | 109 | 67.3% |
| `distill_eval__qwen38_27b_bf16_hybrid_rank32_lr2e5_1epoch-corrected-gold-a100-20260901.json` | seriesd3 | tuned | 162 | 114 | 70.4% |
| `distill_eval__qwen38_27b_bf16_hybrid_rank32_lr2e5_1epoch-corrected-gold-a100-20260901.json` | setcx18 | base | 88 | 65 | 73.9% |
| `distill_eval__qwen38_27b_bf16_hybrid_rank32_lr2e5_1epoch-corrected-gold-a100-20260901.json` | setcx18 | tuned | 88 | 67 | 76.1% |
| `distill_eval__qwen38_27b_bf16_origin_author_balanced_lr2e5_1epoch-corrected-gold-a100-20260831.json` | seriesa16 | base | 133 | 95 | 71.4% |
| `distill_eval__qwen38_27b_bf16_origin_author_balanced_lr2e5_1epoch-corrected-gold-a100-20260831.json` | seriesa16 | tuned | 133 | 102 | 76.7% |
| `distill_eval__qwen38_27b_bf16_origin_author_balanced_lr2e5_1epoch-corrected-gold-a100-20260831.json` | seriesd3 | base | 162 | 109 | 67.3% |
| `distill_eval__qwen38_27b_bf16_origin_author_balanced_lr2e5_1epoch-corrected-gold-a100-20260831.json` | seriesd3 | tuned | 162 | 108 | 66.7% |
| `distill_eval__qwen38_27b_bf16_origin_author_balanced_lr2e5_1epoch-corrected-gold-a100-20260831.json` | setcx18 | base | 88 | 65 | 73.9% |
| `distill_eval__qwen38_27b_bf16_origin_author_balanced_lr2e5_1epoch-corrected-gold-a100-20260831.json` | setcx18 | tuned | 88 | 63 | 71.6% |
| `distill_eval__qwen38_27b_bf16_origin_author_balanced_lr2e5_1epoch-diagnostic-off-h100-20260904.json` | seriesa16 | base | 133 | 95 | 71.4% |
| `distill_eval__qwen38_27b_bf16_origin_author_balanced_lr2e5_1epoch-diagnostic-off-h100-20260904.json` | seriesa16 | tuned | 133 | 102 | 76.7% |
| `distill_eval__qwen38_27b_bf16_origin_author_balanced_lr2e5_1epoch-diagnostic-off-h100-20260904.json` | seriesd3 | base | 162 | 109 | 67.3% |
| `distill_eval__qwen38_27b_bf16_origin_author_balanced_lr2e5_1epoch-diagnostic-off-h100-20260904.json` | seriesd3 | tuned | 162 | 108 | 66.7% |
| `distill_eval__qwen38_27b_bf16_origin_author_balanced_lr2e5_1epoch-diagnostic-off-h100-20260904.json` | setcx18 | base | 88 | 66 | 75.0% |
| `distill_eval__qwen38_27b_bf16_origin_author_balanced_lr2e5_1epoch-diagnostic-off-h100-20260904.json` | setcx18 | tuned | 88 | 63 | 71.6% |
| `distill_eval__qwen38_27b_bf16_origin_hybrid_targets_lr2e5_1epoch-corrected-gold-a100-20260831.json` | seriesa16 | base | 133 | 95 | 71.4% |
| `distill_eval__qwen38_27b_bf16_origin_hybrid_targets_lr2e5_1epoch-corrected-gold-a100-20260831.json` | seriesa16 | tuned | 133 | 97 | 72.9% |
| `distill_eval__qwen38_27b_bf16_origin_hybrid_targets_lr2e5_1epoch-corrected-gold-a100-20260831.json` | seriesd3 | base | 162 | 109 | 67.3% |
| `distill_eval__qwen38_27b_bf16_origin_hybrid_targets_lr2e5_1epoch-corrected-gold-a100-20260831.json` | seriesd3 | tuned | 162 | 107 | 66.0% |
| `distill_eval__qwen38_27b_bf16_origin_hybrid_targets_lr2e5_1epoch-corrected-gold-a100-20260831.json` | setcx18 | base | 88 | 65 | 73.9% |
| `distill_eval__qwen38_27b_bf16_origin_hybrid_targets_lr2e5_1epoch-corrected-gold-a100-20260831.json` | setcx18 | tuned | 88 | 67 | 76.1% |
| `distill_eval__qwen38_27b_bf16_origin_hybrid_targets_lr2e5_1epoch-diagnostic-off-h100-20260904.json` | seriesa16 | base | 133 | 96 | 72.2% |
| `distill_eval__qwen38_27b_bf16_origin_hybrid_targets_lr2e5_1epoch-diagnostic-off-h100-20260904.json` | seriesa16 | tuned | 133 | 98 | 73.7% |
| `distill_eval__qwen38_27b_bf16_origin_hybrid_targets_lr2e5_1epoch-diagnostic-off-h100-20260904.json` | seriesd3 | base | 162 | 111 | 68.5% |
| `distill_eval__qwen38_27b_bf16_origin_hybrid_targets_lr2e5_1epoch-diagnostic-off-h100-20260904.json` | seriesd3 | tuned | 162 | 107 | 66.0% |
| `distill_eval__qwen38_27b_bf16_origin_hybrid_targets_lr2e5_1epoch-diagnostic-off-h100-20260904.json` | setcx18 | base | 88 | 66 | 75.0% |
| `distill_eval__qwen38_27b_bf16_origin_hybrid_targets_lr2e5_1epoch-diagnostic-off-h100-20260904.json` | setcx18 | tuned | 88 | 66 | 75.0% |
| `distill_eval__qwen38_27b_fp8_author_balanced_multientry25_lr2e5_1epoch-fp8-corrected-gold-a100-20260830.json` | seriesa16 | base | 133 | 96 | 72.2% |
| `distill_eval__qwen38_27b_fp8_author_balanced_multientry25_lr2e5_1epoch-fp8-corrected-gold-a100-20260830.json` | seriesa16 | tuned | 133 | 88 | 66.2% |
| `distill_eval__qwen38_27b_fp8_author_balanced_multientry25_lr2e5_1epoch-fp8-corrected-gold-a100-20260830.json` | seriesd3 | base | 162 | 109 | 67.3% |
| `distill_eval__qwen38_27b_fp8_author_balanced_multientry25_lr2e5_1epoch-fp8-corrected-gold-a100-20260830.json` | seriesd3 | tuned | 162 | 76 | 46.9% |
| `distill_eval__qwen38_27b_fp8_author_balanced_multientry25_lr2e5_1epoch-fp8-corrected-gold-a100-20260830.json` | setcx18 | base | 88 | 67 | 76.1% |
| `distill_eval__qwen38_27b_fp8_author_balanced_multientry25_lr2e5_1epoch-fp8-corrected-gold-a100-20260830.json` | setcx18 | tuned | 88 | 54 | 61.4% |
| `distill_eval__qwen38_27b_fp8_author_heldout_balanced-diagnostic-off-h100-20260904.json` | seriesa16 | base | 133 | 0 | 0.0% |
| `distill_eval__qwen38_27b_fp8_author_heldout_balanced-diagnostic-off-h100-20260904.json` | seriesa16 | tuned | 133 | 0 | 0.0% |
| `distill_eval__qwen38_27b_fp8_author_heldout_balanced-diagnostic-off-h100-20260904.json` | seriesd3 | base | 162 | 0 | 0.0% |
| `distill_eval__qwen38_27b_fp8_author_heldout_balanced-diagnostic-off-h100-20260904.json` | seriesd3 | tuned | 162 | 0 | 0.0% |
| `distill_eval__qwen38_27b_fp8_author_heldout_balanced-diagnostic-off-h100-20260904.json` | setcx18 | base | 88 | 0 | 0.0% |
| `distill_eval__qwen38_27b_fp8_author_heldout_balanced-diagnostic-off-h100-20260904.json` | setcx18 | tuned | 88 | 0 | 0.0% |
| `distill_eval__qwen38_27b_fp8_author_heldout_balanced-fp8-corrected-gold-a100-loaderfix-20260829.json` | seriesa16 | base | 133 | 96 | 72.2% |
| `distill_eval__qwen38_27b_fp8_author_heldout_balanced-fp8-corrected-gold-a100-loaderfix-20260829.json` | seriesa16 | tuned | 133 | 96 | 72.2% |
| `distill_eval__qwen38_27b_fp8_author_heldout_balanced-fp8-corrected-gold-a100-loaderfix-20260829.json` | seriesd3 | base | 162 | 109 | 67.3% |
| `distill_eval__qwen38_27b_fp8_author_heldout_balanced-fp8-corrected-gold-a100-loaderfix-20260829.json` | seriesd3 | tuned | 162 | 91 | 56.2% |
| `distill_eval__qwen38_27b_fp8_author_heldout_balanced-fp8-corrected-gold-a100-loaderfix-20260829.json` | setcx18 | base | 88 | 67 | 76.1% |
| `distill_eval__qwen38_27b_fp8_author_heldout_balanced-fp8-corrected-gold-a100-loaderfix-20260829.json` | setcx18 | tuned | 88 | 66 | 75.0% |
| `distill_eval__qwen38_27b_fp8_author_heldout_balanced_lr2e5_1epoch-diagnostic-off-h100-20260904.json` | seriesa16 | base | 133 | 0 | 0.0% |
| `distill_eval__qwen38_27b_fp8_author_heldout_balanced_lr2e5_1epoch-diagnostic-off-h100-20260904.json` | seriesa16 | tuned | 133 | 0 | 0.0% |
| `distill_eval__qwen38_27b_fp8_author_heldout_balanced_lr2e5_1epoch-diagnostic-off-h100-20260904.json` | seriesd3 | base | 162 | 0 | 0.0% |
| `distill_eval__qwen38_27b_fp8_author_heldout_balanced_lr2e5_1epoch-diagnostic-off-h100-20260904.json` | seriesd3 | tuned | 162 | 0 | 0.0% |
| `distill_eval__qwen38_27b_fp8_author_heldout_balanced_lr2e5_1epoch-diagnostic-off-h100-20260904.json` | setcx18 | base | 88 | 0 | 0.0% |
| `distill_eval__qwen38_27b_fp8_author_heldout_balanced_lr2e5_1epoch-diagnostic-off-h100-20260904.json` | setcx18 | tuned | 88 | 0 | 0.0% |
| `distill_eval__qwen38_27b_fp8_author_heldout_balanced_lr2e5_1epoch-fp8-corrected-gold-a100-20260830.json` | seriesa16 | base | 133 | 96 | 72.2% |
| `distill_eval__qwen38_27b_fp8_author_heldout_balanced_lr2e5_1epoch-fp8-corrected-gold-a100-20260830.json` | seriesa16 | tuned | 133 | 101 | 75.9% |
| `distill_eval__qwen38_27b_fp8_author_heldout_balanced_lr2e5_1epoch-fp8-corrected-gold-a100-20260830.json` | seriesd3 | base | 162 | 109 | 67.3% |
| `distill_eval__qwen38_27b_fp8_author_heldout_balanced_lr2e5_1epoch-fp8-corrected-gold-a100-20260830.json` | seriesd3 | tuned | 162 | 105 | 64.8% |
| `distill_eval__qwen38_27b_fp8_author_heldout_balanced_lr2e5_1epoch-fp8-corrected-gold-a100-20260830.json` | setcx18 | base | 88 | 67 | 76.1% |
| `distill_eval__qwen38_27b_fp8_author_heldout_balanced_lr2e5_1epoch-fp8-corrected-gold-a100-20260830.json` | setcx18 | tuned | 88 | 66 | 75.0% |
| `distill_eval__qwen38_27b_nf4_author_heldout_balanced-corrected-gold-a6000-loaderfix-20260829.json` | seriesa16 | base | 133 | 96 | 72.2% |
| `distill_eval__qwen38_27b_nf4_author_heldout_balanced-corrected-gold-a6000-loaderfix-20260829.json` | seriesa16 | tuned | 133 | 106 | 79.7% |
| `distill_eval__qwen38_27b_nf4_author_heldout_balanced-corrected-gold-a6000-loaderfix-20260829.json` | seriesd3 | base | 162 | 101 | 62.3% |
| `distill_eval__qwen38_27b_nf4_author_heldout_balanced-corrected-gold-a6000-loaderfix-20260829.json` | seriesd3 | tuned | 162 | 102 | 63.0% |
| `distill_eval__qwen38_27b_nf4_author_heldout_balanced-corrected-gold-a6000-loaderfix-20260829.json` | setcx18 | base | 88 | 64 | 72.7% |
| `distill_eval__qwen38_27b_nf4_author_heldout_balanced-corrected-gold-a6000-loaderfix-20260829.json` | setcx18 | tuned | 88 | 68 | 77.3% |
| `distill_eval__qwen38_27b_nf4_speaker_hardcases_split_nonmajor-corrected-gold-a6000-loaderfix-20260829.json` | seriesa16 | base | 133 | 96 | 72.2% |
| `distill_eval__qwen38_27b_nf4_speaker_hardcases_split_nonmajor-corrected-gold-a6000-loaderfix-20260829.json` | seriesa16 | tuned | 133 | 95 | 71.4% |
| `distill_eval__qwen38_27b_nf4_speaker_hardcases_split_nonmajor-corrected-gold-a6000-loaderfix-20260829.json` | seriesd3 | base | 162 | 101 | 62.3% |
| `distill_eval__qwen38_27b_nf4_speaker_hardcases_split_nonmajor-corrected-gold-a6000-loaderfix-20260829.json` | seriesd3 | tuned | 162 | 93 | 57.4% |
| `distill_eval__qwen38_27b_nf4_speaker_hardcases_split_nonmajor-corrected-gold-a6000-loaderfix-20260829.json` | setcx18 | base | 88 | 64 | 72.7% |
| `distill_eval__qwen38_27b_nf4_speaker_hardcases_split_nonmajor-corrected-gold-a6000-loaderfix-20260829.json` | setcx18 | tuned | 88 | 62 | 70.5% |
| `distill_eval__qwen38_27b_nf4_speaker_hardcases_split_nonmajor-diagnostic-off-h100-20260904.json` | seriesa16 | base | 133 | 96 | 72.2% |
| `distill_eval__qwen38_27b_nf4_speaker_hardcases_split_nonmajor-diagnostic-off-h100-20260904.json` | seriesa16 | tuned | 133 | 95 | 71.4% |
| `distill_eval__qwen38_27b_nf4_speaker_hardcases_split_nonmajor-diagnostic-off-h100-20260904.json` | seriesd3 | base | 162 | 100 | 61.7% |
| `distill_eval__qwen38_27b_nf4_speaker_hardcases_split_nonmajor-diagnostic-off-h100-20260904.json` | seriesd3 | tuned | 162 | 89 | 54.9% |
| `distill_eval__qwen38_27b_nf4_speaker_hardcases_split_nonmajor-diagnostic-off-h100-20260904.json` | setcx18 | base | 88 | 65 | 73.9% |
| `distill_eval__qwen38_27b_nf4_speaker_hardcases_split_nonmajor-diagnostic-off-h100-20260904.json` | setcx18 | tuned | 88 | 63 | 71.6% |
| `distill_eval__qwen38_27b_nf4_speaker_hardcases_split_nonmajor-fp8-corrected-gold-a100-loaderfix-20260829.json` | seriesa16 | base | 133 | 96 | 72.2% |
| `distill_eval__qwen38_27b_nf4_speaker_hardcases_split_nonmajor-fp8-corrected-gold-a100-loaderfix-20260829.json` | seriesa16 | tuned | 133 | 96 | 72.2% |
| `distill_eval__qwen38_27b_nf4_speaker_hardcases_split_nonmajor-fp8-corrected-gold-a100-loaderfix-20260829.json` | seriesd3 | base | 162 | 109 | 67.3% |
| `distill_eval__qwen38_27b_nf4_speaker_hardcases_split_nonmajor-fp8-corrected-gold-a100-loaderfix-20260829.json` | seriesd3 | tuned | 162 | 104 | 64.2% |
| `distill_eval__qwen38_27b_nf4_speaker_hardcases_split_nonmajor-fp8-corrected-gold-a100-loaderfix-20260829.json` | setcx18 | base | 88 | 67 | 76.1% |
| `distill_eval__qwen38_27b_nf4_speaker_hardcases_split_nonmajor-fp8-corrected-gold-a100-loaderfix-20260829.json` | setcx18 | tuned | 88 | 63 | 71.6% |
| `distill_eval__qwen38_27b_nf4_speaker_longcontext_tophalf_5epoch-corrected-gold-a6000-loaderfix-20260829.json` | seriesa16 | base | 133 | 96 | 72.2% |
| `distill_eval__qwen38_27b_nf4_speaker_longcontext_tophalf_5epoch-corrected-gold-a6000-loaderfix-20260829.json` | seriesa16 | tuned | 133 | 93 | 69.9% |
| `distill_eval__qwen38_27b_nf4_speaker_longcontext_tophalf_5epoch-corrected-gold-a6000-loaderfix-20260829.json` | seriesd3 | base | 162 | 101 | 62.3% |
| `distill_eval__qwen38_27b_nf4_speaker_longcontext_tophalf_5epoch-corrected-gold-a6000-loaderfix-20260829.json` | seriesd3 | tuned | 162 | 110 | 67.9% |
| `distill_eval__qwen38_27b_nf4_speaker_longcontext_tophalf_5epoch-corrected-gold-a6000-loaderfix-20260829.json` | setcx18 | base | 88 | 64 | 72.7% |
| `distill_eval__qwen38_27b_nf4_speaker_longcontext_tophalf_5epoch-corrected-gold-a6000-loaderfix-20260829.json` | setcx18 | tuned | 88 | 68 | 77.3% |
| `distill_eval__qwen38_27b_nf4_speaker_longcontext_tophalf_5epoch-diagnostic-off-h100-20260904.json` | seriesa16 | base | 133 | 95 | 71.4% |
| `distill_eval__qwen38_27b_nf4_speaker_longcontext_tophalf_5epoch-diagnostic-off-h100-20260904.json` | seriesa16 | tuned | 133 | 95 | 71.4% |
| `distill_eval__qwen38_27b_nf4_speaker_longcontext_tophalf_5epoch-diagnostic-off-h100-20260904.json` | seriesd3 | base | 162 | 100 | 61.7% |
| `distill_eval__qwen38_27b_nf4_speaker_longcontext_tophalf_5epoch-diagnostic-off-h100-20260904.json` | seriesd3 | tuned | 162 | 108 | 66.7% |
| `distill_eval__qwen38_27b_nf4_speaker_longcontext_tophalf_5epoch-diagnostic-off-h100-20260904.json` | setcx18 | base | 88 | 65 | 73.9% |
| `distill_eval__qwen38_27b_nf4_speaker_longcontext_tophalf_5epoch-diagnostic-off-h100-20260904.json` | setcx18 | tuned | 88 | 68 | 77.3% |
| `distill_eval__qwen38_27b_nf4_speaker_longcontext_tophalf_5epoch-fp8-corrected-gold-a100-loaderfix-20260829.json` | seriesa16 | base | 133 | 96 | 72.2% |
| `distill_eval__qwen38_27b_nf4_speaker_longcontext_tophalf_5epoch-fp8-corrected-gold-a100-loaderfix-20260829.json` | seriesa16 | tuned | 133 | 100 | 75.2% |
| `distill_eval__qwen38_27b_nf4_speaker_longcontext_tophalf_5epoch-fp8-corrected-gold-a100-loaderfix-20260829.json` | seriesd3 | base | 162 | 109 | 67.3% |
| `distill_eval__qwen38_27b_nf4_speaker_longcontext_tophalf_5epoch-fp8-corrected-gold-a100-loaderfix-20260829.json` | seriesd3 | tuned | 162 | 103 | 63.6% |
| `distill_eval__qwen38_27b_nf4_speaker_longcontext_tophalf_5epoch-fp8-corrected-gold-a100-loaderfix-20260829.json` | setcx18 | base | 88 | 67 | 76.1% |
| `distill_eval__qwen38_27b_nf4_speaker_longcontext_tophalf_5epoch-fp8-corrected-gold-a100-loaderfix-20260829.json` | setcx18 | tuned | 88 | 68 | 77.3% |
| `distill_eval__qwen38_27b_unsloth_bnb4_origin_author_balanced_lr2e5_r16_1epoch-corrected-gold-a100-20260902.json` | seriesa16 | base | 133 | 94 | 70.7% |
| `distill_eval__qwen38_27b_unsloth_bnb4_origin_author_balanced_lr2e5_r16_1epoch-corrected-gold-a100-20260902.json` | seriesa16 | tuned | 133 | 98 | 73.7% |
| `distill_eval__qwen38_27b_unsloth_bnb4_origin_author_balanced_lr2e5_r16_1epoch-corrected-gold-a100-20260902.json` | seriesd3 | base | 162 | 99 | 61.1% |
| `distill_eval__qwen38_27b_unsloth_bnb4_origin_author_balanced_lr2e5_r16_1epoch-corrected-gold-a100-20260902.json` | seriesd3 | tuned | 162 | 95 | 58.6% |
| `distill_eval__qwen38_27b_unsloth_bnb4_origin_author_balanced_lr2e5_r16_1epoch-corrected-gold-a100-20260902.json` | setcx18 | base | 88 | 65 | 73.9% |
| `distill_eval__qwen38_27b_unsloth_bnb4_origin_author_balanced_lr2e5_r16_1epoch-corrected-gold-a100-20260902.json` | setcx18 | tuned | 88 | 59 | 67.0% |
| `distill_eval__rank-seed-control-r16-seed20260904-h100-20260904.json` | seriesa16 | base | 133 | 69 | 51.9% |
| `distill_eval__rank-seed-control-r16-seed20260904-h100-20260904.json` | seriesa16 | tuned | 133 | 68 | 51.1% |
| `distill_eval__rank-seed-control-r16-seed20260904-h100-20260904.json` | seriesd3 | base | 162 | 63 | 38.9% |
| `distill_eval__rank-seed-control-r16-seed20260904-h100-20260904.json` | seriesd3 | tuned | 162 | 62 | 38.3% |
| `distill_eval__rank-seed-control-r16-seed20260904-h100-20260904.json` | setcx18 | base | 88 | 54 | 61.4% |
| `distill_eval__rank-seed-control-r16-seed20260904-h100-20260904.json` | setcx18 | tuned | 88 | 61 | 69.3% |
| `distill_eval__rank-seed-control-r16-seed20260905-h100-20260904.json` | seriesa16 | base | 133 | 69 | 51.9% |
| `distill_eval__rank-seed-control-r16-seed20260905-h100-20260904.json` | seriesa16 | tuned | 133 | 73 | 54.9% |
| `distill_eval__rank-seed-control-r16-seed20260905-h100-20260904.json` | seriesd3 | base | 162 | 63 | 38.9% |
| `distill_eval__rank-seed-control-r16-seed20260905-h100-20260904.json` | seriesd3 | tuned | 162 | 67 | 41.4% |
| `distill_eval__rank-seed-control-r16-seed20260905-h100-20260904.json` | setcx18 | base | 88 | 54 | 61.4% |
| `distill_eval__rank-seed-control-r16-seed20260905-h100-20260904.json` | setcx18 | tuned | 88 | 62 | 70.5% |
| `distill_eval__rank-seed-control-r16-seed20260906-h100-20260904.json` | seriesa16 | base | 133 | 69 | 51.9% |
| `distill_eval__rank-seed-control-r16-seed20260906-h100-20260904.json` | seriesa16 | tuned | 133 | 67 | 50.4% |
| `distill_eval__rank-seed-control-r16-seed20260906-h100-20260904.json` | seriesd3 | base | 162 | 63 | 38.9% |
| `distill_eval__rank-seed-control-r16-seed20260906-h100-20260904.json` | seriesd3 | tuned | 162 | 67 | 41.4% |
| `distill_eval__rank-seed-control-r16-seed20260906-h100-20260904.json` | setcx18 | base | 88 | 54 | 61.4% |
| `distill_eval__rank-seed-control-r16-seed20260906-h100-20260904.json` | setcx18 | tuned | 88 | 60 | 68.2% |
| `distill_eval__rank-seed-control-r32-seed20260904-h100-20260904.json` | seriesa16 | base | 133 | 69 | 51.9% |
| `distill_eval__rank-seed-control-r32-seed20260904-h100-20260904.json` | seriesa16 | tuned | 133 | 70 | 52.6% |
| `distill_eval__rank-seed-control-r32-seed20260904-h100-20260904.json` | seriesd3 | base | 162 | 63 | 38.9% |
| `distill_eval__rank-seed-control-r32-seed20260904-h100-20260904.json` | seriesd3 | tuned | 162 | 71 | 43.8% |
| `distill_eval__rank-seed-control-r32-seed20260904-h100-20260904.json` | setcx18 | base | 88 | 54 | 61.4% |
| `distill_eval__rank-seed-control-r32-seed20260904-h100-20260904.json` | setcx18 | tuned | 88 | 61 | 69.3% |
| `distill_eval__rank-seed-control-r8-seed20260904-h100-20260904.json` | seriesa16 | base | 133 | 69 | 51.9% |
| `distill_eval__rank-seed-control-r8-seed20260904-h100-20260904.json` | seriesa16 | tuned | 133 | 72 | 54.1% |
| `distill_eval__rank-seed-control-r8-seed20260904-h100-20260904.json` | seriesd3 | base | 162 | 63 | 38.9% |
| `distill_eval__rank-seed-control-r8-seed20260904-h100-20260904.json` | seriesd3 | tuned | 162 | 57 | 35.2% |
| `distill_eval__rank-seed-control-r8-seed20260904-h100-20260904.json` | setcx18 | base | 88 | 54 | 61.4% |
| `distill_eval__rank-seed-control-r8-seed20260904-h100-20260904.json` | setcx18 | tuned | 88 | 65 | 73.9% |
| `distill_eval__rank-seed-control-r8-seed20260905-h100-20260904.json` | seriesa16 | base | 133 | 69 | 51.9% |
| `distill_eval__rank-seed-control-r8-seed20260905-h100-20260904.json` | seriesa16 | tuned | 133 | 76 | 57.1% |
| `distill_eval__rank-seed-control-r8-seed20260905-h100-20260904.json` | seriesd3 | base | 162 | 63 | 38.9% |
| `distill_eval__rank-seed-control-r8-seed20260905-h100-20260904.json` | seriesd3 | tuned | 162 | 51 | 31.5% |
| `distill_eval__rank-seed-control-r8-seed20260905-h100-20260904.json` | setcx18 | base | 88 | 54 | 61.4% |
| `distill_eval__rank-seed-control-r8-seed20260905-h100-20260904.json` | setcx18 | tuned | 88 | 64 | 72.7% |
| `distill_eval__rank-seed-control-r8-seed20260906-h100-20260904.json` | seriesa16 | base | 133 | 69 | 51.9% |
| `distill_eval__rank-seed-control-r8-seed20260906-h100-20260904.json` | seriesa16 | tuned | 133 | 66 | 49.6% |
| `distill_eval__rank-seed-control-r8-seed20260906-h100-20260904.json` | seriesd3 | base | 162 | 63 | 38.9% |
| `distill_eval__rank-seed-control-r8-seed20260906-h100-20260904.json` | seriesd3 | tuned | 162 | 59 | 36.4% |
| `distill_eval__rank-seed-control-r8-seed20260906-h100-20260904.json` | setcx18 | base | 88 | 54 | 61.4% |
| `distill_eval__rank-seed-control-r8-seed20260906-h100-20260904.json` | setcx18 | tuned | 88 | 59 | 67.0% |
| `distill_eval__thunder-a6000-cheapa.json` | seriesb03 | base | 385 | 265 | 68.8% |
| `distill_eval__thunder-a6000-cheapa.json` | seriesb03 | tuned | 385 | 263 | 68.3% |
| `distill_eval__thunder-a6000-cheapa.json` | seriesd3 | base | 162 | 65 | 40.1% |
| `distill_eval__thunder-a6000-cheapa.json` | seriesd3 | tuned | 162 | 74 | 45.7% |
| `distill_eval__thunder-a6000-distill.json` | seriesa16 | base | 133 | 67 | 50.4% |
| `distill_eval__thunder-a6000-distill.json` | seriesa16 | tuned | 133 | 83 | 62.4% |
| `distill_eval__thunder-a6000-distill.json` | seriesb03 | base | 385 | 265 | 68.8% |
| `distill_eval__thunder-a6000-distill.json` | seriesb03 | tuned | 385 | 302 | 78.4% |
| `distill_eval__thunder-a6000-distill.json` | seriesd3 | base | 162 | 65 | 40.1% |
| `distill_eval__thunder-a6000-distill.json` | seriesd3 | tuned | 162 | 99 | 61.1% |
| `distill_eval__thunder-a6000-distill.json` | setcx18 | base | 92 | 66 | 71.7% |
| `distill_eval__thunder-a6000-distill.json` | setcx18 | tuned | 92 | 69 | 75.0% |
| `grammar_constraint__seriesa16__mistralai__magistral-small__local-llamacpp.json` | seriesa16 | open-free | 139 | 74 | 53.2% |
| `grammar_constraint__seriesa16__mistralai__magistral-small__local-llamacpp.json` | seriesa16 | open-grammar | 139 | 72 | 51.8% |
| `grammar_constraint__seriesa16__mistralai__magistral-small__local-llamacpp.json` | seriesa16 | oracle-free | 139 | 81 | 58.3% |
| `grammar_constraint__seriesa16__mistralai__magistral-small__local-llamacpp.json` | seriesa16 | oracle-grammar | 139 | 92 | 66.2% |
| `grammar_constraint__seriesa16__qwen__qwen3.8-27b__qwen38-fp8-author-balanced-grammar-a100-20260830.json` | seriesa16 | open-free | 139 | 85 | 61.2% |
| `grammar_constraint__seriesa16__qwen__qwen3.8-27b__qwen38-fp8-author-balanced-grammar-a100-20260830.json` | seriesa16 | open-grammar | 139 | 82 | 59.0% |
| `grammar_constraint__seriesa16__qwen__qwen3.8-27b__qwen38-fp8-author-balanced-grammar-a100-20260830.json` | seriesa16 | oracle-free | 139 | 107 | 77.0% |
| `grammar_constraint__seriesa16__qwen__qwen3.8-27b__qwen38-fp8-author-balanced-grammar-a100-20260830.json` | seriesa16 | oracle-grammar | 139 | 110 | 79.1% |
| `grammar_constraint__seriesb03__qwen__qwen3-14b__local-llamacpp.json` | seriesb03 | open-free | 396 | 248 | 62.6% |
| `grammar_constraint__seriesb03__qwen__qwen3-14b__local-llamacpp.json` | seriesb03 | open-grammar | 396 | 248 | 62.6% |
| `grammar_constraint__seriesb03__qwen__qwen3-14b__local-llamacpp.json` | seriesb03 | oracle-free | 396 | 294 | 74.2% |
| `grammar_constraint__seriesb03__qwen__qwen3-14b__local-llamacpp.json` | seriesb03 | oracle-grammar | 396 | 304 | 76.8% |
| `grammar_constraint__seriesd3__qwen__qwen3-14b__local-llamacpp.json` | seriesd3 | open-free | 162 | 77 | 47.5% |
| `grammar_constraint__seriesd3__qwen__qwen3-14b__local-llamacpp.json` | seriesd3 | open-grammar | 162 | 75 | 46.3% |
| `grammar_constraint__seriesd3__qwen__qwen3-14b__local-llamacpp.json` | seriesd3 | oracle-free | 162 | 84 | 51.9% |
| `grammar_constraint__seriesd3__qwen__qwen3-14b__local-llamacpp.json` | seriesd3 | oracle-grammar | 162 | 83 | 51.2% |
| `grammar_constraint__setcx18__qwen__qwen3-14b__local-llamacpp.json` | setcx18 | open-free | 99 | 66 | 66.7% |
| `grammar_constraint__setcx18__qwen__qwen3-14b__local-llamacpp.json` | setcx18 | open-grammar | 99 | 65 | 65.7% |
| `grammar_constraint__setcx18__qwen__qwen3-14b__local-llamacpp.json` | setcx18 | oracle-free | 99 | 73 | 73.7% |
| `grammar_constraint__setcx18__qwen__qwen3-14b__local-llamacpp.json` | setcx18 | oracle-grammar | 99 | 74 | 74.7% |
| `joint_scene__seriesa16__llama-3.3-70b__thunder-a6000-70b.json` | seriesa16 | independent | 139 | 83 | 59.7% |
| `joint_scene__seriesa16__llama-3.3-70b__thunder-a6000-70b.json` | seriesa16 | joint-chrono | 139 | 81 | 58.3% |
| `joint_scene__seriesa16__llama-3.3-70b__thunder-a6000-70b.json` | seriesa16 | joint-shuffled | 139 | 61 | 43.9% |
| `joint_scene__seriesa16__qwen__qwen3-14b__local-llamacpp.json` | seriesa16 | independent | 139 | 72 | 51.8% |
| `joint_scene__seriesa16__qwen__qwen3-14b__local-llamacpp.json` | seriesa16 | joint-chrono | 139 | 66 | 47.5% |
| `joint_scene__seriesa16__qwen__qwen3-14b__local-llamacpp.json` | seriesa16 | joint-shuffled | 139 | 68 | 48.9% |
| `joint_scene__seriesb03__llama-3.3-70b__thunder-a6000-70b.json` | seriesb03 | independent | 400 | 286 | 71.5% |
| `joint_scene__seriesb03__llama-3.3-70b__thunder-a6000-70b.json` | seriesb03 | joint-chrono | 400 | 253 | 63.2% |
| `joint_scene__seriesb03__llama-3.3-70b__thunder-a6000-70b.json` | seriesb03 | joint-shuffled | 400 | 191 | 47.8% |
| `joint_scene__seriesb03__qwen__qwen3-14b__local-llamacpp.json` | seriesb03 | independent | 400 | 242 | 60.5% |
| `joint_scene__seriesb03__qwen__qwen3-14b__local-llamacpp.json` | seriesb03 | joint-chrono | 400 | 228 | 57.0% |
| `joint_scene__seriesb03__qwen__qwen3-14b__local-llamacpp.json` | seriesb03 | joint-shuffled | 400 | 201 | 50.2% |
| `joint_scene__seriesd3__llama-3.3-70b__thunder-a6000-70b.json` | seriesd3 | independent | 162 | 96 | 59.3% |
| `joint_scene__seriesd3__llama-3.3-70b__thunder-a6000-70b.json` | seriesd3 | joint-chrono | 162 | 113 | 69.8% |
| `joint_scene__seriesd3__llama-3.3-70b__thunder-a6000-70b.json` | seriesd3 | joint-shuffled | 162 | 71 | 43.8% |
| `joint_scene__seriesd3__qwen__qwen3-14b__local-llamacpp.json` | seriesd3 | independent | 162 | 79 | 48.8% |
| `joint_scene__seriesd3__qwen__qwen3-14b__local-llamacpp.json` | seriesd3 | joint-chrono | 162 | 74 | 45.7% |
| `joint_scene__seriesd3__qwen__qwen3-14b__local-llamacpp.json` | seriesd3 | joint-shuffled | 162 | 74 | 45.7% |
| `joint_scene__setcx18__llama-3.3-70b__thunder-a6000-70b.json` | setcx18 | independent | 99 | 76 | 76.8% |
| `joint_scene__setcx18__llama-3.3-70b__thunder-a6000-70b.json` | setcx18 | joint-chrono | 99 | 66 | 66.7% |
| `joint_scene__setcx18__llama-3.3-70b__thunder-a6000-70b.json` | setcx18 | joint-shuffled | 99 | 58 | 58.6% |
| `joint_scene__setcx18__qwen__qwen3-14b__local-llamacpp.json` | setcx18 | independent | 99 | 61 | 61.6% |
| `joint_scene__setcx18__qwen__qwen3-14b__local-llamacpp.json` | setcx18 | joint-chrono | 99 | 54 | 54.5% |
| `joint_scene__setcx18__qwen__qwen3-14b__local-llamacpp.json` | setcx18 | joint-shuffled | 99 | 54 | 54.5% |
| `lora_serving_eval__cloud-alldata.json` | seriesa16 | base | 133 | 66 | 49.6% |
| `lora_serving_eval__cloud-alldata.json` | seriesa16 | lora | 133 | 86 | 64.7% |
| `lora_serving_eval__cloud-alldata.json` | seriesb03 | base | 385 | 248 | 64.4% |
| `lora_serving_eval__cloud-alldata.json` | seriesb03 | lora | 385 | 292 | 75.8% |
| `lora_serving_eval__cloud-alldata.json` | seriesd3 | base | 162 | 74 | 45.7% |
| `lora_serving_eval__cloud-alldata.json` | seriesd3 | lora | 162 | 89 | 54.9% |
| `lora_serving_eval__cloud-alldata.json` | setcx18 | base | 92 | 65 | 70.7% |
| `lora_serving_eval__cloud-alldata.json` | setcx18 | lora | 92 | 62 | 67.4% |
| `lora_serving_eval__cloud-curve-25.json` | seriesb03 | base | 385 | 248 | 64.4% |
| `lora_serving_eval__cloud-curve-25.json` | seriesb03 | lora | 385 | 262 | 68.1% |
| `lora_serving_eval__cloud-curve-50.json` | seriesb03 | base | 385 | 248 | 64.4% |
| `lora_serving_eval__cloud-curve-50.json` | seriesb03 | lora | 385 | 280 | 72.7% |
| `lora_serving_eval__cloud-curve-75.json` | seriesb03 | base | 385 | 248 | 64.4% |
| `lora_serving_eval__cloud-curve-75.json` | seriesb03 | lora | 385 | 295 | 76.6% |
| `lora_serving_eval__deepseek-v4-pro-api-cleangold-batch25-thinking-low-8k-michel2_full-20260917.json` | seriesa16 | base | 133 | 129 | 97.0% |
| `lora_serving_eval__deepseek-v4-pro-api-cleangold-batch25-thinking-low-8k-michel2_full-20260917.json` | seriesb03 | base | 385 | 372 | 96.6% |
| `lora_serving_eval__deepseek-v4-pro-api-cleangold-batch25-thinking-low-8k-michel2_full-20260917.json` | seriesd3 | base | 162 | 152 | 93.8% |
| `lora_serving_eval__deepseek-v4-pro-api-cleangold-batch25-thinking-low-8k-michel2_full-20260917.json` | setcx18 | base | 88 | 80 | 90.9% |
| `lora_serving_eval__deepseek-v4-pro-api-cleangold-batch25-thinking-off-michel-20260917.json` | seriesa16 | base | 133 | 121 | 91.0% |
| `lora_serving_eval__deepseek-v4-pro-api-cleangold-batch25-thinking-off-michel-20260917.json` | seriesb03 | base | 385 | 356 | 92.5% |
| `lora_serving_eval__deepseek-v4-pro-api-cleangold-batch25-thinking-off-michel-20260917.json` | seriesd3 | base | 162 | 153 | 94.4% |
| `lora_serving_eval__deepseek-v4-pro-api-cleangold-batch25-thinking-off-michel-20260917.json` | setcx18 | base | 88 | 75 | 85.2% |
| `lora_serving_eval__deepseek-v4-pro-api-cleangold-batch25-thinking-off-michel2-20260917.json` | seriesa16 | base | 133 | 126 | 94.7% |
| `lora_serving_eval__deepseek-v4-pro-api-cleangold-batch25-thinking-off-michel2-20260917.json` | seriesb03 | base | 385 | 361 | 93.8% |
| `lora_serving_eval__deepseek-v4-pro-api-cleangold-batch25-thinking-off-michel2-20260917.json` | seriesd3 | base | 162 | 155 | 95.7% |
| `lora_serving_eval__deepseek-v4-pro-api-cleangold-batch25-thinking-off-michel2-20260917.json` | setcx18 | base | 88 | 74 | 84.1% |
| `lora_serving_eval__deepseek-v4-pro-api-cleangold-batch25-thinking-off-michel2_full-20260917.json` | seriesa16 | base | 133 | 127 | 95.5% |
| `lora_serving_eval__deepseek-v4-pro-api-cleangold-batch25-thinking-off-michel2_full-20260917.json` | seriesb03 | base | 385 | 373 | 96.9% |
| `lora_serving_eval__deepseek-v4-pro-api-cleangold-batch25-thinking-off-michel2_full-20260917.json` | seriesd3 | base | 162 | 155 | 95.7% |
| `lora_serving_eval__deepseek-v4-pro-api-cleangold-batch25-thinking-off-michel2_full-20260917.json` | setcx18 | base | 88 | 74 | 84.1% |
| `lora_serving_eval__deepseek-v4-pro-api-cleangold-batch25-thinking-off-michel2_shot-20260917.json` | seriesa16 | base | 133 | 123 | 92.5% |
| `lora_serving_eval__deepseek-v4-pro-api-cleangold-batch25-thinking-off-michel2_shot-20260917.json` | seriesb03 | base | 385 | 367 | 95.3% |
| `lora_serving_eval__deepseek-v4-pro-api-cleangold-batch25-thinking-off-michel2_shot-20260917.json` | seriesd3 | base | 162 | 157 | 96.9% |
| `lora_serving_eval__deepseek-v4-pro-api-cleangold-batch25-thinking-off-michel2_shot-20260917.json` | setcx18 | base | 88 | 73 | 83.0% |
| `lora_serving_eval__gemma4-12b-hardcases-a6000-gold-schema-checked-20260911.json` | seriesa16 | base | 133 | 52 | 39.1% |
| `lora_serving_eval__gemma4-12b-hardcases-a6000-gold-schema-checked-20260911.json` | seriesa16 | lora | 133 | 60 | 45.1% |
| `lora_serving_eval__gemma4-12b-hardcases-a6000-gold-schema-checked-20260911.json` | seriesb03 | base | 385 | 208 | 54.0% |
| `lora_serving_eval__gemma4-12b-hardcases-a6000-gold-schema-checked-20260911.json` | seriesb03 | lora | 385 | 218 | 56.6% |
| `lora_serving_eval__gemma4-12b-hardcases-a6000-gold-schema-checked-20260911.json` | seriesd3 | base | 162 | 42 | 25.9% |
| `lora_serving_eval__gemma4-12b-hardcases-a6000-gold-schema-checked-20260911.json` | seriesd3 | lora | 162 | 54 | 33.3% |
| `lora_serving_eval__gemma4-12b-hardcases-a6000-gold-schema-checked-20260911.json` | setcx18 | base | 88 | 47 | 53.4% |
| `lora_serving_eval__gemma4-12b-hardcases-a6000-gold-schema-checked-20260911.json` | setcx18 | lora | 88 | 49 | 55.7% |
| `lora_serving_eval__gemma4-12b-longcontext-a6000-gold-schema-checked-20260911.json` | seriesa16 | base | 133 | 52 | 39.1% |
| `lora_serving_eval__gemma4-12b-longcontext-a6000-gold-schema-checked-20260911.json` | seriesa16 | lora | 133 | 61 | 45.9% |
| `lora_serving_eval__gemma4-12b-longcontext-a6000-gold-schema-checked-20260911.json` | seriesb03 | base | 385 | 208 | 54.0% |
| `lora_serving_eval__gemma4-12b-longcontext-a6000-gold-schema-checked-20260911.json` | seriesb03 | lora | 385 | 200 | 51.9% |
| `lora_serving_eval__gemma4-12b-longcontext-a6000-gold-schema-checked-20260911.json` | seriesd3 | base | 162 | 42 | 25.9% |
| `lora_serving_eval__gemma4-12b-longcontext-a6000-gold-schema-checked-20260911.json` | seriesd3 | lora | 162 | 53 | 32.7% |
| `lora_serving_eval__gemma4-12b-longcontext-a6000-gold-schema-checked-20260911.json` | setcx18 | base | 88 | 47 | 53.4% |
| `lora_serving_eval__gemma4-12b-longcontext-a6000-gold-schema-checked-20260911.json` | setcx18 | lora | 88 | 47 | 53.4% |
| `lora_serving_eval__gemma4-12b-qatbase-multin-tnr0-gold-verified-20260910.json` | seriesa16 | base | 133 | 61 | 45.9% |
| `lora_serving_eval__gemma4-12b-qatbase-multin-tnr0-gold-verified-20260910.json` | seriesa16 | lora | 133 | 70 | 52.6% |
| `lora_serving_eval__gemma4-12b-qatbase-multin-tnr0-gold-verified-20260910.json` | seriesb03 | base | 385 | 220 | 57.1% |
| `lora_serving_eval__gemma4-12b-qatbase-multin-tnr0-gold-verified-20260910.json` | seriesb03 | lora | 385 | 259 | 67.3% |
| `lora_serving_eval__gemma4-12b-qatbase-multin-tnr0-gold-verified-20260910.json` | seriesd3 | base | 162 | 59 | 36.4% |
| `lora_serving_eval__gemma4-12b-qatbase-multin-tnr0-gold-verified-20260910.json` | seriesd3 | lora | 162 | 62 | 38.3% |
| `lora_serving_eval__gemma4-12b-qatbase-multin-tnr0-gold-verified-20260910.json` | setcx18 | base | 88 | 49 | 55.7% |
| `lora_serving_eval__gemma4-12b-qatbase-multin-tnr0-gold-verified-20260910.json` | setcx18 | lora | 88 | 51 | 58.0% |
| `lora_serving_eval__gemma4-12b-qatbase-real-multin-tnr2-gold-verified-20260910.json` | seriesa16 | base | 133 | 59 | 44.4% |
| `lora_serving_eval__gemma4-12b-qatbase-real-multin-tnr2-gold-verified-20260910.json` | seriesa16 | lora | 133 | 75 | 56.4% |
| `lora_serving_eval__gemma4-12b-qatbase-real-multin-tnr2-gold-verified-20260910.json` | seriesb03 | base | 385 | 214 | 55.6% |
| `lora_serving_eval__gemma4-12b-qatbase-real-multin-tnr2-gold-verified-20260910.json` | seriesb03 | lora | 385 | 258 | 67.0% |
| `lora_serving_eval__gemma4-12b-qatbase-real-multin-tnr2-gold-verified-20260910.json` | seriesd3 | base | 162 | 52 | 32.1% |
| `lora_serving_eval__gemma4-12b-qatbase-real-multin-tnr2-gold-verified-20260910.json` | seriesd3 | lora | 162 | 58 | 35.8% |
| `lora_serving_eval__gemma4-12b-qatbase-real-multin-tnr2-gold-verified-20260910.json` | setcx18 | base | 88 | 46 | 52.3% |
| `lora_serving_eval__gemma4-12b-qatbase-real-multin-tnr2-gold-verified-20260910.json` | setcx18 | lora | 88 | 51 | 58.0% |
| `lora_serving_eval__gemma4-12b-task4k-a6000-gold-schema-checked-20260911.json` | seriesa16 | base | 133 | 52 | 39.1% |
| `lora_serving_eval__gemma4-12b-task4k-a6000-gold-schema-checked-20260911.json` | seriesa16 | lora | 133 | 67 | 50.4% |
| `lora_serving_eval__gemma4-12b-task4k-a6000-gold-schema-checked-20260911.json` | seriesb03 | base | 385 | 208 | 54.0% |
| `lora_serving_eval__gemma4-12b-task4k-a6000-gold-schema-checked-20260911.json` | seriesb03 | lora | 385 | 230 | 59.7% |
| `lora_serving_eval__gemma4-12b-task4k-a6000-gold-schema-checked-20260911.json` | seriesd3 | base | 162 | 42 | 25.9% |
| `lora_serving_eval__gemma4-12b-task4k-a6000-gold-schema-checked-20260911.json` | seriesd3 | lora | 162 | 47 | 29.0% |
| `lora_serving_eval__gemma4-12b-task4k-a6000-gold-schema-checked-20260911.json` | setcx18 | base | 88 | 47 | 53.4% |
| `lora_serving_eval__gemma4-12b-task4k-a6000-gold-schema-checked-20260911.json` | setcx18 | lora | 88 | 46 | 52.3% |
| `lora_serving_eval__gemma4-12b-w25-earlyread-w20-tnr4-20260925.json` | seriesa16 | base | 40 | 32 | 80.0% |
| `lora_serving_eval__gemma4-12b-w25-earlyread-w20-tnr4-20260925.json` | seriesa16 | lora | 40 | 33 | 82.5% |
| `lora_serving_eval__gemma4-12b-w25-earlyread-w20-tnr4-20260925.json` | seriesb03 | base | 66 | 63 | 95.5% |
| `lora_serving_eval__gemma4-12b-w25-earlyread-w20-tnr4-20260925.json` | seriesb03 | lora | 66 | 64 | 97.0% |
| `lora_serving_eval__gemma4-12b-w25-earlyread-w20-tnr4-20260925.json` | seriesd3 | base | 39 | 34 | 87.2% |
| `lora_serving_eval__gemma4-12b-w25-earlyread-w20-tnr4-20260925.json` | seriesd3 | lora | 39 | 29 | 74.4% |
| `lora_serving_eval__gemma4-12b-w25-earlyread-w20-tnr4-20260925.json` | setcx18 | base | 31 | 24 | 77.4% |
| `lora_serving_eval__gemma4-12b-w25-earlyread-w20-tnr4-20260925.json` | setcx18 | lora | 31 | 24 | 77.4% |
| `lora_serving_eval__gemma4-author-balanced-r16-schema-checked-20260911.json` | seriesa16 | base | 133 | 52 | 39.1% |
| `lora_serving_eval__gemma4-author-balanced-r16-schema-checked-20260911.json` | seriesa16 | lora | 133 | 62 | 46.6% |
| `lora_serving_eval__gemma4-author-balanced-r16-schema-checked-20260911.json` | seriesb03 | base | 385 | 208 | 54.0% |
| `lora_serving_eval__gemma4-author-balanced-r16-schema-checked-20260911.json` | seriesb03 | lora | 385 | 264 | 68.6% |
| `lora_serving_eval__gemma4-author-balanced-r16-schema-checked-20260911.json` | seriesd3 | base | 162 | 42 | 25.9% |
| `lora_serving_eval__gemma4-author-balanced-r16-schema-checked-20260911.json` | seriesd3 | lora | 162 | 50 | 30.9% |
| `lora_serving_eval__gemma4-author-balanced-r16-schema-checked-20260911.json` | setcx18 | base | 88 | 47 | 53.4% |
| `lora_serving_eval__gemma4-author-balanced-r16-schema-checked-20260911.json` | setcx18 | lora | 88 | 52 | 59.1% |
| `lora_serving_eval__gemma4-author-balanced-r32-lr1e-4-schema-checked-20260911.json` | seriesa16 | base | 133 | 52 | 39.1% |
| `lora_serving_eval__gemma4-author-balanced-r32-lr1e-4-schema-checked-20260911.json` | seriesa16 | lora | 133 | 71 | 53.4% |
| `lora_serving_eval__gemma4-author-balanced-r32-lr1e-4-schema-checked-20260911.json` | seriesb03 | base | 385 | 208 | 54.0% |
| `lora_serving_eval__gemma4-author-balanced-r32-lr1e-4-schema-checked-20260911.json` | seriesb03 | lora | 385 | 242 | 62.9% |
| `lora_serving_eval__gemma4-author-balanced-r32-lr1e-4-schema-checked-20260911.json` | seriesd3 | base | 162 | 42 | 25.9% |
| `lora_serving_eval__gemma4-author-balanced-r32-lr1e-4-schema-checked-20260911.json` | seriesd3 | lora | 162 | 49 | 30.2% |
| `lora_serving_eval__gemma4-author-balanced-r32-lr1e-4-schema-checked-20260911.json` | setcx18 | base | 88 | 47 | 53.4% |
| `lora_serving_eval__gemma4-author-balanced-r32-lr1e-4-schema-checked-20260911.json` | setcx18 | lora | 88 | 53 | 60.2% |
| `lora_serving_eval__gemma4-author-balanced-r32-lr1e-4-seed2-schema-checked-20260911.json` | seriesa16 | base | 133 | 52 | 39.1% |
| `lora_serving_eval__gemma4-author-balanced-r32-lr1e-4-seed2-schema-checked-20260911.json` | seriesa16 | lora | 133 | 67 | 50.4% |
| `lora_serving_eval__gemma4-author-balanced-r32-lr1e-4-seed2-schema-checked-20260911.json` | seriesb03 | base | 385 | 208 | 54.0% |
| `lora_serving_eval__gemma4-author-balanced-r32-lr1e-4-seed2-schema-checked-20260911.json` | seriesb03 | lora | 385 | 249 | 64.7% |
| `lora_serving_eval__gemma4-author-balanced-r32-lr1e-4-seed2-schema-checked-20260911.json` | seriesd3 | base | 162 | 42 | 25.9% |
| `lora_serving_eval__gemma4-author-balanced-r32-lr1e-4-seed2-schema-checked-20260911.json` | seriesd3 | lora | 162 | 56 | 34.6% |
| `lora_serving_eval__gemma4-author-balanced-r32-lr1e-4-seed2-schema-checked-20260911.json` | setcx18 | base | 88 | 47 | 53.4% |
| `lora_serving_eval__gemma4-author-balanced-r32-lr1e-4-seed2-schema-checked-20260911.json` | setcx18 | lora | 88 | 51 | 58.0% |
| `lora_serving_eval__gemma4-author-balanced-r8-schema-checked-20260911.json` | seriesa16 | base | 133 | 52 | 39.1% |
| `lora_serving_eval__gemma4-author-balanced-r8-schema-checked-20260911.json` | seriesa16 | lora | 133 | 70 | 52.6% |
| `lora_serving_eval__gemma4-author-balanced-r8-schema-checked-20260911.json` | seriesb03 | base | 385 | 208 | 54.0% |
| `lora_serving_eval__gemma4-author-balanced-r8-schema-checked-20260911.json` | seriesb03 | lora | 385 | 259 | 67.3% |
| `lora_serving_eval__gemma4-author-balanced-r8-schema-checked-20260911.json` | seriesd3 | base | 162 | 44 | 27.2% |
| `lora_serving_eval__gemma4-author-balanced-r8-schema-checked-20260911.json` | seriesd3 | lora | 162 | 53 | 32.7% |
| `lora_serving_eval__gemma4-author-balanced-r8-schema-checked-20260911.json` | setcx18 | base | 88 | 48 | 54.5% |
| `lora_serving_eval__gemma4-author-balanced-r8-schema-checked-20260911.json` | setcx18 | lora | 88 | 53 | 60.2% |
| `lora_serving_eval__gemma4-author-balanced-r8-seed2-schema-checked-20260911.json` | seriesa16 | base | 133 | 52 | 39.1% |
| `lora_serving_eval__gemma4-author-balanced-r8-seed2-schema-checked-20260911.json` | seriesa16 | lora | 133 | 63 | 47.4% |
| `lora_serving_eval__gemma4-author-balanced-r8-seed2-schema-checked-20260911.json` | seriesb03 | base | 385 | 208 | 54.0% |
| `lora_serving_eval__gemma4-author-balanced-r8-seed2-schema-checked-20260911.json` | seriesb03 | lora | 385 | 245 | 63.6% |
| `lora_serving_eval__gemma4-author-balanced-r8-seed2-schema-checked-20260911.json` | seriesd3 | base | 162 | 42 | 25.9% |
| `lora_serving_eval__gemma4-author-balanced-r8-seed2-schema-checked-20260911.json` | seriesd3 | lora | 162 | 51 | 31.5% |
| `lora_serving_eval__gemma4-author-balanced-r8-seed2-schema-checked-20260911.json` | setcx18 | base | 88 | 47 | 53.4% |
| `lora_serving_eval__gemma4-author-balanced-r8-seed2-schema-checked-20260911.json` | setcx18 | lora | 88 | 50 | 56.8% |
| `lora_serving_eval__gemma4-author-task4k-mix50-r8-schema-checked-20260911.json` | seriesa16 | base | 133 | 52 | 39.1% |
| `lora_serving_eval__gemma4-author-task4k-mix50-r8-schema-checked-20260911.json` | seriesa16 | lora | 133 | 72 | 54.1% |
| `lora_serving_eval__gemma4-author-task4k-mix50-r8-schema-checked-20260911.json` | seriesb03 | base | 385 | 208 | 54.0% |
| `lora_serving_eval__gemma4-author-task4k-mix50-r8-schema-checked-20260911.json` | seriesb03 | lora | 385 | 269 | 69.9% |
| `lora_serving_eval__gemma4-author-task4k-mix50-r8-schema-checked-20260911.json` | seriesd3 | base | 162 | 42 | 25.9% |
| `lora_serving_eval__gemma4-author-task4k-mix50-r8-schema-checked-20260911.json` | seriesd3 | lora | 162 | 49 | 30.2% |
| `lora_serving_eval__gemma4-author-task4k-mix50-r8-schema-checked-20260911.json` | setcx18 | base | 88 | 47 | 53.4% |
| `lora_serving_eval__gemma4-author-task4k-mix50-r8-schema-checked-20260911.json` | setcx18 | lora | 88 | 48 | 54.5% |
| `lora_serving_eval__gemma4-e2b-w25-earlyread-w20-tnr1-20260924.json` | seriesa16 | base | 40 | 2 | 5.0% |
| `lora_serving_eval__gemma4-e2b-w25-earlyread-w20-tnr1-20260924.json` | seriesa16 | lora | 40 | 15 | 37.5% |
| `lora_serving_eval__gemma4-e2b-w25-earlyread-w20-tnr1-20260924.json` | seriesb03 | base | 66 | 7 | 10.6% |
| `lora_serving_eval__gemma4-e2b-w25-earlyread-w20-tnr1-20260924.json` | seriesb03 | lora | 66 | 52 | 78.8% |
| `lora_serving_eval__gemma4-e2b-w25-earlyread-w20-tnr1-20260924.json` | seriesd3 | base | 39 | 4 | 10.3% |
| `lora_serving_eval__gemma4-e2b-w25-earlyread-w20-tnr1-20260924.json` | seriesd3 | lora | 39 | 14 | 35.9% |
| `lora_serving_eval__gemma4-e2b-w25-earlyread-w20-tnr1-20260924.json` | setcx18 | base | 31 | 0 | 0.0% |
| `lora_serving_eval__gemma4-e2b-w25-earlyread-w20-tnr1-20260924.json` | setcx18 | lora | 31 | 22 | 71.0% |
| `lora_serving_eval__gemma4-e4b-w25-earlyread-w20-tnr1-20260924.json` | seriesa16 | base | 40 | 13 | 32.5% |
| `lora_serving_eval__gemma4-e4b-w25-earlyread-w20-tnr1-20260924.json` | seriesa16 | lora | 40 | 26 | 65.0% |
| `lora_serving_eval__gemma4-e4b-w25-earlyread-w20-tnr1-20260924.json` | seriesb03 | base | 66 | 39 | 59.1% |
| `lora_serving_eval__gemma4-e4b-w25-earlyread-w20-tnr1-20260924.json` | seriesb03 | lora | 66 | 43 | 65.2% |
| `lora_serving_eval__gemma4-e4b-w25-earlyread-w20-tnr1-20260924.json` | seriesd3 | base | 39 | 0 | 0.0% |
| `lora_serving_eval__gemma4-e4b-w25-earlyread-w20-tnr1-20260924.json` | seriesd3 | lora | 39 | 24 | 61.5% |
| `lora_serving_eval__gemma4-e4b-w25-earlyread-w20-tnr1-20260924.json` | setcx18 | base | 31 | 7 | 22.6% |
| `lora_serving_eval__gemma4-e4b-w25-earlyread-w20-tnr1-20260924.json` | setcx18 | lora | 31 | 26 | 83.9% |
| `lora_serving_eval__gemma4-mixed-r16-schema-checked-20260911.json` | seriesa16 | base | 133 | 52 | 39.1% |
| `lora_serving_eval__gemma4-mixed-r16-schema-checked-20260911.json` | seriesa16 | lora | 133 | 58 | 43.6% |
| `lora_serving_eval__gemma4-mixed-r16-schema-checked-20260911.json` | seriesb03 | base | 385 | 208 | 54.0% |
| `lora_serving_eval__gemma4-mixed-r16-schema-checked-20260911.json` | seriesb03 | lora | 385 | 241 | 62.6% |
| `lora_serving_eval__gemma4-mixed-r16-schema-checked-20260911.json` | seriesd3 | base | 162 | 42 | 25.9% |
| `lora_serving_eval__gemma4-mixed-r16-schema-checked-20260911.json` | seriesd3 | lora | 162 | 49 | 30.2% |
| `lora_serving_eval__gemma4-mixed-r16-schema-checked-20260911.json` | setcx18 | base | 88 | 47 | 53.4% |
| `lora_serving_eval__gemma4-mixed-r16-schema-checked-20260911.json` | setcx18 | lora | 88 | 51 | 58.0% |
| `lora_serving_eval__gemma4-mixed-r16-seed2-schema-checked-20260911.json` | seriesa16 | base | 133 | 52 | 39.1% |
| `lora_serving_eval__gemma4-mixed-r16-seed2-schema-checked-20260911.json` | seriesa16 | lora | 133 | 66 | 49.6% |
| `lora_serving_eval__gemma4-mixed-r16-seed2-schema-checked-20260911.json` | seriesb03 | base | 385 | 208 | 54.0% |
| `lora_serving_eval__gemma4-mixed-r16-seed2-schema-checked-20260911.json` | seriesb03 | lora | 385 | 260 | 67.5% |
| `lora_serving_eval__gemma4-mixed-r16-seed2-schema-checked-20260911.json` | seriesd3 | base | 162 | 42 | 25.9% |
| `lora_serving_eval__gemma4-mixed-r16-seed2-schema-checked-20260911.json` | seriesd3 | lora | 162 | 50 | 30.9% |
| `lora_serving_eval__gemma4-mixed-r16-seed2-schema-checked-20260911.json` | setcx18 | base | 88 | 47 | 53.4% |
| `lora_serving_eval__gemma4-mixed-r16-seed2-schema-checked-20260911.json` | setcx18 | lora | 88 | 51 | 58.0% |
| `lora_serving_eval__gemma4-task4k-single-sep10recipe-r8-schema-checked-20260911.json` | seriesa16 | base | 133 | 52 | 39.1% |
| `lora_serving_eval__gemma4-task4k-single-sep10recipe-r8-schema-checked-20260911.json` | seriesa16 | lora | 133 | 73 | 54.9% |
| `lora_serving_eval__gemma4-task4k-single-sep10recipe-r8-schema-checked-20260911.json` | seriesb03 | base | 385 | 208 | 54.0% |
| `lora_serving_eval__gemma4-task4k-single-sep10recipe-r8-schema-checked-20260911.json` | seriesb03 | lora | 385 | 262 | 68.1% |
| `lora_serving_eval__gemma4-task4k-single-sep10recipe-r8-schema-checked-20260911.json` | seriesd3 | base | 162 | 42 | 25.9% |
| `lora_serving_eval__gemma4-task4k-single-sep10recipe-r8-schema-checked-20260911.json` | seriesd3 | lora | 162 | 43 | 26.5% |
| `lora_serving_eval__gemma4-task4k-single-sep10recipe-r8-schema-checked-20260911.json` | setcx18 | base | 88 | 47 | 53.4% |
| `lora_serving_eval__gemma4-task4k-single-sep10recipe-r8-schema-checked-20260911.json` | setcx18 | lora | 88 | 51 | 58.0% |
| `lora_serving_eval__llama33-q4km-corrected-gold-a100-20260830.json` | seriesa16 | base | 133 | 98 | 73.7% |
| `lora_serving_eval__llama33-q4km-corrected-gold-a100-20260830.json` | seriesd3 | base | 162 | 106 | 65.4% |
| `lora_serving_eval__llama33-q4km-corrected-gold-a100-20260830.json` | setcx18 | base | 88 | 68 | 77.3% |
| `lora_serving_eval__local-12h-muse-base-20260916.json` | seriesa16 | base | 133 | 108 | 81.2% |
| `lora_serving_eval__local-12h-muse-base-20260916.json` | seriesb03 | base | 385 | 334 | 86.8% |
| `lora_serving_eval__local-12h-muse-base-20260916.json` | seriesd3 | base | 162 | 117 | 72.2% |
| `lora_serving_eval__local-12h-muse-base-20260916.json` | setcx18 | base | 88 | 66 | 75.0% |
| `lora_serving_eval__local-4book-base-20260907.json` | seriesa16 | base | 133 | 67 | 50.4% |
| `lora_serving_eval__local-4book-base-20260907.json` | seriesb03 | base | 385 | 244 | 63.4% |
| `lora_serving_eval__local-4book-base-20260907.json` | seriesd3 | base | 162 | 49 | 30.2% |
| `lora_serving_eval__local-4book-base-20260907.json` | setcx18 | base | 88 | 52 | 59.1% |
| `lora_serving_eval__local-balanced-q4-20260825.json` | seriesa16 | base | 133 | 64 | 48.1% |
| `lora_serving_eval__local-balanced-q4-20260825.json` | seriesa16 | lora | 133 | 79 | 59.4% |
| `lora_serving_eval__local-balanced-q4-20260825.json` | seriesb03 | base | 385 | 245 | 63.6% |
| `lora_serving_eval__local-balanced-q4-20260825.json` | seriesb03 | lora | 385 | 302 | 78.4% |
| `lora_serving_eval__local-balanced-q4-20260825.json` | seriesd3 | base | 162 | 71 | 43.8% |
| `lora_serving_eval__local-balanced-q4-20260825.json` | seriesd3 | lora | 162 | 68 | 42.0% |
| `lora_serving_eval__local-hardcases-q4-20260825.json` | seriesa16 | base | 133 | 64 | 48.1% |
| `lora_serving_eval__local-hardcases-q4-20260825.json` | seriesa16 | lora | 133 | 83 | 62.4% |
| `lora_serving_eval__local-hardcases-q4-20260825.json` | seriesb03 | base | 385 | 245 | 63.6% |
| `lora_serving_eval__local-hardcases-q4-20260825.json` | seriesb03 | lora | 385 | 279 | 72.5% |
| `lora_serving_eval__local-hardcases-q4-20260825.json` | seriesd3 | base | 162 | 71 | 43.8% |
| `lora_serving_eval__local-hardcases-q4-20260825.json` | seriesd3 | lora | 162 | 71 | 43.8% |
| `lora_serving_eval__local-longcontext-q4-20260825.json` | seriesa16 | base | 133 | 64 | 48.1% |
| `lora_serving_eval__local-longcontext-q4-20260825.json` | seriesa16 | lora | 133 | 83 | 62.4% |
| `lora_serving_eval__local-longcontext-q4-20260825.json` | seriesb03 | base | 385 | 245 | 63.6% |
| `lora_serving_eval__local-longcontext-q4-20260825.json` | seriesb03 | lora | 385 | 300 | 77.9% |
| `lora_serving_eval__local-longcontext-q4-20260825.json` | seriesd3 | base | 162 | 71 | 43.8% |
| `lora_serving_eval__local-longcontext-q4-20260825.json` | seriesd3 | lora | 162 | 71 | 43.8% |
| `lora_serving_eval__local-rocm-lora-b2.json` | seriesa16 | base | 133 | 69 | 51.9% |
| `lora_serving_eval__local-rocm-lora-b2.json` | seriesa16 | lora | 133 | 81 | 60.9% |
| `lora_serving_eval__local-rocm-lora-b2.json` | setcx18 | base | 92 | 68 | 73.9% |
| `lora_serving_eval__local-rocm-lora-b2.json` | setcx18 | lora | 92 | 75 | 81.5% |
| `lora_serving_eval__local-rocm-lora.json` | seriesb03 | base | 385 | 307 | 79.7% |
| `lora_serving_eval__local-rocm-lora.json` | seriesb03 | lora | 385 | 323 | 83.9% |
| `lora_serving_eval__local-rocm-lora.json` | seriesd3 | base | 162 | 87 | 53.7% |
| `lora_serving_eval__local-rocm-lora.json` | seriesd3 | lora | 162 | 94 | 58.0% |
| `lora_serving_eval__local-seriesd3-diagnostic-20260907.json` | seriesd3 | base | 162 | 51 | 31.5% |
| `lora_serving_eval__mixed-shippable.json` | seriesb03 | base | 385 | 248 | 64.4% |
| `lora_serving_eval__mixed-shippable.json` | seriesb03 | lora | 385 | 309 | 80.3% |
| `lora_serving_eval__mixed-shippable.json` | seriesd3 | base | 162 | 74 | 45.7% |
| `lora_serving_eval__mixed-shippable.json` | seriesd3 | lora | 162 | 93 | 57.4% |
| `lora_serving_eval__muse-glimmer-30b-author-balanced-tplfix-a6000-gold-schema-checked-20260911.json` | seriesa16 | base | 133 | 66 | 49.6% |
| `lora_serving_eval__muse-glimmer-30b-author-balanced-tplfix-a6000-gold-schema-checked-20260911.json` | seriesa16 | lora | 133 | 0 | 0.0% |
| `lora_serving_eval__muse-glimmer-30b-author-balanced-tplfix-a6000-gold-schema-checked-20260911.json` | seriesb03 | base | 385 | 225 | 58.4% |
| `lora_serving_eval__muse-glimmer-30b-author-balanced-tplfix-a6000-gold-schema-checked-20260911.json` | seriesb03 | lora | 385 | 0 | 0.0% |
| `lora_serving_eval__muse-glimmer-30b-author-balanced-tplfix-a6000-gold-schema-checked-20260911.json` | seriesd3 | base | 162 | 75 | 46.3% |
| `lora_serving_eval__muse-glimmer-30b-author-balanced-tplfix-a6000-gold-schema-checked-20260911.json` | seriesd3 | lora | 162 | 0 | 0.0% |
| `lora_serving_eval__muse-glimmer-30b-author-balanced-tplfix-a6000-gold-schema-checked-20260911.json` | setcx18 | base | 88 | 50 | 56.8% |
| `lora_serving_eval__muse-glimmer-30b-author-balanced-tplfix-a6000-gold-schema-checked-20260911.json` | setcx18 | lora | 88 | 0 | 0.0% |
| `lora_serving_eval__muse-glimmer-30b-base-local-9070xt-product-batch25-q3-jsonschema-reasoninglow-seriesa16-20260914.json` | seriesa16 | base | 133 | 106 | 79.7% |
| `lora_serving_eval__muse-glimmer-30b-base-local-9070xt-product-batch25-q3-jsonschema-reasoninglow-seriesb03-20260914.json` | seriesb03 | base | 385 | 332 | 86.2% |
| `lora_serving_eval__muse-glimmer-30b-base-local-9070xt-product-batch25-q3-jsonschema-reasoninglow-seriesd3-20260914.json` | seriesd3 | base | 162 | 122 | 75.3% |
| `lora_serving_eval__muse-glimmer-30b-base-local-9070xt-product-batch25-q3-jsonschema-reasoninglow-setcx18-20260914.json` | setcx18 | base | 88 | 63 | 71.6% |
| `lora_serving_eval__muse-glimmer-30b-base-tnr0-product-batch25-q3-jsonschema-reasoningmedium-20260914.json` | seriesa16 | base | 133 | 109 | 82.0% |
| `lora_serving_eval__muse-glimmer-30b-base-tnr0-product-batch25-q3-jsonschema-reasoningmedium-20260914.json` | seriesb03 | base | 385 | 322 | 83.6% |
| `lora_serving_eval__muse-glimmer-30b-base-tnr0-product-batch25-q3-jsonschema-reasoningmedium-20260914.json` | seriesd3 | base | 162 | 121 | 74.7% |
| `lora_serving_eval__muse-glimmer-30b-base-tnr0-product-batch25-q3-jsonschema-reasoningmedium-20260914.json` | setcx18 | base | 88 | 67 | 76.1% |
| `lora_serving_eval__muse-glimmer-30b-base-tnr4-product-batch25-q3-jsonschema-reasoninglow-mentioned-20260914.json` | seriesa16 | base | 133 | 104 | 78.2% |
| `lora_serving_eval__muse-glimmer-30b-base-tnr4-product-batch25-q3-jsonschema-reasoninglow-mentioned-20260914.json` | seriesb03 | base | 385 | 323 | 83.9% |
| `lora_serving_eval__muse-glimmer-30b-base-tnr4-product-batch25-q3-jsonschema-reasoninglow-mentioned-20260914.json` | seriesd3 | base | 162 | 107 | 66.0% |
| `lora_serving_eval__muse-glimmer-30b-base-tnr4-product-batch25-q3-jsonschema-reasoninglow-mentioned-20260914.json` | setcx18 | base | 88 | 67 | 76.1% |
| `lora_serving_eval__muse-glimmer-30b-hardcases-a6000-gold-schema-checked-20260911.json` | seriesa16 | base | 133 | 72 | 54.1% |
| `lora_serving_eval__muse-glimmer-30b-hardcases-a6000-gold-schema-checked-20260911.json` | seriesa16 | lora | 133 | 0 | 0.0% |
| `lora_serving_eval__muse-glimmer-30b-hardcases-a6000-gold-schema-checked-20260911.json` | seriesb03 | base | 385 | 226 | 58.7% |
| `lora_serving_eval__muse-glimmer-30b-hardcases-a6000-gold-schema-checked-20260911.json` | seriesb03 | lora | 385 | 0 | 0.0% |
| `lora_serving_eval__muse-glimmer-30b-hardcases-a6000-gold-schema-checked-20260911.json` | seriesd3 | base | 162 | 77 | 47.5% |
| `lora_serving_eval__muse-glimmer-30b-hardcases-a6000-gold-schema-checked-20260911.json` | seriesd3 | lora | 162 | 0 | 0.0% |
| `lora_serving_eval__muse-glimmer-30b-hardcases-a6000-gold-schema-checked-20260911.json` | setcx18 | base | 88 | 52 | 59.1% |
| `lora_serving_eval__muse-glimmer-30b-hardcases-a6000-gold-schema-checked-20260911.json` | setcx18 | lora | 88 | 0 | 0.0% |
| `lora_serving_eval__muse-glimmer-30b-hardcases-tplfix-a6000-gold-schema-checked-20260911.json` | seriesa16 | base | 133 | 66 | 49.6% |
| `lora_serving_eval__muse-glimmer-30b-hardcases-tplfix-a6000-gold-schema-checked-20260911.json` | seriesa16 | lora | 133 | 59 | 44.4% |
| `lora_serving_eval__muse-glimmer-30b-hardcases-tplfix-a6000-gold-schema-checked-20260911.json` | seriesb03 | base | 385 | 225 | 58.4% |
| `lora_serving_eval__muse-glimmer-30b-hardcases-tplfix-a6000-gold-schema-checked-20260911.json` | seriesb03 | lora | 385 | 252 | 65.5% |
| `lora_serving_eval__muse-glimmer-30b-hardcases-tplfix-a6000-gold-schema-checked-20260911.json` | seriesd3 | base | 162 | 75 | 46.3% |
| `lora_serving_eval__muse-glimmer-30b-hardcases-tplfix-a6000-gold-schema-checked-20260911.json` | seriesd3 | lora | 162 | 48 | 29.6% |
| `lora_serving_eval__muse-glimmer-30b-hardcases-tplfix-a6000-gold-schema-checked-20260911.json` | setcx18 | base | 88 | 50 | 56.8% |
| `lora_serving_eval__muse-glimmer-30b-hardcases-tplfix-a6000-gold-schema-checked-20260911.json` | setcx18 | lora | 88 | 55 | 62.5% |
| `lora_serving_eval__muse-glimmer-30b-longcontext-a6000-gold-schema-checked-20260911.json` | seriesa16 | base | 133 | 72 | 54.1% |
| `lora_serving_eval__muse-glimmer-30b-longcontext-a6000-gold-schema-checked-20260911.json` | seriesa16 | lora | 133 | 75 | 56.4% |
| `lora_serving_eval__muse-glimmer-30b-longcontext-a6000-gold-schema-checked-20260911.json` | seriesb03 | base | 385 | 226 | 58.7% |
| `lora_serving_eval__muse-glimmer-30b-longcontext-a6000-gold-schema-checked-20260911.json` | seriesb03 | lora | 385 | 272 | 70.6% |
| `lora_serving_eval__muse-glimmer-30b-longcontext-a6000-gold-schema-checked-20260911.json` | seriesd3 | base | 162 | 77 | 47.5% |
| `lora_serving_eval__muse-glimmer-30b-longcontext-a6000-gold-schema-checked-20260911.json` | seriesd3 | lora | 162 | 72 | 44.4% |
| `lora_serving_eval__muse-glimmer-30b-longcontext-a6000-gold-schema-checked-20260911.json` | setcx18 | base | 88 | 52 | 59.1% |
| `lora_serving_eval__muse-glimmer-30b-longcontext-a6000-gold-schema-checked-20260911.json` | setcx18 | lora | 88 | 59 | 67.0% |
| `lora_serving_eval__muse-glimmer-30b-longcontext-tplfix-a6000-gold-schema-checked-20260911.json` | seriesa16 | base | 133 | 66 | 49.6% |
| `lora_serving_eval__muse-glimmer-30b-longcontext-tplfix-a6000-gold-schema-checked-20260911.json` | seriesa16 | lora | 133 | 40 | 30.1% |
| `lora_serving_eval__muse-glimmer-30b-longcontext-tplfix-a6000-gold-schema-checked-20260911.json` | seriesb03 | base | 385 | 225 | 58.4% |
| `lora_serving_eval__muse-glimmer-30b-longcontext-tplfix-a6000-gold-schema-checked-20260911.json` | seriesb03 | lora | 385 | 213 | 55.3% |
| `lora_serving_eval__muse-glimmer-30b-longcontext-tplfix-a6000-gold-schema-checked-20260911.json` | seriesd3 | base | 162 | 75 | 46.3% |
| `lora_serving_eval__muse-glimmer-30b-longcontext-tplfix-a6000-gold-schema-checked-20260911.json` | seriesd3 | lora | 162 | 38 | 23.5% |
| `lora_serving_eval__muse-glimmer-30b-longcontext-tplfix-a6000-gold-schema-checked-20260911.json` | setcx18 | base | 88 | 50 | 56.8% |
| `lora_serving_eval__muse-glimmer-30b-longcontext-tplfix-a6000-gold-schema-checked-20260911.json` | setcx18 | lora | 88 | 34 | 38.6% |
| `lora_serving_eval__muse-glimmer-30b-mixed-lossfix-michel-tnr0-low-20260916_working.json` | seriesa16 | base | 133 | 109 | 82.0% |
| `lora_serving_eval__muse-glimmer-30b-mixed-lossfix-michel-tnr0-low-20260916_working.json` | seriesa16 | lora | 133 | 87 | 65.4% |
| `lora_serving_eval__muse-glimmer-30b-mixed-lossfix-michel-tnr0-low-20260916_working.json` | seriesb03 | base | 385 | 344 | 89.4% |
| `lora_serving_eval__muse-glimmer-30b-mixed-lossfix-michel-tnr0-low-20260916_working.json` | seriesb03 | lora | 385 | 326 | 84.7% |
| `lora_serving_eval__muse-glimmer-30b-mixed-lossfix-michel-tnr0-low-20260916_working.json` | seriesd3 | base | 162 | 126 | 77.8% |
| `lora_serving_eval__muse-glimmer-30b-mixed-lossfix-michel-tnr0-low-20260916_working.json` | seriesd3 | lora | 162 | 111 | 68.5% |
| `lora_serving_eval__muse-glimmer-30b-mixed-lossfix-michel-tnr0-low-20260916_working.json` | setcx18 | base | 88 | 66 | 75.0% |
| `lora_serving_eval__muse-glimmer-30b-mixed-lossfix-michel-tnr0-low-20260916_working.json` | setcx18 | lora | 88 | 62 | 70.5% |
| `lora_serving_eval__muse-glimmer-30b-mixed-tplfix-a6000-gold-schema-checked-20260911.json` | seriesa16 | base | 133 | 66 | 49.6% |
| `lora_serving_eval__muse-glimmer-30b-mixed-tplfix-a6000-gold-schema-checked-20260911.json` | seriesa16 | lora | 133 | 69 | 51.9% |
| `lora_serving_eval__muse-glimmer-30b-mixed-tplfix-a6000-gold-schema-checked-20260911.json` | seriesb03 | base | 385 | 225 | 58.4% |
| `lora_serving_eval__muse-glimmer-30b-mixed-tplfix-a6000-gold-schema-checked-20260911.json` | seriesb03 | lora | 385 | 266 | 69.1% |
| `lora_serving_eval__muse-glimmer-30b-mixed-tplfix-a6000-gold-schema-checked-20260911.json` | seriesd3 | base | 162 | 75 | 46.3% |
| `lora_serving_eval__muse-glimmer-30b-mixed-tplfix-a6000-gold-schema-checked-20260911.json` | seriesd3 | lora | 162 | 70 | 43.2% |
| `lora_serving_eval__muse-glimmer-30b-mixed-tplfix-a6000-gold-schema-checked-20260911.json` | setcx18 | base | 88 | 50 | 56.8% |
| `lora_serving_eval__muse-glimmer-30b-mixed-tplfix-a6000-gold-schema-checked-20260911.json` | setcx18 | lora | 88 | 55 | 62.5% |
| `lora_serving_eval__muse-glimmer-30b-task4k-a6000-gold-schema-checked-20260911.json` | seriesa16 | base | 133 | 72 | 54.1% |
| `lora_serving_eval__muse-glimmer-30b-task4k-a6000-gold-schema-checked-20260911.json` | seriesa16 | lora | 133 | 0 | 0.0% |
| `lora_serving_eval__muse-glimmer-30b-task4k-a6000-gold-schema-checked-20260911.json` | seriesb03 | base | 385 | 226 | 58.7% |
| `lora_serving_eval__muse-glimmer-30b-task4k-a6000-gold-schema-checked-20260911.json` | seriesb03 | lora | 385 | 0 | 0.0% |
| `lora_serving_eval__muse-glimmer-30b-task4k-a6000-gold-schema-checked-20260911.json` | seriesd3 | base | 162 | 77 | 47.5% |
| `lora_serving_eval__muse-glimmer-30b-task4k-a6000-gold-schema-checked-20260911.json` | seriesd3 | lora | 162 | 0 | 0.0% |
| `lora_serving_eval__muse-glimmer-30b-task4k-a6000-gold-schema-checked-20260911.json` | setcx18 | base | 88 | 52 | 59.1% |
| `lora_serving_eval__muse-glimmer-30b-task4k-a6000-gold-schema-checked-20260911.json` | setcx18 | lora | 88 | 0 | 0.0% |
| `lora_serving_eval__muse-glimmer-30b-task4k-multin-lossfix-onebook-owari-workingrecipe-20260916.json` | seriesd3 | base | 162 | 121 | 74.7% |
| `lora_serving_eval__muse-glimmer-30b-task4k-multin-lossfix-onebook-owari-workingrecipe-20260916.json` | seriesd3 | lora | 162 | 114 | 70.4% |
| `lora_serving_eval__muse-glimmer-30b-task4k-multin-lossfix-tnr0-product-batch25-q3-jsonschema-reasoninglow-hint-20260914.json` | seriesa16 | base | 133 | 109 | 82.0% |
| `lora_serving_eval__muse-glimmer-30b-task4k-multin-lossfix-tnr0-product-batch25-q3-jsonschema-reasoninglow-hint-20260914.json` | seriesa16 | lora | 133 | 107 | 80.5% |
| `lora_serving_eval__muse-glimmer-30b-task4k-multin-lossfix-tnr0-product-batch25-q3-jsonschema-reasoninglow-hint-20260914.json` | seriesb03 | base | 385 | 331 | 86.0% |
| `lora_serving_eval__muse-glimmer-30b-task4k-multin-lossfix-tnr0-product-batch25-q3-jsonschema-reasoninglow-hint-20260914.json` | seriesb03 | lora | 385 | 334 | 86.8% |
| `lora_serving_eval__muse-glimmer-30b-task4k-multin-lossfix-tnr0-product-batch25-q3-jsonschema-reasoninglow-hint-20260914.json` | seriesd3 | base | 162 | 121 | 74.7% |
| `lora_serving_eval__muse-glimmer-30b-task4k-multin-lossfix-tnr0-product-batch25-q3-jsonschema-reasoninglow-hint-20260914.json` | seriesd3 | lora | 162 | 114 | 70.4% |
| `lora_serving_eval__muse-glimmer-30b-task4k-multin-lossfix-tnr0-product-batch25-q3-jsonschema-reasoninglow-hint-20260914.json` | setcx18 | base | 88 | 65 | 73.9% |
| `lora_serving_eval__muse-glimmer-30b-task4k-multin-lossfix-tnr0-product-batch25-q3-jsonschema-reasoninglow-hint-20260914.json` | setcx18 | lora | 88 | 65 | 73.9% |
| `lora_serving_eval__muse-glimmer-30b-task4k-multin-tplfix-a6000-gold-schema-checked-20260911.json` | seriesa16 | base | 133 | 66 | 49.6% |
| `lora_serving_eval__muse-glimmer-30b-task4k-multin-tplfix-a6000-gold-schema-checked-20260911.json` | seriesa16 | lora | 133 | 68 | 51.1% |
| `lora_serving_eval__muse-glimmer-30b-task4k-multin-tplfix-a6000-gold-schema-checked-20260911.json` | seriesb03 | base | 385 | 225 | 58.4% |
| `lora_serving_eval__muse-glimmer-30b-task4k-multin-tplfix-a6000-gold-schema-checked-20260911.json` | seriesb03 | lora | 385 | 281 | 73.0% |
| `lora_serving_eval__muse-glimmer-30b-task4k-multin-tplfix-a6000-gold-schema-checked-20260911.json` | seriesd3 | base | 162 | 75 | 46.3% |
| `lora_serving_eval__muse-glimmer-30b-task4k-multin-tplfix-a6000-gold-schema-checked-20260911.json` | seriesd3 | lora | 162 | 65 | 40.1% |
| `lora_serving_eval__muse-glimmer-30b-task4k-multin-tplfix-a6000-gold-schema-checked-20260911.json` | setcx18 | base | 88 | 50 | 56.8% |
| `lora_serving_eval__muse-glimmer-30b-task4k-multin-tplfix-a6000-gold-schema-checked-20260911.json` | setcx18 | lora | 88 | 59 | 67.0% |
| `lora_serving_eval__muse-glimmer-30b-task4k-multin-tplfix-seed2-tnr0-product-batch25-q3-jsonschema-reasoninglow-baseonly-hint-20260914.json` | seriesa16 | base | 133 | 109 | 82.0% |
| `lora_serving_eval__muse-glimmer-30b-task4k-multin-tplfix-seed2-tnr0-product-batch25-q3-jsonschema-reasoninglow-baseonly-hint-20260914.json` | seriesb03 | base | 385 | 331 | 86.0% |
| `lora_serving_eval__muse-glimmer-30b-task4k-multin-tplfix-seed2-tnr0-product-batch25-q3-jsonschema-reasoninglow-baseonly-hint-20260914.json` | seriesd3 | base | 162 | 121 | 74.7% |
| `lora_serving_eval__muse-glimmer-30b-task4k-multin-tplfix-seed2-tnr0-product-batch25-q3-jsonschema-reasoninglow-baseonly-hint-20260914.json` | setcx18 | base | 88 | 65 | 73.9% |
| `lora_serving_eval__muse-glimmer-30b-tplfix-baseline-low-a6000-gold-schema-checked-20260911.json` | seriesa16 | base | 133 | 66 | 49.6% |
| `lora_serving_eval__muse-glimmer-30b-tplfix-baseline-low-a6000-gold-schema-checked-20260911.json` | seriesb03 | base | 385 | 225 | 58.4% |
| `lora_serving_eval__muse-glimmer-30b-tplfix-baseline-low-a6000-gold-schema-checked-20260911.json` | seriesd3 | base | 162 | 75 | 46.3% |
| `lora_serving_eval__muse-glimmer-30b-tplfix-baseline-low-a6000-gold-schema-checked-20260911.json` | setcx18 | base | 88 | 50 | 56.8% |
| `lora_serving_eval__muse-michel-low-tnr1-cleangold-replication-20260917.json` | seriesa16 | base | 133 | 106 | 79.7% |
| `lora_serving_eval__muse-michel-low-tnr1-cleangold-replication-20260917.json` | seriesb03 | base | 385 | 315 | 81.8% |
| `lora_serving_eval__muse-michel-low-tnr1-cleangold-replication-20260917.json` | seriesd3 | base | 162 | 118 | 72.8% |
| `lora_serving_eval__muse-michel-low-tnr1-cleangold-replication-20260917.json` | setcx18 | base | 88 | 65 | 73.9% |
| `lora_serving_eval__muse-michel-none-tnr1-cleangold-replication-20260917.json` | seriesa16 | base | 133 | 95 | 71.4% |
| `lora_serving_eval__muse-michel-none-tnr1-cleangold-replication-20260917.json` | seriesb03 | base | 385 | 321 | 83.4% |
| `lora_serving_eval__muse-michel-none-tnr1-cleangold-replication-20260917.json` | seriesd3 | base | 162 | 101 | 62.3% |
| `lora_serving_eval__muse-michel-none-tnr1-cleangold-replication-20260917.json` | setcx18 | base | 88 | 64 | 72.7% |
| `lora_serving_eval__muse-michel2-low-tnr1-cleangold-replication-20260917.json` | seriesa16 | base | 133 | 112 | 84.2% |
| `lora_serving_eval__muse-michel2-low-tnr1-cleangold-replication-20260917.json` | seriesb03 | base | 385 | 348 | 90.4% |
| `lora_serving_eval__muse-michel2-low-tnr1-cleangold-replication-20260917.json` | seriesd3 | base | 162 | 133 | 82.1% |
| `lora_serving_eval__muse-michel2-low-tnr1-cleangold-replication-20260917.json` | setcx18 | base | 88 | 72 | 81.8% |
| `lora_serving_eval__muse-michel2-none-tnr1-cleangold-replication-20260917.json` | seriesa16 | base | 133 | 91 | 68.4% |
| `lora_serving_eval__muse-michel2-none-tnr1-cleangold-replication-20260917.json` | seriesb03 | base | 385 | 317 | 82.3% |
| `lora_serving_eval__muse-michel2-none-tnr1-cleangold-replication-20260917.json` | seriesd3 | base | 162 | 91 | 56.2% |
| `lora_serving_eval__muse-michel2-none-tnr1-cleangold-replication-20260917.json` | setcx18 | base | 88 | 55 | 62.5% |
| `lora_serving_eval__muse-michel2full-low-tnr1-cleangold-replication-20260917.json` | seriesa16 | base | 133 | 114 | 85.7% |
| `lora_serving_eval__muse-michel2full-low-tnr1-cleangold-replication-20260917.json` | seriesb03 | base | 385 | 352 | 91.4% |
| `lora_serving_eval__muse-michel2full-low-tnr1-cleangold-replication-20260917.json` | seriesd3 | base | 162 | 152 | 93.8% |
| `lora_serving_eval__muse-michel2full-low-tnr1-cleangold-replication-20260917.json` | setcx18 | base | 88 | 77 | 87.5% |
| `lora_serving_eval__muse-michel2full-low-tnr1-cleangold-reworded-20260920.json` | seriesa16 | base | 133 | 123 | 92.5% |
| `lora_serving_eval__muse-michel2full-low-tnr1-cleangold-reworded-20260920.json` | seriesb03 | base | 385 | 352 | 91.4% |
| `lora_serving_eval__muse-michel2full-low-tnr1-cleangold-reworded-20260920.json` | seriesd3 | base | 162 | 149 | 92.0% |
| `lora_serving_eval__muse-michel2full-low-tnr1-cleangold-reworded-20260920.json` | setcx18 | base | 88 | 71 | 80.7% |
| `lora_serving_eval__muse-michel2shot-low-tnr1-cleangold-replication-20260917.json` | seriesa16 | base | 133 | 116 | 87.2% |
| `lora_serving_eval__muse-michel2shot-low-tnr1-cleangold-replication-20260917.json` | seriesb03 | base | 385 | 346 | 89.9% |
| `lora_serving_eval__muse-michel2shot-low-tnr1-cleangold-replication-20260917.json` | seriesd3 | base | 162 | 133 | 82.1% |
| `lora_serving_eval__muse-michel2shot-low-tnr1-cleangold-replication-20260917.json` | setcx18 | base | 88 | 69 | 78.4% |
| `lora_serving_eval__muse-michel2shot-low-tnr1-cleangold-reworded-20260920.json` | seriesa16 | base | 133 | 110 | 82.7% |
| `lora_serving_eval__muse-michel2shot-low-tnr1-cleangold-reworded-20260920.json` | seriesb03 | base | 385 | 345 | 89.6% |
| `lora_serving_eval__muse-michel2shot-low-tnr1-cleangold-reworded-20260920.json` | seriesd3 | base | 162 | 152 | 93.8% |
| `lora_serving_eval__muse-michel2shot-low-tnr1-cleangold-reworded-20260920.json` | setcx18 | base | 88 | 69 | 78.4% |
| `lora_serving_eval__muse-window25b-iq2xxs-nani-gold-paired-michel2_full-tnr-2-20260924.json` | seriesa16 | base | 40 | 10 | 25.0% |
| `lora_serving_eval__muse-window25b-iq2xxs-nani-gold-paired-michel2_full-tnr-2-20260924.json` | seriesa16 | lora | 40 | 30 | 75.0% |
| `lora_serving_eval__muse-window25b-iq2xxs-nani-gold-paired-michel2_full-tnr-2-20260924.json` | seriesb03 | base | 66 | 9 | 13.6% |
| `lora_serving_eval__muse-window25b-iq2xxs-nani-gold-paired-michel2_full-tnr-2-20260924.json` | seriesb03 | lora | 66 | 56 | 84.8% |
| `lora_serving_eval__muse-window25b-iq2xxs-nani-gold-paired-michel2_full-tnr-2-20260924.json` | seriesd3 | base | 39 | 7 | 17.9% |
| `lora_serving_eval__muse-window25b-iq2xxs-nani-gold-paired-michel2_full-tnr-2-20260924.json` | seriesd3 | lora | 39 | 23 | 59.0% |
| `lora_serving_eval__muse-window25b-iq2xxs-nani-gold-paired-michel2_full-tnr-2-20260924.json` | setcx18 | base | 31 | 2 | 6.5% |
| `lora_serving_eval__muse-window25b-iq2xxs-nani-gold-paired-michel2_full-tnr-2-20260924.json` | setcx18 | lora | 31 | 28 | 90.3% |
| `lora_serving_eval__muse-window25b-iq3m-gold-paired-michel2_full-tnr-4-20260924.json` | seriesa16 | base | 40 | 30 | 75.0% |
| `lora_serving_eval__muse-window25b-iq3m-gold-paired-michel2_full-tnr-4-20260924.json` | seriesa16 | lora | 40 | 33 | 82.5% |
| `lora_serving_eval__muse-window25b-iq3m-gold-paired-michel2_full-tnr-4-20260924.json` | seriesb03 | base | 66 | 64 | 97.0% |
| `lora_serving_eval__muse-window25b-iq3m-gold-paired-michel2_full-tnr-4-20260924.json` | seriesb03 | lora | 66 | 64 | 97.0% |
| `lora_serving_eval__muse-window25b-iq3m-gold-paired-michel2_full-tnr-4-20260924.json` | seriesd3 | base | 39 | 32 | 82.1% |
| `lora_serving_eval__muse-window25b-iq3m-gold-paired-michel2_full-tnr-4-20260924.json` | seriesd3 | lora | 39 | 32 | 82.1% |
| `lora_serving_eval__muse-window25b-iq3m-gold-paired-michel2_full-tnr-4-20260924.json` | setcx18 | base | 31 | 24 | 77.4% |
| `lora_serving_eval__muse-window25b-iq3m-gold-paired-michel2_full-tnr-4-20260924.json` | setcx18 | lora | 31 | 28 | 90.3% |
| `lora_serving_eval__muse-window25b-iq3xxs-gold-paired-michel2_full-local9070xt-20260925.json` | seriesa16 | base | 40 | 35 | 87.5% |
| `lora_serving_eval__muse-window25b-iq3xxs-gold-paired-michel2_full-local9070xt-20260925.json` | seriesa16 | lora | 40 | 35 | 87.5% |
| `lora_serving_eval__muse-window25b-iq3xxs-gold-paired-michel2_full-local9070xt-20260925.json` | seriesb03 | base | 66 | 61 | 92.4% |
| `lora_serving_eval__muse-window25b-iq3xxs-gold-paired-michel2_full-local9070xt-20260925.json` | seriesb03 | lora | 66 | 63 | 95.5% |
| `lora_serving_eval__muse-window25b-iq3xxs-gold-paired-michel2_full-local9070xt-20260925.json` | seriesd3 | base | 39 | 34 | 87.2% |
| `lora_serving_eval__muse-window25b-iq3xxs-gold-paired-michel2_full-local9070xt-20260925.json` | seriesd3 | lora | 39 | 32 | 82.1% |
| `lora_serving_eval__muse-window25b-iq3xxs-gold-paired-michel2_full-local9070xt-20260925.json` | setcx18 | base | 31 | 26 | 83.9% |
| `lora_serving_eval__muse-window25b-iq3xxs-gold-paired-michel2_full-local9070xt-20260925.json` | setcx18 | lora | 31 | 28 | 90.3% |
| `lora_serving_eval__muse-window25b-iq3xxs-gold-paired-michel2_full-tnr-2-20260924.json` | seriesa16 | base | 40 | 32 | 80.0% |
| `lora_serving_eval__muse-window25b-iq3xxs-gold-paired-michel2_full-tnr-2-20260924.json` | seriesa16 | lora | 40 | 36 | 90.0% |
| `lora_serving_eval__muse-window25b-iq3xxs-gold-paired-michel2_full-tnr-2-20260924.json` | seriesb03 | base | 66 | 58 | 87.9% |
| `lora_serving_eval__muse-window25b-iq3xxs-gold-paired-michel2_full-tnr-2-20260924.json` | seriesb03 | lora | 66 | 63 | 95.5% |
| `lora_serving_eval__muse-window25b-iq3xxs-gold-paired-michel2_full-tnr-2-20260924.json` | seriesd3 | base | 39 | 34 | 87.2% |
| `lora_serving_eval__muse-window25b-iq3xxs-gold-paired-michel2_full-tnr-2-20260924.json` | seriesd3 | lora | 39 | 32 | 82.1% |
| `lora_serving_eval__muse-window25b-iq3xxs-gold-paired-michel2_full-tnr-2-20260924.json` | setcx18 | base | 31 | 27 | 87.1% |
| `lora_serving_eval__muse-window25b-iq3xxs-gold-paired-michel2_full-tnr-2-20260924.json` | setcx18 | lora | 31 | 28 | 90.3% |
| `lora_serving_eval__muse-window25b-q3kxl-gold-paired-michel2_full-tnr-1-20260924.json` | seriesa16 | base | 40 | 35 | 87.5% |
| `lora_serving_eval__muse-window25b-q3kxl-gold-paired-michel2_full-tnr-1-20260924.json` | seriesa16 | lora | 40 | 37 | 92.5% |
| `lora_serving_eval__muse-window25b-q3kxl-gold-paired-michel2_full-tnr-1-20260924.json` | seriesb03 | base | 66 | 64 | 97.0% |
| `lora_serving_eval__muse-window25b-q3kxl-gold-paired-michel2_full-tnr-1-20260924.json` | seriesb03 | lora | 66 | 61 | 92.4% |
| `lora_serving_eval__muse-window25b-q3kxl-gold-paired-michel2_full-tnr-1-20260924.json` | seriesd3 | base | 39 | 35 | 89.7% |
| `lora_serving_eval__muse-window25b-q3kxl-gold-paired-michel2_full-tnr-1-20260924.json` | seriesd3 | lora | 39 | 35 | 89.7% |
| `lora_serving_eval__muse-window25b-q3kxl-gold-paired-michel2_full-tnr-1-20260924.json` | setcx18 | base | 31 | 25 | 80.6% |
| `lora_serving_eval__muse-window25b-q3kxl-gold-paired-michel2_full-tnr-1-20260924.json` | setcx18 | lora | 31 | 27 | 87.1% |
| `lora_serving_eval__muse-window25b-q3kxl-gold-paired-michel2_full-tnr-4-20260924.json` | seriesa16 | base | 40 | 33 | 82.5% |
| `lora_serving_eval__muse-window25b-q3kxl-gold-paired-michel2_full-tnr-4-20260924.json` | seriesa16 | lora | 40 | 37 | 92.5% |
| `lora_serving_eval__muse-window25b-q3kxl-gold-paired-michel2_full-tnr-4-20260924.json` | seriesb03 | base | 66 | 64 | 97.0% |
| `lora_serving_eval__muse-window25b-q3kxl-gold-paired-michel2_full-tnr-4-20260924.json` | seriesb03 | lora | 66 | 61 | 92.4% |
| `lora_serving_eval__muse-window25b-q3kxl-gold-paired-michel2_full-tnr-4-20260924.json` | seriesd3 | base | 39 | 33 | 84.6% |
| `lora_serving_eval__muse-window25b-q3kxl-gold-paired-michel2_full-tnr-4-20260924.json` | seriesd3 | lora | 39 | 34 | 87.2% |
| `lora_serving_eval__muse-window25b-q3kxl-gold-paired-michel2_full-tnr-4-20260924.json` | setcx18 | base | 31 | 26 | 83.9% |
| `lora_serving_eval__muse-window25b-q3kxl-gold-paired-michel2_full-tnr-4-20260924.json` | setcx18 | lora | 31 | 27 | 87.1% |
| `lora_serving_eval__muse-window25b-q4km-gold-paired-michel2_full-tnr-0-20260924.json` | seriesa16 | base | 40 | 37 | 92.5% |
| `lora_serving_eval__muse-window25b-q4km-gold-paired-michel2_full-tnr-0-20260924.json` | seriesa16 | lora | 40 | 36 | 90.0% |
| `lora_serving_eval__muse-window25b-q4km-gold-paired-michel2_full-tnr-0-20260924.json` | seriesb03 | base | 66 | 63 | 95.5% |
| `lora_serving_eval__muse-window25b-q4km-gold-paired-michel2_full-tnr-0-20260924.json` | seriesb03 | lora | 66 | 60 | 90.9% |
| `lora_serving_eval__muse-window25b-q4km-gold-paired-michel2_full-tnr-0-20260924.json` | seriesd3 | base | 39 | 33 | 84.6% |
| `lora_serving_eval__muse-window25b-q4km-gold-paired-michel2_full-tnr-0-20260924.json` | seriesd3 | lora | 39 | 31 | 79.5% |
| `lora_serving_eval__muse-window25b-q4km-gold-paired-michel2_full-tnr-0-20260924.json` | setcx18 | base | 31 | 27 | 87.1% |
| `lora_serving_eval__muse-window25b-q4km-gold-paired-michel2_full-tnr-0-20260924.json` | setcx18 | lora | 31 | 28 | 90.3% |
| `lora_serving_eval__muse-window25b-q4km-gold-paired-michel2_full-tnr-4-20260924.json` | seriesa16 | base | 40 | 37 | 92.5% |
| `lora_serving_eval__muse-window25b-q4km-gold-paired-michel2_full-tnr-4-20260924.json` | seriesa16 | lora | 40 | 36 | 90.0% |
| `lora_serving_eval__muse-window25b-q4km-gold-paired-michel2_full-tnr-4-20260924.json` | seriesb03 | base | 66 | 63 | 95.5% |
| `lora_serving_eval__muse-window25b-q4km-gold-paired-michel2_full-tnr-4-20260924.json` | seriesb03 | lora | 66 | 60 | 90.9% |
| `lora_serving_eval__muse-window25b-q4km-gold-paired-michel2_full-tnr-4-20260924.json` | seriesd3 | base | 39 | 33 | 84.6% |
| `lora_serving_eval__muse-window25b-q4km-gold-paired-michel2_full-tnr-4-20260924.json` | seriesd3 | lora | 39 | 31 | 79.5% |
| `lora_serving_eval__muse-window25b-q4km-gold-paired-michel2_full-tnr-4-20260924.json` | setcx18 | base | 31 | 27 | 87.1% |
| `lora_serving_eval__muse-window25b-q4km-gold-paired-michel2_full-tnr-4-20260924.json` | setcx18 | lora | 31 | 28 | 90.3% |
| `lora_serving_eval__new-author_heldout_balanced-seriesb03.json` | seriesb03 | base | 385 | 245 | 63.6% |
| `lora_serving_eval__new-author_heldout_balanced-seriesb03.json` | seriesb03 | lora | 385 | 302 | 78.4% |
| `lora_serving_eval__new-speaker_hardcases_split_nonmajor-seriesb03.json` | seriesb03 | base | 385 | 245 | 63.6% |
| `lora_serving_eval__new-speaker_hardcases_split_nonmajor-seriesb03.json` | seriesb03 | lora | 385 | 279 | 72.5% |
| `lora_serving_eval__new-speaker_longcontext_tophalf_5epoch-seriesb03.json` | seriesb03 | base | 385 | 245 | 63.6% |
| `lora_serving_eval__new-speaker_longcontext_tophalf_5epoch-seriesb03.json` | seriesb03 | lora | 385 | 300 | 77.9% |
| `lora_serving_eval__qwen3-14b-base-local-9070xt-inrepo-batch25-20260912.json` | seriesa16 | base | 133 | 73 | 54.9% |
| `lora_serving_eval__qwen3-14b-base-local-9070xt-inrepo-batch25-20260912.json` | seriesb03 | base | 385 | 280 | 72.7% |
| `lora_serving_eval__qwen3-14b-base-local-9070xt-inrepo-batch25-20260912.json` | seriesd3 | base | 162 | 57 | 35.2% |
| `lora_serving_eval__qwen3-14b-base-local-9070xt-inrepo-batch25-20260912.json` | setcx18 | base | 88 | 58 | 65.9% |
| `lora_serving_eval__qwen3-14b-base-tnr1-cleangold-minorhint-20260914.json` | seriesa16 | base | 133 | 76 | 57.1% |
| `lora_serving_eval__qwen3-14b-base-tnr1-cleangold-minorhint-20260914.json` | seriesb03 | base | 385 | 287 | 74.5% |
| `lora_serving_eval__qwen3-14b-base-tnr1-cleangold-minorhint-20260914.json` | seriesd3 | base | 162 | 64 | 39.5% |
| `lora_serving_eval__qwen3-14b-base-tnr1-cleangold-minorhint-20260914.json` | setcx18 | base | 88 | 61 | 69.3% |
| `lora_serving_eval__qwen3-14b-base-tnr4-cleangold-prompt-current-20260914.json` | seriesa16 | base | 133 | 75 | 56.4% |
| `lora_serving_eval__qwen3-14b-base-tnr4-cleangold-prompt-current-20260914.json` | seriesb03 | base | 385 | 277 | 71.9% |
| `lora_serving_eval__qwen3-14b-base-tnr4-cleangold-prompt-current-20260914.json` | seriesd3 | base | 162 | 73 | 45.1% |
| `lora_serving_eval__qwen3-14b-base-tnr4-cleangold-prompt-current-20260914.json` | setcx18 | base | 88 | 59 | 67.0% |
| `lora_serving_eval__qwen3-14b-base-tnr4-cleangold-prompt-v2-20260914.json` | seriesa16 | base | 133 | 68 | 51.1% |
| `lora_serving_eval__qwen3-14b-base-tnr4-cleangold-prompt-v2-20260914.json` | seriesb03 | base | 385 | 280 | 72.7% |
| `lora_serving_eval__qwen3-14b-base-tnr4-cleangold-prompt-v2-20260914.json` | seriesd3 | base | 162 | 74 | 45.7% |
| `lora_serving_eval__qwen3-14b-base-tnr4-cleangold-prompt-v2-20260914.json` | setcx18 | base | 88 | 64 | 72.7% |
| `lora_serving_eval__qwen3-14b-dracor-en-a6000-product-batch25-20260913.json` | seriesa16 | base | 133 | 72 | 54.1% |
| `lora_serving_eval__qwen3-14b-dracor-en-a6000-product-batch25-20260913.json` | seriesa16 | lora | 133 | 79 | 59.4% |
| `lora_serving_eval__qwen3-14b-dracor-en-a6000-product-batch25-20260913.json` | seriesb03 | base | 385 | 285 | 74.0% |
| `lora_serving_eval__qwen3-14b-dracor-en-a6000-product-batch25-20260913.json` | seriesb03 | lora | 385 | 265 | 68.8% |
| `lora_serving_eval__qwen3-14b-dracor-en-a6000-product-batch25-20260913.json` | seriesd3 | base | 162 | 59 | 36.4% |
| `lora_serving_eval__qwen3-14b-dracor-en-a6000-product-batch25-20260913.json` | seriesd3 | lora | 162 | 50 | 30.9% |
| `lora_serving_eval__qwen3-14b-dracor-en-a6000-product-batch25-20260913.json` | setcx18 | base | 88 | 58 | 65.9% |
| `lora_serving_eval__qwen3-14b-dracor-en-a6000-product-batch25-20260913.json` | setcx18 | lora | 88 | 50 | 56.8% |
| `lora_serving_eval__qwen3-14b-dracor-en-prose-a6000-product-batch25-20260914.json` | seriesa16 | base | 133 | 72 | 54.1% |
| `lora_serving_eval__qwen3-14b-dracor-en-prose-a6000-product-batch25-20260914.json` | seriesa16 | lora | 133 | 91 | 68.4% |
| `lora_serving_eval__qwen3-14b-dracor-en-prose-a6000-product-batch25-20260914.json` | seriesb03 | base | 385 | 285 | 74.0% |
| `lora_serving_eval__qwen3-14b-dracor-en-prose-a6000-product-batch25-20260914.json` | seriesb03 | lora | 385 | 282 | 73.2% |
| `lora_serving_eval__qwen3-14b-dracor-en-prose-a6000-product-batch25-20260914.json` | seriesd3 | base | 162 | 59 | 36.4% |
| `lora_serving_eval__qwen3-14b-dracor-en-prose-a6000-product-batch25-20260914.json` | seriesd3 | lora | 162 | 64 | 39.5% |
| `lora_serving_eval__qwen3-14b-dracor-en-prose-a6000-product-batch25-20260914.json` | setcx18 | base | 88 | 58 | 65.9% |
| `lora_serving_eval__qwen3-14b-dracor-en-prose-a6000-product-batch25-20260914.json` | setcx18 | lora | 88 | 59 | 67.0% |
| `lora_serving_eval__qwen3-14b-dracor-mixed-a6000-product-batch25-20260913.json` | seriesa16 | base | 133 | 72 | 54.1% |
| `lora_serving_eval__qwen3-14b-dracor-mixed-a6000-product-batch25-20260913.json` | seriesa16 | lora | 133 | 84 | 63.2% |
| `lora_serving_eval__qwen3-14b-dracor-mixed-a6000-product-batch25-20260913.json` | seriesb03 | base | 385 | 285 | 74.0% |
| `lora_serving_eval__qwen3-14b-dracor-mixed-a6000-product-batch25-20260913.json` | seriesb03 | lora | 385 | 287 | 74.5% |
| `lora_serving_eval__qwen3-14b-dracor-mixed-a6000-product-batch25-20260913.json` | seriesd3 | base | 162 | 59 | 36.4% |
| `lora_serving_eval__qwen3-14b-dracor-mixed-a6000-product-batch25-20260913.json` | seriesd3 | lora | 162 | 56 | 34.6% |
| `lora_serving_eval__qwen3-14b-dracor-mixed-a6000-product-batch25-20260913.json` | setcx18 | base | 88 | 58 | 65.9% |
| `lora_serving_eval__qwen3-14b-dracor-mixed-a6000-product-batch25-20260913.json` | setcx18 | lora | 88 | 51 | 58.0% |
| `lora_serving_eval__qwen3-14b-hardcases-a6000-gold-schema-checked-20260911.json` | seriesa16 | base | 133 | 50 | 37.6% |
| `lora_serving_eval__qwen3-14b-hardcases-a6000-gold-schema-checked-20260911.json` | seriesa16 | lora | 133 | 58 | 43.6% |
| `lora_serving_eval__qwen3-14b-hardcases-a6000-gold-schema-checked-20260911.json` | seriesb03 | base | 385 | 207 | 53.8% |
| `lora_serving_eval__qwen3-14b-hardcases-a6000-gold-schema-checked-20260911.json` | seriesb03 | lora | 385 | 243 | 63.1% |
| `lora_serving_eval__qwen3-14b-hardcases-a6000-gold-schema-checked-20260911.json` | seriesd3 | base | 162 | 36 | 22.2% |
| `lora_serving_eval__qwen3-14b-hardcases-a6000-gold-schema-checked-20260911.json` | seriesd3 | lora | 162 | 41 | 25.3% |
| `lora_serving_eval__qwen3-14b-hardcases-a6000-gold-schema-checked-20260911.json` | setcx18 | base | 88 | 47 | 53.4% |
| `lora_serving_eval__qwen3-14b-hardcases-a6000-gold-schema-checked-20260911.json` | setcx18 | lora | 88 | 49 | 55.7% |
| `lora_serving_eval__qwen3-14b-longcontext-a6000-gold-schema-checked-20260911.json` | seriesa16 | base | 133 | 50 | 37.6% |
| `lora_serving_eval__qwen3-14b-longcontext-a6000-gold-schema-checked-20260911.json` | seriesa16 | lora | 133 | 66 | 49.6% |
| `lora_serving_eval__qwen3-14b-longcontext-a6000-gold-schema-checked-20260911.json` | seriesb03 | base | 385 | 207 | 53.8% |
| `lora_serving_eval__qwen3-14b-longcontext-a6000-gold-schema-checked-20260911.json` | seriesb03 | lora | 385 | 262 | 68.1% |
| `lora_serving_eval__qwen3-14b-longcontext-a6000-gold-schema-checked-20260911.json` | seriesd3 | base | 162 | 36 | 22.2% |
| `lora_serving_eval__qwen3-14b-longcontext-a6000-gold-schema-checked-20260911.json` | seriesd3 | lora | 162 | 41 | 25.3% |
| `lora_serving_eval__qwen3-14b-longcontext-a6000-gold-schema-checked-20260911.json` | setcx18 | base | 88 | 47 | 53.4% |
| `lora_serving_eval__qwen3-14b-longcontext-a6000-gold-schema-checked-20260911.json` | setcx18 | lora | 88 | 54 | 61.4% |
| `lora_serving_eval__qwen3-14b-michel-low-tnr1-cleangold-replication-20260917.json` | seriesa16 | base | 133 | 106 | 79.7% |
| `lora_serving_eval__qwen3-14b-michel-low-tnr1-cleangold-replication-20260917.json` | seriesb03 | base | 385 | 317 | 82.3% |
| `lora_serving_eval__qwen3-14b-michel-low-tnr1-cleangold-replication-20260917.json` | seriesd3 | base | 162 | 108 | 66.7% |
| `lora_serving_eval__qwen3-14b-michel-low-tnr1-cleangold-replication-20260917.json` | setcx18 | base | 88 | 68 | 77.3% |
| `lora_serving_eval__qwen3-14b-michel-none-tnr1-cleangold-replication-20260917.json` | seriesa16 | base | 133 | 79 | 59.4% |
| `lora_serving_eval__qwen3-14b-michel-none-tnr1-cleangold-replication-20260917.json` | seriesb03 | base | 385 | 298 | 77.4% |
| `lora_serving_eval__qwen3-14b-michel-none-tnr1-cleangold-replication-20260917.json` | seriesd3 | base | 162 | 92 | 56.8% |
| `lora_serving_eval__qwen3-14b-michel-none-tnr1-cleangold-replication-20260917.json` | setcx18 | base | 88 | 63 | 71.6% |
| `lora_serving_eval__qwen3-14b-michel2-low-tnr1-cleangold-replication-20260917.json` | seriesa16 | base | 133 | 95 | 71.4% |
| `lora_serving_eval__qwen3-14b-michel2-low-tnr1-cleangold-replication-20260917.json` | seriesb03 | base | 385 | 321 | 83.4% |
| `lora_serving_eval__qwen3-14b-michel2-low-tnr1-cleangold-replication-20260917.json` | seriesd3 | base | 162 | 110 | 67.9% |
| `lora_serving_eval__qwen3-14b-michel2-low-tnr1-cleangold-replication-20260917.json` | setcx18 | base | 88 | 69 | 78.4% |
| `lora_serving_eval__qwen3-14b-michel2-none-tnr1-cleangold-replication-20260917.json` | seriesa16 | base | 133 | 86 | 64.7% |
| `lora_serving_eval__qwen3-14b-michel2-none-tnr1-cleangold-replication-20260917.json` | seriesb03 | base | 385 | 311 | 80.8% |
| `lora_serving_eval__qwen3-14b-michel2-none-tnr1-cleangold-replication-20260917.json` | seriesd3 | base | 162 | 105 | 64.8% |
| `lora_serving_eval__qwen3-14b-michel2-none-tnr1-cleangold-replication-20260917.json` | setcx18 | base | 88 | 70 | 79.5% |
| `lora_serving_eval__qwen3-14b-michel2full-low-tnr1-cleangold-replication-20260917.json` | seriesa16 | base | 133 | 114 | 85.7% |
| `lora_serving_eval__qwen3-14b-michel2full-low-tnr1-cleangold-replication-20260917.json` | seriesb03 | base | 385 | 336 | 87.3% |
| `lora_serving_eval__qwen3-14b-michel2full-low-tnr1-cleangold-replication-20260917.json` | seriesd3 | base | 162 | 108 | 66.7% |
| `lora_serving_eval__qwen3-14b-michel2full-low-tnr1-cleangold-replication-20260917.json` | setcx18 | base | 88 | 72 | 81.8% |
| `lora_serving_eval__qwen3-14b-michel2shot-low-tnr1-cleangold-replication-20260917.json` | seriesa16 | base | 133 | 77 | 57.9% |
| `lora_serving_eval__qwen3-14b-michel2shot-low-tnr1-cleangold-replication-20260917.json` | seriesb03 | base | 385 | 322 | 83.6% |
| `lora_serving_eval__qwen3-14b-michel2shot-low-tnr1-cleangold-replication-20260917.json` | seriesd3 | base | 162 | 114 | 70.4% |
| `lora_serving_eval__qwen3-14b-michel2shot-low-tnr1-cleangold-replication-20260917.json` | setcx18 | base | 88 | 68 | 77.3% |
| `lora_serving_eval__qwen3-14b-mixed-a6000-gold-schema-checked-20260911.json` | seriesa16 | base | 133 | 50 | 37.6% |
| `lora_serving_eval__qwen3-14b-mixed-a6000-gold-schema-checked-20260911.json` | seriesa16 | lora | 133 | 65 | 48.9% |
| `lora_serving_eval__qwen3-14b-mixed-a6000-gold-schema-checked-20260911.json` | seriesb03 | base | 385 | 207 | 53.8% |
| `lora_serving_eval__qwen3-14b-mixed-a6000-gold-schema-checked-20260911.json` | seriesb03 | lora | 385 | 285 | 74.0% |
| `lora_serving_eval__qwen3-14b-mixed-a6000-gold-schema-checked-20260911.json` | seriesd3 | base | 162 | 36 | 22.2% |
| `lora_serving_eval__qwen3-14b-mixed-a6000-gold-schema-checked-20260911.json` | seriesd3 | lora | 162 | 46 | 28.4% |
| `lora_serving_eval__qwen3-14b-mixed-a6000-gold-schema-checked-20260911.json` | setcx18 | base | 88 | 47 | 53.4% |
| `lora_serving_eval__qwen3-14b-mixed-a6000-gold-schema-checked-20260911.json` | setcx18 | lora | 88 | 52 | 59.1% |
| `lora_serving_eval__qwen3-14b-mixed-local-9070xt-inrepo-batch1-20260912.json` | seriesa16 | base | 133 | 56 | 42.1% |
| `lora_serving_eval__qwen3-14b-mixed-local-9070xt-inrepo-batch1-20260912.json` | seriesa16 | lora | 133 | 69 | 51.9% |
| `lora_serving_eval__qwen3-14b-mixed-local-9070xt-inrepo-batch1-20260912.json` | seriesb03 | base | 385 | 207 | 53.8% |
| `lora_serving_eval__qwen3-14b-mixed-local-9070xt-inrepo-batch1-20260912.json` | seriesb03 | lora | 385 | 287 | 74.5% |
| `lora_serving_eval__qwen3-14b-mixed-local-9070xt-inrepo-batch1-20260912.json` | seriesd3 | base | 162 | 41 | 25.3% |
| `lora_serving_eval__qwen3-14b-mixed-local-9070xt-inrepo-batch1-20260912.json` | seriesd3 | lora | 162 | 50 | 30.9% |
| `lora_serving_eval__qwen3-14b-mixed-local-9070xt-inrepo-batch1-20260912.json` | setcx18 | base | 88 | 47 | 53.4% |
| `lora_serving_eval__qwen3-14b-mixed-local-9070xt-inrepo-batch1-20260912.json` | setcx18 | lora | 88 | 51 | 58.0% |
| `lora_serving_eval__qwen3-14b-mixed-local-9070xt-inrepo-batch25-20260912.json` | seriesa16 | base | 133 | 73 | 54.9% |
| `lora_serving_eval__qwen3-14b-mixed-local-9070xt-inrepo-batch25-20260912.json` | seriesa16 | lora | 133 | 92 | 69.2% |
| `lora_serving_eval__qwen3-14b-mixed-local-9070xt-inrepo-batch25-20260912.json` | seriesb03 | base | 385 | 280 | 72.7% |
| `lora_serving_eval__qwen3-14b-mixed-local-9070xt-inrepo-batch25-20260912.json` | seriesb03 | lora | 385 | 318 | 82.6% |
| `lora_serving_eval__qwen3-14b-mixed-local-9070xt-inrepo-batch25-20260912.json` | seriesd3 | base | 162 | 57 | 35.2% |
| `lora_serving_eval__qwen3-14b-mixed-local-9070xt-inrepo-batch25-20260912.json` | seriesd3 | lora | 162 | 60 | 37.0% |
| `lora_serving_eval__qwen3-14b-mixed-local-9070xt-inrepo-batch25-20260912.json` | setcx18 | base | 88 | 58 | 65.9% |
| `lora_serving_eval__qwen3-14b-mixed-local-9070xt-inrepo-batch25-20260912.json` | setcx18 | lora | 88 | 58 | 65.9% |
| `lora_serving_eval__qwen3-14b-mixed-seed2-a6000-gold-schema-checked-20260911.json` | seriesa16 | base | 133 | 50 | 37.6% |
| `lora_serving_eval__qwen3-14b-mixed-seed2-a6000-gold-schema-checked-20260911.json` | seriesa16 | lora | 133 | 72 | 54.1% |
| `lora_serving_eval__qwen3-14b-mixed-seed2-a6000-gold-schema-checked-20260911.json` | seriesb03 | base | 385 | 207 | 53.8% |
| `lora_serving_eval__qwen3-14b-mixed-seed2-a6000-gold-schema-checked-20260911.json` | seriesb03 | lora | 385 | 283 | 73.5% |
| `lora_serving_eval__qwen3-14b-mixed-seed2-a6000-gold-schema-checked-20260911.json` | seriesd3 | base | 162 | 36 | 22.2% |
| `lora_serving_eval__qwen3-14b-mixed-seed2-a6000-gold-schema-checked-20260911.json` | seriesd3 | lora | 162 | 45 | 27.8% |
| `lora_serving_eval__qwen3-14b-mixed-seed2-a6000-gold-schema-checked-20260911.json` | setcx18 | base | 88 | 47 | 53.4% |
| `lora_serving_eval__qwen3-14b-mixed-seed2-a6000-gold-schema-checked-20260911.json` | setcx18 | lora | 88 | 55 | 62.5% |
| `lora_serving_eval__qwen3-14b-pdnc-r16-a6000-gold-schema-checked-20260911.json` | seriesa16 | base | 133 | 50 | 37.6% |
| `lora_serving_eval__qwen3-14b-pdnc-r16-a6000-gold-schema-checked-20260911.json` | seriesa16 | lora | 133 | 65 | 48.9% |
| `lora_serving_eval__qwen3-14b-pdnc-r16-a6000-gold-schema-checked-20260911.json` | seriesb03 | base | 385 | 207 | 53.8% |
| `lora_serving_eval__qwen3-14b-pdnc-r16-a6000-gold-schema-checked-20260911.json` | seriesb03 | lora | 385 | 263 | 68.3% |
| `lora_serving_eval__qwen3-14b-pdnc-r16-a6000-gold-schema-checked-20260911.json` | seriesd3 | base | 162 | 36 | 22.2% |
| `lora_serving_eval__qwen3-14b-pdnc-r16-a6000-gold-schema-checked-20260911.json` | seriesd3 | lora | 162 | 37 | 22.8% |
| `lora_serving_eval__qwen3-14b-pdnc-r16-a6000-gold-schema-checked-20260911.json` | setcx18 | base | 88 | 47 | 53.4% |
| `lora_serving_eval__qwen3-14b-pdnc-r16-a6000-gold-schema-checked-20260911.json` | setcx18 | lora | 88 | 48 | 54.5% |
| `lora_serving_eval__qwen3-14b-pdnc-r32-a6000-gold-schema-checked-20260911.json` | seriesa16 | base | 133 | 50 | 37.6% |
| `lora_serving_eval__qwen3-14b-pdnc-r32-a6000-gold-schema-checked-20260911.json` | seriesa16 | lora | 133 | 56 | 42.1% |
| `lora_serving_eval__qwen3-14b-pdnc-r32-a6000-gold-schema-checked-20260911.json` | seriesb03 | base | 385 | 207 | 53.8% |
| `lora_serving_eval__qwen3-14b-pdnc-r32-a6000-gold-schema-checked-20260911.json` | seriesb03 | lora | 385 | 265 | 68.8% |
| `lora_serving_eval__qwen3-14b-pdnc-r32-a6000-gold-schema-checked-20260911.json` | seriesd3 | base | 162 | 36 | 22.2% |
| `lora_serving_eval__qwen3-14b-pdnc-r32-a6000-gold-schema-checked-20260911.json` | seriesd3 | lora | 162 | 38 | 23.5% |
| `lora_serving_eval__qwen3-14b-pdnc-r32-a6000-gold-schema-checked-20260911.json` | setcx18 | base | 88 | 47 | 53.4% |
| `lora_serving_eval__qwen3-14b-pdnc-r32-a6000-gold-schema-checked-20260911.json` | setcx18 | lora | 88 | 51 | 58.0% |
| `lora_serving_eval__qwen3-14b-rightsclean-a6000-product-batch25-20260914.json` | seriesa16 | base | 133 | 72 | 54.1% |
| `lora_serving_eval__qwen3-14b-rightsclean-a6000-product-batch25-20260914.json` | seriesa16 | lora | 133 | 88 | 66.2% |
| `lora_serving_eval__qwen3-14b-rightsclean-a6000-product-batch25-20260914.json` | seriesb03 | base | 385 | 285 | 74.0% |
| `lora_serving_eval__qwen3-14b-rightsclean-a6000-product-batch25-20260914.json` | seriesb03 | lora | 385 | 323 | 83.9% |
| `lora_serving_eval__qwen3-14b-rightsclean-a6000-product-batch25-20260914.json` | seriesd3 | base | 162 | 59 | 36.4% |
| `lora_serving_eval__qwen3-14b-rightsclean-a6000-product-batch25-20260914.json` | seriesd3 | lora | 162 | 91 | 56.2% |
| `lora_serving_eval__qwen3-14b-rightsclean-a6000-product-batch25-20260914.json` | setcx18 | base | 88 | 58 | 65.9% |
| `lora_serving_eval__qwen3-14b-rightsclean-a6000-product-batch25-20260914.json` | setcx18 | lora | 88 | 62 | 70.5% |
| `lora_serving_eval__qwen3-14b-rightsclean-local-9070xt-product-batch25-budget1024-schema-seriesa16-20260917.json` | seriesa16 | base | 133 | 86 | 64.7% |
| `lora_serving_eval__qwen3-14b-rightsclean-local-9070xt-product-batch25-budget1024-schema-seriesa16-20260917.json` | seriesa16 | lora | 133 | 104 | 78.2% |
| `lora_serving_eval__qwen3-14b-rightsclean-local-9070xt-product-batch25-budget1024-schema-seriesb03-20260917.json` | seriesb03 | base | 385 | 271 | 70.4% |
| `lora_serving_eval__qwen3-14b-rightsclean-local-9070xt-product-batch25-budget1024-schema-seriesb03-20260917.json` | seriesb03 | lora | 385 | 320 | 83.1% |
| `lora_serving_eval__qwen3-14b-rightsclean-local-9070xt-product-batch25-budget1024-schema-seriesd3-20260917.json` | seriesd3 | base | 162 | 79 | 48.8% |
| `lora_serving_eval__qwen3-14b-rightsclean-local-9070xt-product-batch25-budget1024-schema-seriesd3-20260917.json` | seriesd3 | lora | 162 | 101 | 62.3% |
| `lora_serving_eval__qwen3-14b-rightsclean-local-9070xt-product-batch25-budget1024-schema-setcx18-20260917.json` | setcx18 | base | 88 | 60 | 68.2% |
| `lora_serving_eval__qwen3-14b-rightsclean-local-9070xt-product-batch25-budget1024-schema-setcx18-20260917.json` | setcx18 | lora | 88 | 63 | 71.6% |
| `lora_serving_eval__qwen3-14b-rightsclean-tnr2-cleangold-budget2048-schema-20260917.json` | seriesa16 | base | 133 | 84 | 63.2% |
| `lora_serving_eval__qwen3-14b-rightsclean-tnr2-cleangold-budget2048-schema-20260917.json` | seriesa16 | lora | 133 | 103 | 77.4% |
| `lora_serving_eval__qwen3-14b-rightsclean-tnr2-cleangold-budget2048-schema-20260917.json` | seriesb03 | base | 385 | 294 | 76.4% |
| `lora_serving_eval__qwen3-14b-rightsclean-tnr2-cleangold-budget2048-schema-20260917.json` | seriesb03 | lora | 385 | 318 | 82.6% |
| `lora_serving_eval__qwen3-14b-rightsclean-tnr2-cleangold-budget2048-schema-20260917.json` | seriesd3 | base | 162 | 76 | 46.9% |
| `lora_serving_eval__qwen3-14b-rightsclean-tnr2-cleangold-budget2048-schema-20260917.json` | seriesd3 | lora | 162 | 100 | 61.7% |
| `lora_serving_eval__qwen3-14b-rightsclean-tnr2-cleangold-budget2048-schema-20260917.json` | setcx18 | base | 88 | 61 | 69.3% |
| `lora_serving_eval__qwen3-14b-rightsclean-tnr2-cleangold-budget2048-schema-20260917.json` | setcx18 | lora | 88 | 62 | 70.5% |
| `lora_serving_eval__qwen3-14b-rightsclean-tnr2-cleangold-budget512-schema-20260917.json` | seriesa16 | base | 133 | 90 | 67.7% |
| `lora_serving_eval__qwen3-14b-rightsclean-tnr2-cleangold-budget512-schema-20260917.json` | seriesa16 | lora | 133 | 102 | 76.7% |
| `lora_serving_eval__qwen3-14b-rightsclean-tnr2-cleangold-budget512-schema-20260917.json` | seriesb03 | base | 385 | 296 | 76.9% |
| `lora_serving_eval__qwen3-14b-rightsclean-tnr2-cleangold-budget512-schema-20260917.json` | seriesb03 | lora | 385 | 314 | 81.6% |
| `lora_serving_eval__qwen3-14b-rightsclean-tnr2-cleangold-budget512-schema-20260917.json` | seriesd3 | base | 162 | 70 | 43.2% |
| `lora_serving_eval__qwen3-14b-rightsclean-tnr2-cleangold-budget512-schema-20260917.json` | seriesd3 | lora | 162 | 100 | 61.7% |
| `lora_serving_eval__qwen3-14b-rightsclean-tnr2-cleangold-budget512-schema-20260917.json` | setcx18 | base | 88 | 56 | 63.6% |
| `lora_serving_eval__qwen3-14b-rightsclean-tnr2-cleangold-budget512-schema-20260917.json` | setcx18 | lora | 88 | 58 | 65.9% |
| `lora_serving_eval__qwen3-14b-riqua-a6000-product-batch25-20260914.json` | seriesa16 | base | 133 | 72 | 54.1% |
| `lora_serving_eval__qwen3-14b-riqua-a6000-product-batch25-20260914.json` | seriesa16 | lora | 133 | 78 | 58.6% |
| `lora_serving_eval__qwen3-14b-riqua-a6000-product-batch25-20260914.json` | seriesb03 | base | 385 | 285 | 74.0% |
| `lora_serving_eval__qwen3-14b-riqua-a6000-product-batch25-20260914.json` | seriesb03 | lora | 385 | 304 | 79.0% |
| `lora_serving_eval__qwen3-14b-riqua-a6000-product-batch25-20260914.json` | seriesd3 | base | 162 | 59 | 36.4% |
| `lora_serving_eval__qwen3-14b-riqua-a6000-product-batch25-20260914.json` | seriesd3 | lora | 162 | 73 | 45.1% |
| `lora_serving_eval__qwen3-14b-riqua-a6000-product-batch25-20260914.json` | setcx18 | base | 88 | 58 | 65.9% |
| `lora_serving_eval__qwen3-14b-riqua-a6000-product-batch25-20260914.json` | setcx18 | lora | 88 | 65 | 73.9% |
| `lora_serving_eval__qwen3-14b-riqua3ep-a6000-product-batch25-20260914.json` | seriesa16 | base | 133 | 72 | 54.1% |
| `lora_serving_eval__qwen3-14b-riqua3ep-a6000-product-batch25-20260914.json` | seriesa16 | lora | 133 | 84 | 63.2% |
| `lora_serving_eval__qwen3-14b-riqua3ep-a6000-product-batch25-20260914.json` | seriesb03 | base | 385 | 285 | 74.0% |
| `lora_serving_eval__qwen3-14b-riqua3ep-a6000-product-batch25-20260914.json` | seriesb03 | lora | 385 | 304 | 79.0% |
| `lora_serving_eval__qwen3-14b-riqua3ep-a6000-product-batch25-20260914.json` | seriesd3 | base | 162 | 59 | 36.4% |
| `lora_serving_eval__qwen3-14b-riqua3ep-a6000-product-batch25-20260914.json` | seriesd3 | lora | 162 | 82 | 50.6% |
| `lora_serving_eval__qwen3-14b-riqua3ep-a6000-product-batch25-20260914.json` | setcx18 | base | 88 | 58 | 65.9% |
| `lora_serving_eval__qwen3-14b-riqua3ep-a6000-product-batch25-20260914.json` | setcx18 | lora | 88 | 65 | 73.9% |
| `lora_serving_eval__qwen3-14b-riquax2-retry-20260915c.json` | seriesa16 | base | 133 | 72 | 54.1% |
| `lora_serving_eval__qwen3-14b-riquax2-retry-20260915c.json` | seriesa16 | lora | 133 | 82 | 61.7% |
| `lora_serving_eval__qwen3-14b-riquax2-retry-20260915c.json` | seriesb03 | base | 385 | 285 | 74.0% |
| `lora_serving_eval__qwen3-14b-riquax2-retry-20260915c.json` | seriesb03 | lora | 385 | 316 | 82.1% |
| `lora_serving_eval__qwen3-14b-riquax2-retry-20260915c.json` | seriesd3 | base | 162 | 59 | 36.4% |
| `lora_serving_eval__qwen3-14b-riquax2-retry-20260915c.json` | seriesd3 | lora | 162 | 86 | 53.1% |
| `lora_serving_eval__qwen3-14b-riquax2-retry-20260915c.json` | setcx18 | base | 88 | 58 | 65.9% |
| `lora_serving_eval__qwen3-14b-riquax2-retry-20260915c.json` | setcx18 | lora | 88 | 58 | 65.9% |
| `lora_serving_eval__qwen3-30b-a3b-instruct-2507-tnr0-cleangold-product-batch25-schema-20260917.json` | seriesa16 | base | 133 | 70 | 52.6% |
| `lora_serving_eval__qwen3-30b-a3b-instruct-2507-tnr0-cleangold-product-batch25-schema-20260917.json` | seriesb03 | base | 385 | 273 | 70.9% |
| `lora_serving_eval__qwen3-30b-a3b-instruct-2507-tnr0-cleangold-product-batch25-schema-20260917.json` | seriesd3 | base | 162 | 92 | 56.8% |
| `lora_serving_eval__qwen3-30b-a3b-instruct-2507-tnr0-cleangold-product-batch25-schema-20260917.json` | setcx18 | base | 88 | 61 | 69.3% |
| `lora_serving_eval__qwen3-30b-a3b-thinking-2507-michel2_full-tnr4-cleangold-low-budget1024-schema-20260917.json` | seriesa16 | base | 133 | 91 | 68.4% |
| `lora_serving_eval__qwen3-30b-a3b-thinking-2507-michel2_full-tnr4-cleangold-low-budget1024-schema-20260917.json` | seriesb03 | base | 385 | 332 | 86.2% |
| `lora_serving_eval__qwen3-30b-a3b-thinking-2507-michel2_full-tnr4-cleangold-low-budget1024-schema-20260917.json` | seriesd3 | base | 162 | 114 | 70.4% |
| `lora_serving_eval__qwen3-30b-a3b-thinking-2507-michel2_full-tnr4-cleangold-low-budget1024-schema-20260917.json` | setcx18 | base | 88 | 66 | 75.0% |
| `lora_serving_eval__qwen3-30b-a3b-thinking-2507-tnr0-cleangold-product-batch25-schema-20260917.json` | seriesa16 | base | 133 | 80 | 60.2% |
| `lora_serving_eval__qwen3-30b-a3b-thinking-2507-tnr0-cleangold-product-batch25-schema-20260917.json` | seriesb03 | base | 385 | 274 | 71.2% |
| `lora_serving_eval__qwen3-30b-a3b-thinking-2507-tnr0-cleangold-product-batch25-schema-20260917.json` | seriesd3 | base | 162 | 92 | 56.8% |
| `lora_serving_eval__qwen3-30b-a3b-thinking-2507-tnr0-cleangold-product-batch25-schema-20260917.json` | setcx18 | base | 88 | 64 | 72.7% |
| `lora_serving_eval__qwen3-8b-q4km-default-local-9070xt-cleangold-low-budget1024-schema-20260917.json` | seriesa16 | base | 133 | 71 | 53.4% |
| `lora_serving_eval__qwen3-8b-q4km-default-local-9070xt-cleangold-low-budget1024-schema-20260917.json` | seriesb03 | base | 385 | 270 | 70.1% |
| `lora_serving_eval__qwen3-8b-q4km-default-local-9070xt-cleangold-low-budget1024-schema-20260917.json` | seriesd3 | base | 162 | 66 | 40.7% |
| `lora_serving_eval__qwen3-8b-q4km-default-local-9070xt-cleangold-low-budget1024-schema-20260917.json` | setcx18 | base | 88 | 60 | 68.2% |
| `lora_serving_eval__qwen3-8b-q4km-michel2-post616-local-9070xt-cleangold-low-budget1024-schema-20260924.json` | seriesa16 | base | 133 | 93 | 69.9% |
| `lora_serving_eval__qwen3-8b-q4km-michel2-post616-local-9070xt-cleangold-low-budget1024-schema-20260924.json` | seriesb03 | base | 385 | 300 | 77.9% |
| `lora_serving_eval__qwen3-8b-q4km-michel2-post616-local-9070xt-cleangold-low-budget1024-schema-20260924.json` | seriesd3 | base | 162 | 101 | 62.3% |
| `lora_serving_eval__qwen3-8b-q4km-michel2-post616-local-9070xt-cleangold-low-budget1024-schema-20260924.json` | setcx18 | base | 88 | 67 | 76.1% |
| `lora_serving_eval__qwen3-8b-q4km-michel2_full-local-9070xt-cleangold-low-budget1024-schema-20260917.json` | seriesa16 | base | 133 | 87 | 65.4% |
| `lora_serving_eval__qwen3-8b-q4km-michel2_full-local-9070xt-cleangold-low-budget1024-schema-20260917.json` | seriesb03 | base | 385 | 300 | 77.9% |
| `lora_serving_eval__qwen3-8b-q4km-michel2_full-local-9070xt-cleangold-low-budget1024-schema-20260917.json` | seriesd3 | base | 162 | 101 | 62.3% |
| `lora_serving_eval__qwen3-8b-q4km-michel2_full-local-9070xt-cleangold-low-budget1024-schema-20260917.json` | setcx18 | base | 88 | 63 | 71.6% |
| `lora_serving_eval__qwen3-8b-q4km-michel2_full-post616-local-9070xt-cleangold-low-budget1024-schema-20260924.json` | seriesa16 | base | 133 | 98 | 73.7% |
| `lora_serving_eval__qwen3-8b-q4km-michel2_full-post616-local-9070xt-cleangold-low-budget1024-schema-20260924.json` | seriesb03 | base | 385 | 311 | 80.8% |
| `lora_serving_eval__qwen3-8b-q4km-michel2_full-post616-local-9070xt-cleangold-low-budget1024-schema-20260924.json` | seriesd3 | base | 162 | 116 | 71.6% |
| `lora_serving_eval__qwen3-8b-q4km-michel2_full-post616-local-9070xt-cleangold-low-budget1024-schema-20260924.json` | setcx18 | base | 88 | 66 | 75.0% |
| `lora_serving_eval__qwen3-8b-q4km-michel2_shot-post616-local-9070xt-cleangold-low-budget1024-schema-20260924.json` | seriesa16 | base | 133 | 91 | 68.4% |
| `lora_serving_eval__qwen3-8b-q4km-michel2_shot-post616-local-9070xt-cleangold-low-budget1024-schema-20260924.json` | seriesb03 | base | 385 | 302 | 78.4% |
| `lora_serving_eval__qwen3-8b-q4km-michel2_shot-post616-local-9070xt-cleangold-low-budget1024-schema-20260924.json` | seriesd3 | base | 162 | 104 | 64.2% |
| `lora_serving_eval__qwen3-8b-q4km-michel2_shot-post616-local-9070xt-cleangold-low-budget1024-schema-20260924.json` | setcx18 | base | 88 | 64 | 72.7% |
| `lora_serving_eval__qwen35-9b-q4km-clean-gold-local-20260827.json` | seriesa16 | base | 133 | 46 | 34.6% |
| `lora_serving_eval__qwen35-9b-q4km-clean-gold-local-20260827.json` | seriesd3 | base | 162 | 60 | 37.0% |
| `lora_serving_eval__qwen35-9b-q4km-clean-gold-local-20260827.json` | setcx18 | base | 88 | 52 | 59.1% |
| `lora_serving_eval__qwen35-9b-q4km-default-local-9070xt-cleangold-low-budget1024-schema-20260917.json` | seriesa16 | base | 133 | 79 | 59.4% |
| `lora_serving_eval__qwen35-9b-q4km-default-local-9070xt-cleangold-low-budget1024-schema-20260917.json` | seriesb03 | base | 385 | 283 | 73.5% |
| `lora_serving_eval__qwen35-9b-q4km-default-local-9070xt-cleangold-low-budget1024-schema-20260917.json` | seriesd3 | base | 162 | 59 | 36.4% |
| `lora_serving_eval__qwen35-9b-q4km-default-local-9070xt-cleangold-low-budget1024-schema-20260917.json` | setcx18 | base | 88 | 60 | 68.2% |
| `lora_serving_eval__qwen35-9b-q4km-hardcases-clean-gold-repeat-20260828.json` | seriesa16 | base | 133 | 46 | 34.6% |
| `lora_serving_eval__qwen35-9b-q4km-hardcases-clean-gold-repeat-20260828.json` | seriesa16 | lora | 133 | 66 | 49.6% |
| `lora_serving_eval__qwen35-9b-q4km-hardcases-clean-gold-repeat-20260828.json` | seriesd3 | base | 162 | 60 | 37.0% |
| `lora_serving_eval__qwen35-9b-q4km-hardcases-clean-gold-repeat-20260828.json` | seriesd3 | lora | 162 | 55 | 34.0% |
| `lora_serving_eval__qwen35-9b-q4km-hardcases-clean-gold-repeat-20260828.json` | setcx18 | base | 88 | 52 | 59.1% |
| `lora_serving_eval__qwen35-9b-q4km-hardcases-clean-gold-repeat-20260828.json` | setcx18 | lora | 88 | 51 | 58.0% |
| `lora_serving_eval__qwen35-9b-q4km-michel2-post616-local-9070xt-cleangold-low-budget1024-schema-20260924.json` | seriesa16 | base | 133 | 99 | 74.4% |
| `lora_serving_eval__qwen35-9b-q4km-michel2-post616-local-9070xt-cleangold-low-budget1024-schema-20260924.json` | seriesb03 | base | 385 | 300 | 77.9% |
| `lora_serving_eval__qwen35-9b-q4km-michel2-post616-local-9070xt-cleangold-low-budget1024-schema-20260924.json` | seriesd3 | base | 162 | 78 | 48.1% |
| `lora_serving_eval__qwen35-9b-q4km-michel2-post616-local-9070xt-cleangold-low-budget1024-schema-20260924.json` | setcx18 | base | 88 | 64 | 72.7% |
| `lora_serving_eval__qwen35-9b-q4km-michel2_full-local-9070xt-cleangold-low-budget1024-schema-20260917.json` | seriesa16 | base | 133 | 97 | 72.9% |
| `lora_serving_eval__qwen35-9b-q4km-michel2_full-local-9070xt-cleangold-low-budget1024-schema-20260917.json` | seriesb03 | base | 385 | 318 | 82.6% |
| `lora_serving_eval__qwen35-9b-q4km-michel2_full-local-9070xt-cleangold-low-budget1024-schema-20260917.json` | seriesd3 | base | 162 | 76 | 46.9% |
| `lora_serving_eval__qwen35-9b-q4km-michel2_full-local-9070xt-cleangold-low-budget1024-schema-20260917.json` | setcx18 | base | 88 | 61 | 69.3% |
| `lora_serving_eval__qwen35-9b-q4km-michel2_full-post616-local-9070xt-cleangold-low-budget1024-schema-20260924.json` | seriesa16 | base | 133 | 101 | 75.9% |
| `lora_serving_eval__qwen35-9b-q4km-michel2_full-post616-local-9070xt-cleangold-low-budget1024-schema-20260924.json` | seriesb03 | base | 385 | 322 | 83.6% |
| `lora_serving_eval__qwen35-9b-q4km-michel2_full-post616-local-9070xt-cleangold-low-budget1024-schema-20260924.json` | seriesd3 | base | 162 | 85 | 52.5% |
| `lora_serving_eval__qwen35-9b-q4km-michel2_full-post616-local-9070xt-cleangold-low-budget1024-schema-20260924.json` | setcx18 | base | 88 | 67 | 76.1% |
| `lora_serving_eval__qwen35-9b-q4km-michel2_shot-post616-local-9070xt-cleangold-low-budget1024-schema-20260924.json` | seriesa16 | base | 133 | 93 | 69.9% |
| `lora_serving_eval__qwen35-9b-q4km-michel2_shot-post616-local-9070xt-cleangold-low-budget1024-schema-20260924.json` | seriesb03 | base | 385 | 313 | 81.3% |
| `lora_serving_eval__qwen35-9b-q4km-michel2_shot-post616-local-9070xt-cleangold-low-budget1024-schema-20260924.json` | seriesd3 | base | 162 | 73 | 45.1% |
| `lora_serving_eval__qwen35-9b-q4km-michel2_shot-post616-local-9070xt-cleangold-low-budget1024-schema-20260924.json` | setcx18 | base | 88 | 63 | 71.6% |
| `lora_serving_eval__qwen35-9b-q6k-baseline-clean-gold-local-20260827.json` | seriesa16 | base | 133 | 60 | 45.1% |
| `lora_serving_eval__qwen35-9b-q6k-baseline-clean-gold-local-20260827.json` | seriesd3 | base | 162 | 50 | 30.9% |
| `lora_serving_eval__qwen35-9b-q6k-baseline-clean-gold-local-20260827.json` | setcx18 | base | 88 | 57 | 64.8% |
| `lora_serving_eval__qwen35-9b-q6k-qwen35_9b_bf16_author_heldout_balanced-clean-gold-local-20260827.json` | seriesa16 | base | 133 | 60 | 45.1% |
| `lora_serving_eval__qwen35-9b-q6k-qwen35_9b_bf16_author_heldout_balanced-clean-gold-local-20260827.json` | seriesa16 | lora | 133 | 65 | 48.9% |
| `lora_serving_eval__qwen35-9b-q6k-qwen35_9b_bf16_author_heldout_balanced-clean-gold-local-20260827.json` | seriesd3 | base | 162 | 50 | 30.9% |
| `lora_serving_eval__qwen35-9b-q6k-qwen35_9b_bf16_author_heldout_balanced-clean-gold-local-20260827.json` | seriesd3 | lora | 162 | 55 | 34.0% |
| `lora_serving_eval__qwen35-9b-q6k-qwen35_9b_bf16_author_heldout_balanced-clean-gold-local-20260827.json` | setcx18 | base | 88 | 57 | 64.8% |
| `lora_serving_eval__qwen35-9b-q6k-qwen35_9b_bf16_author_heldout_balanced-clean-gold-local-20260827.json` | setcx18 | lora | 88 | 59 | 67.0% |
| `lora_serving_eval__qwen35-9b-q6k-qwen35_9b_bf16_speaker_hardcases_split_nonmajor-clean-gold-local-20260827.json` | seriesa16 | base | 133 | 60 | 45.1% |
| `lora_serving_eval__qwen35-9b-q6k-qwen35_9b_bf16_speaker_hardcases_split_nonmajor-clean-gold-local-20260827.json` | seriesa16 | lora | 133 | 65 | 48.9% |
| `lora_serving_eval__qwen35-9b-q6k-qwen35_9b_bf16_speaker_hardcases_split_nonmajor-clean-gold-local-20260827.json` | seriesd3 | base | 162 | 50 | 30.9% |
| `lora_serving_eval__qwen35-9b-q6k-qwen35_9b_bf16_speaker_hardcases_split_nonmajor-clean-gold-local-20260827.json` | seriesd3 | lora | 162 | 53 | 32.7% |
| `lora_serving_eval__qwen35-9b-q6k-qwen35_9b_bf16_speaker_hardcases_split_nonmajor-clean-gold-local-20260827.json` | setcx18 | base | 88 | 57 | 64.8% |
| `lora_serving_eval__qwen35-9b-q6k-qwen35_9b_bf16_speaker_hardcases_split_nonmajor-clean-gold-local-20260827.json` | setcx18 | lora | 88 | 52 | 59.1% |
| `lora_serving_eval__qwen35-9b-q6k-qwen35_9b_bf16_speaker_longcontext_tophalf_5epoch-clean-gold-local-20260827.json` | seriesa16 | base | 133 | 60 | 45.1% |
| `lora_serving_eval__qwen35-9b-q6k-qwen35_9b_bf16_speaker_longcontext_tophalf_5epoch-clean-gold-local-20260827.json` | seriesa16 | lora | 133 | 65 | 48.9% |
| `lora_serving_eval__qwen35-9b-q6k-qwen35_9b_bf16_speaker_longcontext_tophalf_5epoch-clean-gold-local-20260827.json` | seriesd3 | base | 162 | 50 | 30.9% |
| `lora_serving_eval__qwen35-9b-q6k-qwen35_9b_bf16_speaker_longcontext_tophalf_5epoch-clean-gold-local-20260827.json` | seriesd3 | lora | 162 | 56 | 34.6% |
| `lora_serving_eval__qwen35-9b-q6k-qwen35_9b_bf16_speaker_longcontext_tophalf_5epoch-clean-gold-local-20260827.json` | setcx18 | base | 88 | 57 | 64.8% |
| `lora_serving_eval__qwen35-9b-q6k-qwen35_9b_bf16_speaker_longcontext_tophalf_5epoch-clean-gold-local-20260827.json` | setcx18 | lora | 88 | 55 | 62.5% |
| `lora_serving_eval__qwen35-9b-q8-baseline-clean-gold-local-20260827.json` | seriesa16 | base | 133 | 55 | 41.4% |
| `lora_serving_eval__qwen35-9b-q8-baseline-clean-gold-local-20260827.json` | seriesd3 | base | 162 | 57 | 35.2% |
| `lora_serving_eval__qwen35-9b-q8-baseline-clean-gold-local-20260827.json` | setcx18 | base | 88 | 58 | 65.9% |
| `lora_serving_eval__qwen35-9b-q8-hardcases-clean-gold-repeat-20260828.json` | seriesa16 | base | 133 | 55 | 41.4% |
| `lora_serving_eval__qwen35-9b-q8-hardcases-clean-gold-repeat-20260828.json` | seriesa16 | lora | 133 | 63 | 47.4% |
| `lora_serving_eval__qwen35-9b-q8-hardcases-clean-gold-repeat-20260828.json` | seriesd3 | base | 162 | 57 | 35.2% |
| `lora_serving_eval__qwen35-9b-q8-hardcases-clean-gold-repeat-20260828.json` | seriesd3 | lora | 162 | 53 | 32.7% |
| `lora_serving_eval__qwen35-9b-q8-hardcases-clean-gold-repeat-20260828.json` | setcx18 | base | 88 | 58 | 65.9% |
| `lora_serving_eval__qwen35-9b-q8-hardcases-clean-gold-repeat-20260828.json` | setcx18 | lora | 88 | 49 | 55.7% |
| `lora_serving_eval__qwen35-9b-q8-qwen35_9b_bf16_author_heldout_balanced-clean-gold-local-20260827.json` | seriesa16 | base | 133 | 55 | 41.4% |
| `lora_serving_eval__qwen35-9b-q8-qwen35_9b_bf16_author_heldout_balanced-clean-gold-local-20260827.json` | seriesa16 | lora | 133 | 71 | 53.4% |
| `lora_serving_eval__qwen35-9b-q8-qwen35_9b_bf16_author_heldout_balanced-clean-gold-local-20260827.json` | seriesd3 | base | 162 | 57 | 35.2% |
| `lora_serving_eval__qwen35-9b-q8-qwen35_9b_bf16_author_heldout_balanced-clean-gold-local-20260827.json` | seriesd3 | lora | 162 | 55 | 34.0% |
| `lora_serving_eval__qwen35-9b-q8-qwen35_9b_bf16_author_heldout_balanced-clean-gold-local-20260827.json` | setcx18 | base | 88 | 58 | 65.9% |
| `lora_serving_eval__qwen35-9b-q8-qwen35_9b_bf16_author_heldout_balanced-clean-gold-local-20260827.json` | setcx18 | lora | 88 | 52 | 59.1% |
| `lora_serving_eval__qwen35-9b-q8-qwen35_9b_bf16_speaker_hardcases_split_nonmajor-clean-gold-local-20260827.json` | seriesa16 | base | 133 | 55 | 41.4% |
| `lora_serving_eval__qwen35-9b-q8-qwen35_9b_bf16_speaker_hardcases_split_nonmajor-clean-gold-local-20260827.json` | seriesa16 | lora | 133 | 63 | 47.4% |
| `lora_serving_eval__qwen35-9b-q8-qwen35_9b_bf16_speaker_hardcases_split_nonmajor-clean-gold-local-20260827.json` | seriesd3 | base | 162 | 57 | 35.2% |
| `lora_serving_eval__qwen35-9b-q8-qwen35_9b_bf16_speaker_hardcases_split_nonmajor-clean-gold-local-20260827.json` | seriesd3 | lora | 162 | 53 | 32.7% |
| `lora_serving_eval__qwen35-9b-q8-qwen35_9b_bf16_speaker_hardcases_split_nonmajor-clean-gold-local-20260827.json` | setcx18 | base | 88 | 58 | 65.9% |
| `lora_serving_eval__qwen35-9b-q8-qwen35_9b_bf16_speaker_hardcases_split_nonmajor-clean-gold-local-20260827.json` | setcx18 | lora | 88 | 49 | 55.7% |
| `lora_serving_eval__qwen35-9b-q8-qwen35_9b_bf16_speaker_longcontext_tophalf_5epoch-clean-gold-local-20260827.json` | seriesa16 | base | 133 | 55 | 41.4% |
| `lora_serving_eval__qwen35-9b-q8-qwen35_9b_bf16_speaker_longcontext_tophalf_5epoch-clean-gold-local-20260827.json` | seriesa16 | lora | 133 | 69 | 51.9% |
| `lora_serving_eval__qwen35-9b-q8-qwen35_9b_bf16_speaker_longcontext_tophalf_5epoch-clean-gold-local-20260827.json` | seriesd3 | base | 162 | 57 | 35.2% |
| `lora_serving_eval__qwen35-9b-q8-qwen35_9b_bf16_speaker_longcontext_tophalf_5epoch-clean-gold-local-20260827.json` | seriesd3 | lora | 162 | 54 | 33.3% |
| `lora_serving_eval__qwen35-9b-q8-qwen35_9b_bf16_speaker_longcontext_tophalf_5epoch-clean-gold-local-20260827.json` | setcx18 | base | 88 | 58 | 65.9% |
| `lora_serving_eval__qwen35-9b-q8-qwen35_9b_bf16_speaker_longcontext_tophalf_5epoch-clean-gold-local-20260827.json` | setcx18 | lora | 88 | 53 | 60.2% |
| `lora_serving_eval__qwen35_9b_bf16_author_heldout_balanced-q4km-clean-gold-local-20260827.json` | seriesa16 | base | 133 | 46 | 34.6% |
| `lora_serving_eval__qwen35_9b_bf16_author_heldout_balanced-q4km-clean-gold-local-20260827.json` | seriesa16 | lora | 133 | 70 | 52.6% |
| `lora_serving_eval__qwen35_9b_bf16_author_heldout_balanced-q4km-clean-gold-local-20260827.json` | seriesd3 | base | 162 | 60 | 37.0% |
| `lora_serving_eval__qwen35_9b_bf16_author_heldout_balanced-q4km-clean-gold-local-20260827.json` | seriesd3 | lora | 162 | 55 | 34.0% |
| `lora_serving_eval__qwen35_9b_bf16_author_heldout_balanced-q4km-clean-gold-local-20260827.json` | setcx18 | base | 88 | 52 | 59.1% |
| `lora_serving_eval__qwen35_9b_bf16_author_heldout_balanced-q4km-clean-gold-local-20260827.json` | setcx18 | lora | 88 | 53 | 60.2% |
| `lora_serving_eval__qwen35_9b_bf16_speaker_hardcases_split_nonmajor-q4km-clean-gold-local-20260827.json` | seriesa16 | base | 133 | 46 | 34.6% |
| `lora_serving_eval__qwen35_9b_bf16_speaker_hardcases_split_nonmajor-q4km-clean-gold-local-20260827.json` | seriesa16 | lora | 133 | 66 | 49.6% |
| `lora_serving_eval__qwen35_9b_bf16_speaker_hardcases_split_nonmajor-q4km-clean-gold-local-20260827.json` | seriesd3 | base | 162 | 60 | 37.0% |
| `lora_serving_eval__qwen35_9b_bf16_speaker_hardcases_split_nonmajor-q4km-clean-gold-local-20260827.json` | seriesd3 | lora | 162 | 55 | 34.0% |
| `lora_serving_eval__qwen35_9b_bf16_speaker_hardcases_split_nonmajor-q4km-clean-gold-local-20260827.json` | setcx18 | base | 88 | 52 | 59.1% |
| `lora_serving_eval__qwen35_9b_bf16_speaker_hardcases_split_nonmajor-q4km-clean-gold-local-20260827.json` | setcx18 | lora | 88 | 51 | 58.0% |
| `lora_serving_eval__qwen35_9b_bf16_speaker_longcontext_tophalf_5epoch-q4km-clean-gold-local-20260827.json` | seriesa16 | base | 133 | 46 | 34.6% |
| `lora_serving_eval__qwen35_9b_bf16_speaker_longcontext_tophalf_5epoch-q4km-clean-gold-local-20260827.json` | seriesa16 | lora | 133 | 68 | 51.1% |
| `lora_serving_eval__qwen35_9b_bf16_speaker_longcontext_tophalf_5epoch-q4km-clean-gold-local-20260827.json` | seriesd3 | base | 162 | 60 | 37.0% |
| `lora_serving_eval__qwen35_9b_bf16_speaker_longcontext_tophalf_5epoch-q4km-clean-gold-local-20260827.json` | seriesd3 | lora | 162 | 57 | 35.2% |
| `lora_serving_eval__qwen35_9b_bf16_speaker_longcontext_tophalf_5epoch-q4km-clean-gold-local-20260827.json` | setcx18 | base | 88 | 52 | 59.1% |
| `lora_serving_eval__qwen35_9b_bf16_speaker_longcontext_tophalf_5epoch-q4km-clean-gold-local-20260827.json` | setcx18 | lora | 88 | 47 | 53.4% |
| `lora_serving_eval__qwen36-35b-a3b-iq1m-rightsclean-michel2-adapter-tnr0-cleangold-michel2_full-reasoningoff-schema-20260917.json` | seriesa16 | base | 133 | 109 | 82.0% |
| `lora_serving_eval__qwen36-35b-a3b-iq1m-rightsclean-michel2-adapter-tnr0-cleangold-michel2_full-reasoningoff-schema-20260917.json` | seriesa16 | lora | 133 | 107 | 80.5% |
| `lora_serving_eval__qwen36-35b-a3b-iq1m-rightsclean-michel2-adapter-tnr0-cleangold-michel2_full-reasoningoff-schema-20260917.json` | seriesb03 | base | 385 | 329 | 85.5% |
| `lora_serving_eval__qwen36-35b-a3b-iq1m-rightsclean-michel2-adapter-tnr0-cleangold-michel2_full-reasoningoff-schema-20260917.json` | seriesb03 | lora | 385 | 348 | 90.4% |
| `lora_serving_eval__qwen36-35b-a3b-iq1m-rightsclean-michel2-adapter-tnr0-cleangold-michel2_full-reasoningoff-schema-20260917.json` | seriesd3 | base | 162 | 127 | 78.4% |
| `lora_serving_eval__qwen36-35b-a3b-iq1m-rightsclean-michel2-adapter-tnr0-cleangold-michel2_full-reasoningoff-schema-20260917.json` | seriesd3 | lora | 162 | 131 | 80.9% |
| `lora_serving_eval__qwen36-35b-a3b-iq1m-rightsclean-michel2-adapter-tnr0-cleangold-michel2_full-reasoningoff-schema-20260917.json` | setcx18 | base | 88 | 72 | 81.8% |
| `lora_serving_eval__qwen36-35b-a3b-iq1m-rightsclean-michel2-adapter-tnr0-cleangold-michel2_full-reasoningoff-schema-20260917.json` | setcx18 | lora | 88 | 74 | 84.1% |
| `lora_serving_eval__qwen36-35b-a3b-iq1m-rightsclean-michel2-adapter-tnr0-cleangold-michel2_full-reasoningon-schema-20260917.json` | seriesa16 | base | 133 | 115 | 86.5% |
| `lora_serving_eval__qwen36-35b-a3b-iq1m-rightsclean-michel2-adapter-tnr0-cleangold-michel2_full-reasoningon-schema-20260917.json` | seriesa16 | lora | 133 | 105 | 78.9% |
| `lora_serving_eval__qwen36-35b-a3b-iq1m-rightsclean-michel2-adapter-tnr0-cleangold-michel2_full-reasoningon-schema-20260917.json` | seriesb03 | base | 385 | 338 | 87.8% |
| `lora_serving_eval__qwen36-35b-a3b-iq1m-rightsclean-michel2-adapter-tnr0-cleangold-michel2_full-reasoningon-schema-20260917.json` | seriesb03 | lora | 385 | 348 | 90.4% |
| `lora_serving_eval__qwen36-35b-a3b-iq1m-rightsclean-michel2-adapter-tnr0-cleangold-michel2_full-reasoningon-schema-20260917.json` | seriesd3 | base | 162 | 149 | 92.0% |
| `lora_serving_eval__qwen36-35b-a3b-iq1m-rightsclean-michel2-adapter-tnr0-cleangold-michel2_full-reasoningon-schema-20260917.json` | seriesd3 | lora | 162 | 129 | 79.6% |
| `lora_serving_eval__qwen36-35b-a3b-iq1m-rightsclean-michel2-adapter-tnr0-cleangold-michel2_full-reasoningon-schema-20260917.json` | setcx18 | base | 88 | 70 | 79.5% |
| `lora_serving_eval__qwen36-35b-a3b-iq1m-rightsclean-michel2-adapter-tnr0-cleangold-michel2_full-reasoningon-schema-20260917.json` | setcx18 | lora | 88 | 71 | 80.7% |
| `lora_serving_eval__qwen36-35b-a3b-iq1m-thinking-michel2_full-tnr0-cleangold-low-budget1024-schema-20260917.json` | seriesa16 | base | 133 | 111 | 83.5% |
| `lora_serving_eval__qwen36-35b-a3b-iq1m-thinking-michel2_full-tnr0-cleangold-low-budget1024-schema-20260917.json` | seriesb03 | base | 385 | 338 | 87.8% |
| `lora_serving_eval__qwen36-35b-a3b-iq1m-thinking-michel2_full-tnr0-cleangold-low-budget1024-schema-20260917.json` | seriesd3 | base | 162 | 132 | 81.5% |
| `lora_serving_eval__qwen36-35b-a3b-iq1m-thinking-michel2_full-tnr0-cleangold-low-budget1024-schema-20260917.json` | setcx18 | base | 88 | 72 | 81.8% |
| `lora_serving_eval__qwen36-35b-a3b-iq2xxs-rightsclean-michel2-adapter-tnr0-cleangold-michel2_full-reasoningon-schema-20260917.json` | seriesa16 | base | 133 | 124 | 93.2% |
| `lora_serving_eval__qwen36-35b-a3b-iq2xxs-rightsclean-michel2-adapter-tnr0-cleangold-michel2_full-reasoningon-schema-20260917.json` | seriesa16 | lora | 133 | 114 | 85.7% |
| `lora_serving_eval__qwen36-35b-a3b-iq2xxs-rightsclean-michel2-adapter-tnr0-cleangold-michel2_full-reasoningon-schema-20260917.json` | seriesb03 | base | 385 | 352 | 91.4% |
| `lora_serving_eval__qwen36-35b-a3b-iq2xxs-rightsclean-michel2-adapter-tnr0-cleangold-michel2_full-reasoningon-schema-20260917.json` | seriesb03 | lora | 385 | 349 | 90.6% |
| `lora_serving_eval__qwen36-35b-a3b-iq2xxs-rightsclean-michel2-adapter-tnr0-cleangold-michel2_full-reasoningon-schema-20260917.json` | seriesd3 | base | 162 | 132 | 81.5% |
| `lora_serving_eval__qwen36-35b-a3b-iq2xxs-rightsclean-michel2-adapter-tnr0-cleangold-michel2_full-reasoningon-schema-20260917.json` | seriesd3 | lora | 162 | 145 | 89.5% |
| `lora_serving_eval__qwen36-35b-a3b-iq2xxs-rightsclean-michel2-adapter-tnr0-cleangold-michel2_full-reasoningon-schema-20260917.json` | setcx18 | base | 88 | 70 | 79.5% |
| `lora_serving_eval__qwen36-35b-a3b-iq2xxs-rightsclean-michel2-adapter-tnr0-cleangold-michel2_full-reasoningon-schema-20260917.json` | setcx18 | lora | 88 | 67 | 76.1% |
| `lora_serving_eval__qwen36-35b-a3b-iq2xxs-thinking-michel2_full-tnr0-cleangold-low-budget1024-schema-20260917.json` | seriesa16 | base | 133 | 118 | 88.7% |
| `lora_serving_eval__qwen36-35b-a3b-iq2xxs-thinking-michel2_full-tnr0-cleangold-low-budget1024-schema-20260917.json` | seriesb03 | base | 385 | 353 | 91.7% |
| `lora_serving_eval__qwen36-35b-a3b-iq2xxs-thinking-michel2_full-tnr0-cleangold-low-budget1024-schema-20260917.json` | seriesd3 | base | 162 | 131 | 80.9% |
| `lora_serving_eval__qwen36-35b-a3b-iq2xxs-thinking-michel2_full-tnr0-cleangold-low-budget1024-schema-20260917.json` | setcx18 | base | 88 | 72 | 81.8% |
| `lora_serving_eval__qwen36-35b-a3b-iq3xxs-rightsclean-michel2-adapter-tnr0-cleangold-michel2_full-reasoningon-schema-20260917.json` | seriesa16 | base | 133 | 121 | 91.0% |
| `lora_serving_eval__qwen36-35b-a3b-iq3xxs-rightsclean-michel2-adapter-tnr0-cleangold-michel2_full-reasoningon-schema-20260917.json` | seriesa16 | lora | 133 | 111 | 83.5% |
| `lora_serving_eval__qwen36-35b-a3b-iq3xxs-rightsclean-michel2-adapter-tnr0-cleangold-michel2_full-reasoningon-schema-20260917.json` | seriesb03 | base | 385 | 351 | 91.2% |
| `lora_serving_eval__qwen36-35b-a3b-iq3xxs-rightsclean-michel2-adapter-tnr0-cleangold-michel2_full-reasoningon-schema-20260917.json` | seriesb03 | lora | 385 | 355 | 92.2% |
| `lora_serving_eval__qwen36-35b-a3b-iq3xxs-rightsclean-michel2-adapter-tnr0-cleangold-michel2_full-reasoningon-schema-20260917.json` | seriesd3 | base | 162 | 130 | 80.2% |
| `lora_serving_eval__qwen36-35b-a3b-iq3xxs-rightsclean-michel2-adapter-tnr0-cleangold-michel2_full-reasoningon-schema-20260917.json` | seriesd3 | lora | 162 | 129 | 79.6% |
| `lora_serving_eval__qwen36-35b-a3b-iq3xxs-rightsclean-michel2-adapter-tnr0-cleangold-michel2_full-reasoningon-schema-20260917.json` | setcx18 | base | 88 | 70 | 79.5% |
| `lora_serving_eval__qwen36-35b-a3b-iq3xxs-rightsclean-michel2-adapter-tnr0-cleangold-michel2_full-reasoningon-schema-20260917.json` | setcx18 | lora | 88 | 70 | 79.5% |
| `lora_serving_eval__qwen36-35b-a3b-iq3xxs-thinking-michel2_full-tnr2-cleangold-low-budget1024-schema-20260917.json` | seriesa16 | base | 133 | 118 | 88.7% |
| `lora_serving_eval__qwen36-35b-a3b-iq3xxs-thinking-michel2_full-tnr2-cleangold-low-budget1024-schema-20260917.json` | seriesb03 | base | 385 | 352 | 91.4% |
| `lora_serving_eval__qwen36-35b-a3b-iq3xxs-thinking-michel2_full-tnr2-cleangold-low-budget1024-schema-20260917.json` | seriesd3 | base | 162 | 133 | 82.1% |
| `lora_serving_eval__qwen36-35b-a3b-iq3xxs-thinking-michel2_full-tnr2-cleangold-low-budget1024-schema-20260917.json` | setcx18 | base | 88 | 73 | 83.0% |
| `lora_serving_eval__qwen36-35b-a3b-q4kxl-rightsclean-michel2-adapter-tnr0-cleangold-michel2_full-reasoningon-schema-20260917.json` | seriesa16 | base | 133 | 122 | 91.7% |
| `lora_serving_eval__qwen36-35b-a3b-q4kxl-rightsclean-michel2-adapter-tnr0-cleangold-michel2_full-reasoningon-schema-20260917.json` | seriesa16 | lora | 133 | 111 | 83.5% |
| `lora_serving_eval__qwen36-35b-a3b-q4kxl-rightsclean-michel2-adapter-tnr0-cleangold-michel2_full-reasoningon-schema-20260917.json` | seriesb03 | base | 385 | 349 | 90.6% |
| `lora_serving_eval__qwen36-35b-a3b-q4kxl-rightsclean-michel2-adapter-tnr0-cleangold-michel2_full-reasoningon-schema-20260917.json` | seriesb03 | lora | 385 | 353 | 91.7% |
| `lora_serving_eval__qwen36-35b-a3b-q4kxl-rightsclean-michel2-adapter-tnr0-cleangold-michel2_full-reasoningon-schema-20260917.json` | seriesd3 | base | 162 | 156 | 96.3% |
| `lora_serving_eval__qwen36-35b-a3b-q4kxl-rightsclean-michel2-adapter-tnr0-cleangold-michel2_full-reasoningon-schema-20260917.json` | seriesd3 | lora | 162 | 142 | 87.7% |
| `lora_serving_eval__qwen36-35b-a3b-q4kxl-rightsclean-michel2-adapter-tnr0-cleangold-michel2_full-reasoningon-schema-20260917.json` | setcx18 | base | 88 | 70 | 79.5% |
| `lora_serving_eval__qwen36-35b-a3b-q4kxl-rightsclean-michel2-adapter-tnr0-cleangold-michel2_full-reasoningon-schema-20260917.json` | setcx18 | lora | 88 | 74 | 84.1% |
| `lora_serving_eval__qwen36-35b-a3b-thinking-michel-tnr0-cleangold-low-budget1024-schema-20260917.json` | seriesa16 | base | 133 | 118 | 88.7% |
| `lora_serving_eval__qwen36-35b-a3b-thinking-michel-tnr0-cleangold-low-budget1024-schema-20260917.json` | seriesb03 | base | 385 | 340 | 88.3% |
| `lora_serving_eval__qwen36-35b-a3b-thinking-michel-tnr0-cleangold-low-budget1024-schema-20260917.json` | seriesd3 | base | 162 | 134 | 82.7% |
| `lora_serving_eval__qwen36-35b-a3b-thinking-michel-tnr0-cleangold-low-budget1024-schema-20260917.json` | setcx18 | base | 88 | 73 | 83.0% |
| `lora_serving_eval__qwen36-35b-a3b-thinking-michel2-tnr0-cleangold-low-budget1024-schema-20260917.json` | seriesa16 | base | 133 | 116 | 87.2% |
| `lora_serving_eval__qwen36-35b-a3b-thinking-michel2-tnr0-cleangold-low-budget1024-schema-20260917.json` | seriesb03 | base | 385 | 348 | 90.4% |
| `lora_serving_eval__qwen36-35b-a3b-thinking-michel2-tnr0-cleangold-low-budget1024-schema-20260917.json` | seriesd3 | base | 162 | 135 | 83.3% |
| `lora_serving_eval__qwen36-35b-a3b-thinking-michel2-tnr0-cleangold-low-budget1024-schema-20260917.json` | setcx18 | base | 88 | 73 | 83.0% |
| `lora_serving_eval__qwen36-35b-a3b-thinking-michel2_full-tnr0-cleangold-low-budget1024-schema-20260917.json` | seriesa16 | base | 133 | 119 | 89.5% |
| `lora_serving_eval__qwen36-35b-a3b-thinking-michel2_full-tnr0-cleangold-low-budget1024-schema-20260917.json` | seriesb03 | base | 385 | 353 | 91.7% |
| `lora_serving_eval__qwen36-35b-a3b-thinking-michel2_full-tnr0-cleangold-low-budget1024-schema-20260917.json` | seriesd3 | base | 162 | 144 | 88.9% |
| `lora_serving_eval__qwen36-35b-a3b-thinking-michel2_full-tnr0-cleangold-low-budget1024-schema-20260917.json` | setcx18 | base | 88 | 72 | 81.8% |
| `lora_serving_eval__qwen36-35b-a3b-thinking-michel2_shot-tnr0-cleangold-low-budget1024-schema-20260917.json` | seriesa16 | base | 133 | 115 | 86.5% |
| `lora_serving_eval__qwen36-35b-a3b-thinking-michel2_shot-tnr0-cleangold-low-budget1024-schema-20260917.json` | seriesb03 | base | 385 | 339 | 88.1% |
| `lora_serving_eval__qwen36-35b-a3b-thinking-michel2_shot-tnr0-cleangold-low-budget1024-schema-20260917.json` | seriesd3 | base | 162 | 139 | 85.8% |
| `lora_serving_eval__qwen36-35b-a3b-thinking-michel2_shot-tnr0-cleangold-low-budget1024-schema-20260917.json` | setcx18 | base | 88 | 72 | 81.8% |
| `lora_serving_eval__qwen36-q4km-untuned-clean-gold.json` | seriesa16 | base | 133 | 97 | 72.9% |
| `lora_serving_eval__qwen36-q4km-untuned-clean-gold.json` | seriesd3 | base | 162 | 103 | 63.6% |
| `lora_serving_eval__qwen36-q4km-untuned-clean-gold.json` | setcx18 | base | 88 | 65 | 73.9% |
| `lora_serving_eval__qwen38-27b-iq2-xxs-rightsclean-michel2-adapter-tnr4-cleangold-michel2_full-reasoningon-schema-20260917.json` | seriesa16 | base | 133 | 112 | 84.2% |
| `lora_serving_eval__qwen38-27b-iq2-xxs-rightsclean-michel2-adapter-tnr4-cleangold-michel2_full-reasoningon-schema-20260917.json` | seriesa16 | lora | 133 | 114 | 85.7% |
| `lora_serving_eval__qwen38-27b-iq2-xxs-rightsclean-michel2-adapter-tnr4-cleangold-michel2_full-reasoningon-schema-20260917.json` | seriesb03 | base | 385 | 329 | 85.5% |
| `lora_serving_eval__qwen38-27b-iq2-xxs-rightsclean-michel2-adapter-tnr4-cleangold-michel2_full-reasoningon-schema-20260917.json` | seriesb03 | lora | 385 | 347 | 90.1% |
| `lora_serving_eval__qwen38-27b-iq2-xxs-rightsclean-michel2-adapter-tnr4-cleangold-michel2_full-reasoningon-schema-20260917.json` | seriesd3 | base | 162 | 128 | 79.0% |
| `lora_serving_eval__qwen38-27b-iq2-xxs-rightsclean-michel2-adapter-tnr4-cleangold-michel2_full-reasoningon-schema-20260917.json` | seriesd3 | lora | 162 | 127 | 78.4% |
| `lora_serving_eval__qwen38-27b-iq2-xxs-rightsclean-michel2-adapter-tnr4-cleangold-michel2_full-reasoningon-schema-20260917.json` | setcx18 | base | 88 | 69 | 78.4% |
| `lora_serving_eval__qwen38-27b-iq2-xxs-rightsclean-michel2-adapter-tnr4-cleangold-michel2_full-reasoningon-schema-20260917.json` | setcx18 | lora | 88 | 70 | 79.5% |
| `lora_serving_eval__qwen38-27b-iq2xxs-michel2_full-tnr2-cleangold-low-budget1024-schema-20260917.json` | seriesa16 | base | 133 | 112 | 84.2% |
| `lora_serving_eval__qwen38-27b-iq2xxs-michel2_full-tnr2-cleangold-low-budget1024-schema-20260917.json` | seriesb03 | base | 385 | 329 | 85.5% |
| `lora_serving_eval__qwen38-27b-iq2xxs-michel2_full-tnr2-cleangold-low-budget1024-schema-20260917.json` | seriesd3 | base | 162 | 128 | 79.0% |
| `lora_serving_eval__qwen38-27b-iq2xxs-michel2_full-tnr2-cleangold-low-budget1024-schema-20260917.json` | setcx18 | base | 88 | 69 | 78.4% |
| `lora_serving_eval__qwen38-27b-q3-k-xl-rightsclean-michel2-adapter-tnr4-cleangold-michel2_full-reasoningon-schema-20260917.json` | seriesa16 | base | 133 | 121 | 91.0% |
| `lora_serving_eval__qwen38-27b-q3-k-xl-rightsclean-michel2-adapter-tnr4-cleangold-michel2_full-reasoningon-schema-20260917.json` | seriesa16 | lora | 133 | 115 | 86.5% |
| `lora_serving_eval__qwen38-27b-q3-k-xl-rightsclean-michel2-adapter-tnr4-cleangold-michel2_full-reasoningon-schema-20260917.json` | seriesb03 | base | 385 | 342 | 88.8% |
| `lora_serving_eval__qwen38-27b-q3-k-xl-rightsclean-michel2-adapter-tnr4-cleangold-michel2_full-reasoningon-schema-20260917.json` | seriesb03 | lora | 385 | 362 | 94.0% |
| `lora_serving_eval__qwen38-27b-q3-k-xl-rightsclean-michel2-adapter-tnr4-cleangold-michel2_full-reasoningon-schema-20260917.json` | seriesd3 | base | 162 | 132 | 81.5% |
| `lora_serving_eval__qwen38-27b-q3-k-xl-rightsclean-michel2-adapter-tnr4-cleangold-michel2_full-reasoningon-schema-20260917.json` | seriesd3 | lora | 162 | 133 | 82.1% |
| `lora_serving_eval__qwen38-27b-q3-k-xl-rightsclean-michel2-adapter-tnr4-cleangold-michel2_full-reasoningon-schema-20260917.json` | setcx18 | base | 88 | 77 | 87.5% |
| `lora_serving_eval__qwen38-27b-q3-k-xl-rightsclean-michel2-adapter-tnr4-cleangold-michel2_full-reasoningon-schema-20260917.json` | setcx18 | lora | 88 | 72 | 81.8% |
| `lora_serving_eval__qwen38-27b-q3kxl-michel2_full-tnr2-cleangold-low-budget1024-schema-20260917.json` | seriesa16 | base | 133 | 121 | 91.0% |
| `lora_serving_eval__qwen38-27b-q3kxl-michel2_full-tnr2-cleangold-low-budget1024-schema-20260917.json` | seriesb03 | base | 385 | 342 | 88.8% |
| `lora_serving_eval__qwen38-27b-q3kxl-michel2_full-tnr2-cleangold-low-budget1024-schema-20260917.json` | seriesd3 | base | 162 | 132 | 81.5% |
| `lora_serving_eval__qwen38-27b-q3kxl-michel2_full-tnr2-cleangold-low-budget1024-schema-20260917.json` | setcx18 | base | 88 | 77 | 87.5% |
| `lora_serving_eval__qwen38-27b-q4-k-m-rightsclean-michel2-adapter-tnr4-cleangold-michel2_full-reasoningoff-schema-20260917.json` | seriesa16 | base | 133 | 118 | 88.7% |
| `lora_serving_eval__qwen38-27b-q4-k-m-rightsclean-michel2-adapter-tnr4-cleangold-michel2_full-reasoningoff-schema-20260917.json` | seriesa16 | lora | 133 | 115 | 86.5% |
| `lora_serving_eval__qwen38-27b-q4-k-m-rightsclean-michel2-adapter-tnr4-cleangold-michel2_full-reasoningoff-schema-20260917.json` | seriesb03 | base | 385 | 350 | 90.9% |
| `lora_serving_eval__qwen38-27b-q4-k-m-rightsclean-michel2-adapter-tnr4-cleangold-michel2_full-reasoningoff-schema-20260917.json` | seriesb03 | lora | 385 | 361 | 93.8% |
| `lora_serving_eval__qwen38-27b-q4-k-m-rightsclean-michel2-adapter-tnr4-cleangold-michel2_full-reasoningoff-schema-20260917.json` | seriesd3 | base | 162 | 133 | 82.1% |
| `lora_serving_eval__qwen38-27b-q4-k-m-rightsclean-michel2-adapter-tnr4-cleangold-michel2_full-reasoningoff-schema-20260917.json` | seriesd3 | lora | 162 | 132 | 81.5% |
| `lora_serving_eval__qwen38-27b-q4-k-m-rightsclean-michel2-adapter-tnr4-cleangold-michel2_full-reasoningoff-schema-20260917.json` | setcx18 | base | 88 | 70 | 79.5% |
| `lora_serving_eval__qwen38-27b-q4-k-m-rightsclean-michel2-adapter-tnr4-cleangold-michel2_full-reasoningoff-schema-20260917.json` | setcx18 | lora | 88 | 70 | 79.5% |
| `lora_serving_eval__qwen38-27b-q4-k-m-rightsclean-michel2-adapter-tnr4-cleangold-michel2_full-reasoningon-schema-20260917.json` | seriesa16 | base | 133 | 122 | 91.7% |
| `lora_serving_eval__qwen38-27b-q4-k-m-rightsclean-michel2-adapter-tnr4-cleangold-michel2_full-reasoningon-schema-20260917.json` | seriesa16 | lora | 133 | 119 | 89.5% |
| `lora_serving_eval__qwen38-27b-q4-k-m-rightsclean-michel2-adapter-tnr4-cleangold-michel2_full-reasoningon-schema-20260917.json` | seriesb03 | base | 385 | 355 | 92.2% |
| `lora_serving_eval__qwen38-27b-q4-k-m-rightsclean-michel2-adapter-tnr4-cleangold-michel2_full-reasoningon-schema-20260917.json` | seriesb03 | lora | 385 | 361 | 93.8% |
| `lora_serving_eval__qwen38-27b-q4-k-m-rightsclean-michel2-adapter-tnr4-cleangold-michel2_full-reasoningon-schema-20260917.json` | seriesd3 | base | 162 | 136 | 84.0% |
| `lora_serving_eval__qwen38-27b-q4-k-m-rightsclean-michel2-adapter-tnr4-cleangold-michel2_full-reasoningon-schema-20260917.json` | seriesd3 | lora | 162 | 134 | 82.7% |
| `lora_serving_eval__qwen38-27b-q4-k-m-rightsclean-michel2-adapter-tnr4-cleangold-michel2_full-reasoningon-schema-20260917.json` | setcx18 | base | 88 | 77 | 87.5% |
| `lora_serving_eval__qwen38-27b-q4-k-m-rightsclean-michel2-adapter-tnr4-cleangold-michel2_full-reasoningon-schema-20260917.json` | setcx18 | lora | 88 | 76 | 86.4% |
| `lora_serving_eval__qwen38-27b-q4km-michel-tnr0-cleangold-low-budget1024-schema-20260917.json` | seriesa16 | base | 133 | 110 | 82.7% |
| `lora_serving_eval__qwen38-27b-q4km-michel-tnr0-cleangold-low-budget1024-schema-20260917.json` | seriesb03 | base | 385 | 337 | 87.5% |
| `lora_serving_eval__qwen38-27b-q4km-michel-tnr0-cleangold-low-budget1024-schema-20260917.json` | seriesd3 | base | 162 | 131 | 80.9% |
| `lora_serving_eval__qwen38-27b-q4km-michel-tnr0-cleangold-low-budget1024-schema-20260917.json` | setcx18 | base | 88 | 73 | 83.0% |
| `lora_serving_eval__qwen38-27b-q4km-michel2-tnr0-cleangold-low-budget1024-schema-20260917.json` | seriesa16 | base | 133 | 118 | 88.7% |
| `lora_serving_eval__qwen38-27b-q4km-michel2-tnr0-cleangold-low-budget1024-schema-20260917.json` | seriesb03 | base | 385 | 363 | 94.3% |
| `lora_serving_eval__qwen38-27b-q4km-michel2-tnr0-cleangold-low-budget1024-schema-20260917.json` | seriesd3 | base | 162 | 139 | 85.8% |
| `lora_serving_eval__qwen38-27b-q4km-michel2-tnr0-cleangold-low-budget1024-schema-20260917.json` | setcx18 | base | 88 | 78 | 88.6% |
| `lora_serving_eval__qwen38-27b-q4km-michel2_full-tnr0-cleangold-low-budget1024-schema-20260917.json` | seriesa16 | base | 133 | 122 | 91.7% |
| `lora_serving_eval__qwen38-27b-q4km-michel2_full-tnr0-cleangold-low-budget1024-schema-20260917.json` | seriesb03 | base | 385 | 355 | 92.2% |
| `lora_serving_eval__qwen38-27b-q4km-michel2_full-tnr0-cleangold-low-budget1024-schema-20260917.json` | seriesd3 | base | 162 | 136 | 84.0% |
| `lora_serving_eval__qwen38-27b-q4km-michel2_full-tnr0-cleangold-low-budget1024-schema-20260917.json` | setcx18 | base | 88 | 77 | 87.5% |
| `lora_serving_eval__qwen38-27b-q4km-michel2_shot-tnr0-cleangold-low-budget1024-schema-20260917.json` | seriesa16 | base | 133 | 115 | 86.5% |
| `lora_serving_eval__qwen38-27b-q4km-michel2_shot-tnr0-cleangold-low-budget1024-schema-20260917.json` | seriesb03 | base | 385 | 350 | 90.9% |
| `lora_serving_eval__qwen38-27b-q4km-michel2_shot-tnr0-cleangold-low-budget1024-schema-20260917.json` | seriesd3 | base | 162 | 153 | 94.4% |
| `lora_serving_eval__qwen38-27b-q4km-michel2_shot-tnr0-cleangold-low-budget1024-schema-20260917.json` | setcx18 | base | 88 | 74 | 84.1% |
| `lora_serving_eval__qwen38-author-balanced-Q6_K-a6000-20260901.json` | seriesa16 | base | 133 | 97 | 72.9% |
| `lora_serving_eval__qwen38-author-balanced-Q6_K-a6000-20260901.json` | seriesa16 | base-contract | 133 | 0 | 0.0% |
| `lora_serving_eval__qwen38-author-balanced-Q6_K-a6000-20260901.json` | seriesa16 | lora | 133 | 95 | 71.4% |
| `lora_serving_eval__qwen38-author-balanced-Q6_K-a6000-20260901.json` | seriesa16 | lora-contract | 133 | 0 | 0.0% |
| `lora_serving_eval__qwen38-author-balanced-Q6_K-a6000-20260901.json` | seriesa16 | scale025 | 133 | 101 | 75.9% |
| `lora_serving_eval__qwen38-author-balanced-Q6_K-a6000-20260901.json` | seriesa16 | scale050 | 133 | 103 | 77.4% |
| `lora_serving_eval__qwen38-author-balanced-Q6_K-a6000-20260901.json` | seriesa16 | scale075 | 133 | 101 | 75.9% |
| `lora_serving_eval__qwen38-author-balanced-Q6_K-a6000-20260901.json` | seriesd3 | base | 162 | 112 | 69.1% |
| `lora_serving_eval__qwen38-author-balanced-Q6_K-a6000-20260901.json` | seriesd3 | base-contract | 162 | 0 | 0.0% |
| `lora_serving_eval__qwen38-author-balanced-Q6_K-a6000-20260901.json` | seriesd3 | lora | 162 | 87 | 53.7% |
| `lora_serving_eval__qwen38-author-balanced-Q6_K-a6000-20260901.json` | seriesd3 | lora-contract | 162 | 0 | 0.0% |
| `lora_serving_eval__qwen38-author-balanced-Q6_K-a6000-20260901.json` | seriesd3 | scale025 | 162 | 111 | 68.5% |
| `lora_serving_eval__qwen38-author-balanced-Q6_K-a6000-20260901.json` | seriesd3 | scale050 | 162 | 103 | 63.6% |
| `lora_serving_eval__qwen38-author-balanced-Q6_K-a6000-20260901.json` | seriesd3 | scale075 | 162 | 95 | 58.6% |
| `lora_serving_eval__qwen38-author-balanced-Q6_K-a6000-20260901.json` | setcx18 | base | 88 | 66 | 75.0% |
| `lora_serving_eval__qwen38-author-balanced-Q6_K-a6000-20260901.json` | setcx18 | base-contract | 88 | 0 | 0.0% |
| `lora_serving_eval__qwen38-author-balanced-Q6_K-a6000-20260901.json` | setcx18 | lora | 88 | 67 | 76.1% |
| `lora_serving_eval__qwen38-author-balanced-Q6_K-a6000-20260901.json` | setcx18 | lora-contract | 88 | 0 | 0.0% |
| `lora_serving_eval__qwen38-author-balanced-Q6_K-a6000-20260901.json` | setcx18 | scale025 | 88 | 66 | 75.0% |
| `lora_serving_eval__qwen38-author-balanced-Q6_K-a6000-20260901.json` | setcx18 | scale050 | 88 | 66 | 75.0% |
| `lora_serving_eval__qwen38-author-balanced-Q6_K-a6000-20260901.json` | setcx18 | scale075 | 88 | 68 | 77.3% |
| `lora_serving_eval__qwen38-author-balanced-Q8_0-a6000-20260901.json` | seriesa16 | base | 133 | 94 | 70.7% |
| `lora_serving_eval__qwen38-author-balanced-Q8_0-a6000-20260901.json` | seriesa16 | base-contract | 133 | 0 | 0.0% |
| `lora_serving_eval__qwen38-author-balanced-Q8_0-a6000-20260901.json` | seriesa16 | lora | 133 | 96 | 72.2% |
| `lora_serving_eval__qwen38-author-balanced-Q8_0-a6000-20260901.json` | seriesa16 | lora-contract | 133 | 0 | 0.0% |
| `lora_serving_eval__qwen38-author-balanced-Q8_0-a6000-20260901.json` | seriesa16 | scale025 | 133 | 102 | 76.7% |
| `lora_serving_eval__qwen38-author-balanced-Q8_0-a6000-20260901.json` | seriesa16 | scale050 | 133 | 102 | 76.7% |
| `lora_serving_eval__qwen38-author-balanced-Q8_0-a6000-20260901.json` | seriesa16 | scale075 | 133 | 102 | 76.7% |
| `lora_serving_eval__qwen38-author-balanced-Q8_0-a6000-20260901.json` | seriesd3 | base | 162 | 111 | 68.5% |
| `lora_serving_eval__qwen38-author-balanced-Q8_0-a6000-20260901.json` | seriesd3 | base-contract | 162 | 0 | 0.0% |
| `lora_serving_eval__qwen38-author-balanced-Q8_0-a6000-20260901.json` | seriesd3 | lora | 162 | 93 | 57.4% |
| `lora_serving_eval__qwen38-author-balanced-Q8_0-a6000-20260901.json` | seriesd3 | lora-contract | 162 | 0 | 0.0% |
| `lora_serving_eval__qwen38-author-balanced-Q8_0-a6000-20260901.json` | seriesd3 | scale025 | 162 | 107 | 66.0% |
| `lora_serving_eval__qwen38-author-balanced-Q8_0-a6000-20260901.json` | seriesd3 | scale050 | 162 | 101 | 62.3% |
| `lora_serving_eval__qwen38-author-balanced-Q8_0-a6000-20260901.json` | seriesd3 | scale075 | 162 | 91 | 56.2% |
| `lora_serving_eval__qwen38-author-balanced-Q8_0-a6000-20260901.json` | setcx18 | base | 88 | 66 | 75.0% |
| `lora_serving_eval__qwen38-author-balanced-Q8_0-a6000-20260901.json` | setcx18 | base-contract | 88 | 0 | 0.0% |
| `lora_serving_eval__qwen38-author-balanced-Q8_0-a6000-20260901.json` | setcx18 | lora | 88 | 64 | 72.7% |
| `lora_serving_eval__qwen38-author-balanced-Q8_0-a6000-20260901.json` | setcx18 | lora-contract | 88 | 0 | 0.0% |
| `lora_serving_eval__qwen38-author-balanced-Q8_0-a6000-20260901.json` | setcx18 | scale025 | 88 | 66 | 75.0% |
| `lora_serving_eval__qwen38-author-balanced-Q8_0-a6000-20260901.json` | setcx18 | scale050 | 88 | 68 | 77.3% |
| `lora_serving_eval__qwen38-author-balanced-Q8_0-a6000-20260901.json` | setcx18 | scale075 | 88 | 68 | 77.3% |
| `lora_serving_eval__qwen38-author-balanced-UD-Q2_K_XL-a6000-tnr0-20260902.json` | seriesa16 | base | 133 | 96 | 72.2% |
| `lora_serving_eval__qwen38-author-balanced-UD-Q2_K_XL-a6000-tnr0-20260902.json` | seriesa16 | base-contract | 133 | 0 | 0.0% |
| `lora_serving_eval__qwen38-author-balanced-UD-Q2_K_XL-a6000-tnr0-20260902.json` | seriesa16 | lora | 133 | 92 | 69.2% |
| `lora_serving_eval__qwen38-author-balanced-UD-Q2_K_XL-a6000-tnr0-20260902.json` | seriesa16 | lora-contract | 133 | 0 | 0.0% |
| `lora_serving_eval__qwen38-author-balanced-UD-Q2_K_XL-a6000-tnr0-20260902.json` | seriesa16 | scale025 | 133 | 95 | 71.4% |
| `lora_serving_eval__qwen38-author-balanced-UD-Q2_K_XL-a6000-tnr0-20260902.json` | seriesa16 | scale050 | 133 | 96 | 72.2% |
| `lora_serving_eval__qwen38-author-balanced-UD-Q2_K_XL-a6000-tnr0-20260902.json` | seriesa16 | scale075 | 133 | 96 | 72.2% |
| `lora_serving_eval__qwen38-author-balanced-UD-Q2_K_XL-a6000-tnr0-20260902.json` | seriesd3 | base | 162 | 91 | 56.2% |
| `lora_serving_eval__qwen38-author-balanced-UD-Q2_K_XL-a6000-tnr0-20260902.json` | seriesd3 | base-contract | 162 | 0 | 0.0% |
| `lora_serving_eval__qwen38-author-balanced-UD-Q2_K_XL-a6000-tnr0-20260902.json` | seriesd3 | lora | 162 | 90 | 55.6% |
| `lora_serving_eval__qwen38-author-balanced-UD-Q2_K_XL-a6000-tnr0-20260902.json` | seriesd3 | lora-contract | 162 | 0 | 0.0% |
| `lora_serving_eval__qwen38-author-balanced-UD-Q2_K_XL-a6000-tnr0-20260902.json` | seriesd3 | scale025 | 162 | 96 | 59.3% |
| `lora_serving_eval__qwen38-author-balanced-UD-Q2_K_XL-a6000-tnr0-20260902.json` | seriesd3 | scale050 | 162 | 90 | 55.6% |
| `lora_serving_eval__qwen38-author-balanced-UD-Q2_K_XL-a6000-tnr0-20260902.json` | seriesd3 | scale075 | 162 | 92 | 56.8% |
| `lora_serving_eval__qwen38-author-balanced-UD-Q2_K_XL-a6000-tnr0-20260902.json` | setcx18 | base | 88 | 63 | 71.6% |
| `lora_serving_eval__qwen38-author-balanced-UD-Q2_K_XL-a6000-tnr0-20260902.json` | setcx18 | base-contract | 88 | 0 | 0.0% |
| `lora_serving_eval__qwen38-author-balanced-UD-Q2_K_XL-a6000-tnr0-20260902.json` | setcx18 | lora | 88 | 67 | 76.1% |
| `lora_serving_eval__qwen38-author-balanced-UD-Q2_K_XL-a6000-tnr0-20260902.json` | setcx18 | lora-contract | 88 | 0 | 0.0% |
| `lora_serving_eval__qwen38-author-balanced-UD-Q2_K_XL-a6000-tnr0-20260902.json` | setcx18 | scale025 | 88 | 64 | 72.7% |
| `lora_serving_eval__qwen38-author-balanced-UD-Q2_K_XL-a6000-tnr0-20260902.json` | setcx18 | scale050 | 88 | 64 | 72.7% |
| `lora_serving_eval__qwen38-author-balanced-UD-Q2_K_XL-a6000-tnr0-20260902.json` | setcx18 | scale075 | 88 | 66 | 75.0% |
| `lora_serving_eval__qwen38-author-balanced-contract-fixed-a6000-20260901e.json` | seriesa16 | base | 133 | 99 | 74.4% |
| `lora_serving_eval__qwen38-author-balanced-contract-fixed-a6000-20260901e.json` | seriesa16 | lora | 133 | 96 | 72.2% |
| `lora_serving_eval__qwen38-author-balanced-contract-fixed-a6000-20260901e.json` | seriesd3 | base | 162 | 110 | 67.9% |
| `lora_serving_eval__qwen38-author-balanced-contract-fixed-a6000-20260901e.json` | seriesd3 | lora | 162 | 90 | 55.6% |
| `lora_serving_eval__qwen38-author-balanced-contract-fixed-a6000-20260901e.json` | setcx18 | base | 88 | 65 | 73.9% |
| `lora_serving_eval__qwen38-author-balanced-contract-fixed-a6000-20260901e.json` | setcx18 | lora | 88 | 64 | 72.7% |
| `lora_serving_eval__qwen38-author-balanced-r8-schema-checked-20260911.json` | seriesa16 | base | 133 | 64 | 48.1% |
| `lora_serving_eval__qwen38-author-balanced-r8-schema-checked-20260911.json` | seriesa16 | lora | 133 | 70 | 52.6% |
| `lora_serving_eval__qwen38-author-balanced-r8-schema-checked-20260911.json` | seriesb03 | base | 385 | 266 | 69.1% |
| `lora_serving_eval__qwen38-author-balanced-r8-schema-checked-20260911.json` | seriesb03 | lora | 385 | 279 | 72.5% |
| `lora_serving_eval__qwen38-author-balanced-r8-schema-checked-20260911.json` | seriesd3 | base | 162 | 69 | 42.6% |
| `lora_serving_eval__qwen38-author-balanced-r8-schema-checked-20260911.json` | seriesd3 | lora | 162 | 71 | 43.8% |
| `lora_serving_eval__qwen38-author-balanced-r8-schema-checked-20260911.json` | setcx18 | base | 88 | 52 | 59.1% |
| `lora_serving_eval__qwen38-author-balanced-r8-schema-checked-20260911.json` | setcx18 | lora | 88 | 54 | 61.4% |
| `lora_serving_eval__qwen38-author-balanced-refusal-scale-contract-a6000-20260901d.json` | seriesa16 | base | 133 | 96 | 72.2% |
| `lora_serving_eval__qwen38-author-balanced-refusal-scale-contract-a6000-20260901d.json` | seriesa16 | base-contract | 133 | 0 | 0.0% |
| `lora_serving_eval__qwen38-author-balanced-refusal-scale-contract-a6000-20260901d.json` | seriesa16 | lora | 133 | 98 | 73.7% |
| `lora_serving_eval__qwen38-author-balanced-refusal-scale-contract-a6000-20260901d.json` | seriesa16 | lora-contract | 133 | 0 | 0.0% |
| `lora_serving_eval__qwen38-author-balanced-refusal-scale-contract-a6000-20260901d.json` | seriesa16 | scale025 | 133 | 102 | 76.7% |
| `lora_serving_eval__qwen38-author-balanced-refusal-scale-contract-a6000-20260901d.json` | seriesa16 | scale050 | 133 | 104 | 78.2% |
| `lora_serving_eval__qwen38-author-balanced-refusal-scale-contract-a6000-20260901d.json` | seriesa16 | scale075 | 133 | 104 | 78.2% |
| `lora_serving_eval__qwen38-author-balanced-refusal-scale-contract-a6000-20260901d.json` | seriesd3 | base | 162 | 107 | 66.0% |
| `lora_serving_eval__qwen38-author-balanced-refusal-scale-contract-a6000-20260901d.json` | seriesd3 | base-contract | 162 | 0 | 0.0% |
| `lora_serving_eval__qwen38-author-balanced-refusal-scale-contract-a6000-20260901d.json` | seriesd3 | lora | 162 | 90 | 55.6% |
| `lora_serving_eval__qwen38-author-balanced-refusal-scale-contract-a6000-20260901d.json` | seriesd3 | lora-contract | 162 | 0 | 0.0% |
| `lora_serving_eval__qwen38-author-balanced-refusal-scale-contract-a6000-20260901d.json` | seriesd3 | scale025 | 162 | 103 | 63.6% |
| `lora_serving_eval__qwen38-author-balanced-refusal-scale-contract-a6000-20260901d.json` | seriesd3 | scale050 | 162 | 100 | 61.7% |
| `lora_serving_eval__qwen38-author-balanced-refusal-scale-contract-a6000-20260901d.json` | seriesd3 | scale075 | 162 | 100 | 61.7% |
| `lora_serving_eval__qwen38-author-balanced-refusal-scale-contract-a6000-20260901d.json` | setcx18 | base | 88 | 64 | 72.7% |
| `lora_serving_eval__qwen38-author-balanced-refusal-scale-contract-a6000-20260901d.json` | setcx18 | base-contract | 88 | 0 | 0.0% |
| `lora_serving_eval__qwen38-author-balanced-refusal-scale-contract-a6000-20260901d.json` | setcx18 | lora | 88 | 64 | 72.7% |
| `lora_serving_eval__qwen38-author-balanced-refusal-scale-contract-a6000-20260901d.json` | setcx18 | lora-contract | 88 | 0 | 0.0% |
| `lora_serving_eval__qwen38-author-balanced-refusal-scale-contract-a6000-20260901d.json` | setcx18 | scale025 | 88 | 66 | 75.0% |
| `lora_serving_eval__qwen38-author-balanced-refusal-scale-contract-a6000-20260901d.json` | setcx18 | scale050 | 88 | 66 | 75.0% |
| `lora_serving_eval__qwen38-author-balanced-refusal-scale-contract-a6000-20260901d.json` | setcx18 | scale075 | 88 | 64 | 72.7% |
| `lora_serving_eval__qwen38-author-heldout-balanced-tnr0-product-batch25-jsonschema-latest-20260914.json` | seriesa16 | base | 133 | 103 | 77.4% |
| `lora_serving_eval__qwen38-author-heldout-balanced-tnr0-product-batch25-jsonschema-latest-20260914.json` | seriesa16 | lora | 133 | 104 | 78.2% |
| `lora_serving_eval__qwen38-author-heldout-balanced-tnr0-product-batch25-jsonschema-latest-20260914.json` | seriesb03 | base | 385 | 340 | 88.3% |
| `lora_serving_eval__qwen38-author-heldout-balanced-tnr0-product-batch25-jsonschema-latest-20260914.json` | seriesb03 | lora | 385 | 346 | 89.9% |
| `lora_serving_eval__qwen38-author-heldout-balanced-tnr0-product-batch25-jsonschema-latest-20260914.json` | seriesd3 | base | 162 | 114 | 70.4% |
| `lora_serving_eval__qwen38-author-heldout-balanced-tnr0-product-batch25-jsonschema-latest-20260914.json` | seriesd3 | lora | 162 | 115 | 71.0% |
| `lora_serving_eval__qwen38-author-heldout-balanced-tnr0-product-batch25-jsonschema-latest-20260914.json` | setcx18 | base | 88 | 68 | 77.3% |
| `lora_serving_eval__qwen38-author-heldout-balanced-tnr0-product-batch25-jsonschema-latest-20260914.json` | setcx18 | lora | 88 | 69 | 78.4% |
| `lora_serving_eval__qwen38-fp8-author-balanced-q4km-scale01-compliance-a100-20260830.json` | seriesa16 | base | 133 | 99 | 74.4% |
| `lora_serving_eval__qwen38-fp8-author-balanced-q4km-scale01-compliance-a100-20260830.json` | seriesa16 | lora | 133 | 95 | 71.4% |
| `lora_serving_eval__qwen38-fp8-author-balanced-q4km-scale01-compliance-a100-20260830.json` | seriesd3 | base | 162 | 110 | 67.9% |
| `lora_serving_eval__qwen38-fp8-author-balanced-q4km-scale01-compliance-a100-20260830.json` | seriesd3 | lora | 162 | 91 | 56.2% |
| `lora_serving_eval__qwen38-fp8-author-balanced-q4km-scale01-compliance-a100-20260830.json` | setcx18 | base | 88 | 67 | 76.1% |
| `lora_serving_eval__qwen38-fp8-author-balanced-q4km-scale01-compliance-a100-20260830.json` | setcx18 | lora | 88 | 65 | 73.9% |
| `lora_serving_eval__qwen38-q4km-untuned-clean-gold.json` | seriesa16 | base | 133 | 97 | 72.9% |
| `lora_serving_eval__qwen38-q4km-untuned-clean-gold.json` | seriesd3 | base | 162 | 106 | 65.4% |
| `lora_serving_eval__qwen38-q4km-untuned-clean-gold.json` | setcx18 | base | 88 | 65 | 73.9% |
| `lora_serving_eval__qwen38-refusal-repeat105-a6000-20260901.json` | seriesa16 | base | 133 | 97 | 72.9% |
| `lora_serving_eval__qwen38-refusal-repeat105-a6000-20260901.json` | seriesa16 | base-contract | 133 | 0 | 0.0% |
| `lora_serving_eval__qwen38-refusal-repeat105-a6000-20260901.json` | seriesa16 | lora | 133 | 97 | 72.9% |
| `lora_serving_eval__qwen38-refusal-repeat105-a6000-20260901.json` | seriesa16 | lora-contract | 133 | 0 | 0.0% |
| `lora_serving_eval__qwen38-refusal-repeat105-a6000-20260901.json` | seriesa16 | scale025 | 133 | 101 | 75.9% |
| `lora_serving_eval__qwen38-refusal-repeat105-a6000-20260901.json` | seriesa16 | scale050 | 133 | 103 | 77.4% |
| `lora_serving_eval__qwen38-refusal-repeat105-a6000-20260901.json` | seriesa16 | scale075 | 133 | 105 | 78.9% |
| `lora_serving_eval__qwen38-refusal-repeat105-a6000-20260901.json` | seriesd3 | base | 162 | 102 | 63.0% |
| `lora_serving_eval__qwen38-refusal-repeat105-a6000-20260901.json` | seriesd3 | base-contract | 162 | 0 | 0.0% |
| `lora_serving_eval__qwen38-refusal-repeat105-a6000-20260901.json` | seriesd3 | lora | 162 | 88 | 54.3% |
| `lora_serving_eval__qwen38-refusal-repeat105-a6000-20260901.json` | seriesd3 | lora-contract | 162 | 0 | 0.0% |
| `lora_serving_eval__qwen38-refusal-repeat105-a6000-20260901.json` | seriesd3 | scale025 | 162 | 97 | 59.9% |
| `lora_serving_eval__qwen38-refusal-repeat105-a6000-20260901.json` | seriesd3 | scale050 | 162 | 87 | 53.7% |
| `lora_serving_eval__qwen38-refusal-repeat105-a6000-20260901.json` | seriesd3 | scale075 | 162 | 90 | 55.6% |
| `lora_serving_eval__qwen38-refusal-repeat105-a6000-20260901.json` | setcx18 | base | 88 | 61 | 69.3% |
| `lora_serving_eval__qwen38-refusal-repeat105-a6000-20260901.json` | setcx18 | base-contract | 88 | 0 | 0.0% |
| `lora_serving_eval__qwen38-refusal-repeat105-a6000-20260901.json` | setcx18 | lora | 88 | 63 | 71.6% |
| `lora_serving_eval__qwen38-refusal-repeat105-a6000-20260901.json` | setcx18 | lora-contract | 88 | 0 | 0.0% |
| `lora_serving_eval__qwen38-refusal-repeat105-a6000-20260901.json` | setcx18 | scale025 | 88 | 62 | 70.5% |
| `lora_serving_eval__qwen38-refusal-repeat105-a6000-20260901.json` | setcx18 | scale050 | 88 | 64 | 72.7% |
| `lora_serving_eval__qwen38-refusal-repeat105-a6000-20260901.json` | setcx18 | scale075 | 88 | 64 | 72.7% |
| `lora_serving_eval__qwen38-refusal-repeat110-a6000-20260901.json` | seriesa16 | base | 133 | 92 | 69.2% |
| `lora_serving_eval__qwen38-refusal-repeat110-a6000-20260901.json` | seriesa16 | base-contract | 133 | 0 | 0.0% |
| `lora_serving_eval__qwen38-refusal-repeat110-a6000-20260901.json` | seriesa16 | lora | 133 | 90 | 67.7% |
| `lora_serving_eval__qwen38-refusal-repeat110-a6000-20260901.json` | seriesa16 | lora-contract | 133 | 0 | 0.0% |
| `lora_serving_eval__qwen38-refusal-repeat110-a6000-20260901.json` | seriesa16 | scale025 | 133 | 99 | 74.4% |
| `lora_serving_eval__qwen38-refusal-repeat110-a6000-20260901.json` | seriesa16 | scale050 | 133 | 101 | 75.9% |
| `lora_serving_eval__qwen38-refusal-repeat110-a6000-20260901.json` | seriesa16 | scale075 | 133 | 105 | 78.9% |
| `lora_serving_eval__qwen38-refusal-repeat110-a6000-20260901.json` | seriesd3 | base | 162 | 83 | 51.2% |
| `lora_serving_eval__qwen38-refusal-repeat110-a6000-20260901.json` | seriesd3 | base-contract | 162 | 0 | 0.0% |
| `lora_serving_eval__qwen38-refusal-repeat110-a6000-20260901.json` | seriesd3 | lora | 162 | 77 | 47.5% |
| `lora_serving_eval__qwen38-refusal-repeat110-a6000-20260901.json` | seriesd3 | lora-contract | 162 | 0 | 0.0% |
| `lora_serving_eval__qwen38-refusal-repeat110-a6000-20260901.json` | seriesd3 | scale025 | 162 | 86 | 53.1% |
| `lora_serving_eval__qwen38-refusal-repeat110-a6000-20260901.json` | seriesd3 | scale050 | 162 | 78 | 48.1% |
| `lora_serving_eval__qwen38-refusal-repeat110-a6000-20260901.json` | seriesd3 | scale075 | 162 | 77 | 47.5% |
| `lora_serving_eval__qwen38-refusal-repeat110-a6000-20260901.json` | setcx18 | base | 88 | 57 | 64.8% |
| `lora_serving_eval__qwen38-refusal-repeat110-a6000-20260901.json` | setcx18 | base-contract | 88 | 0 | 0.0% |
| `lora_serving_eval__qwen38-refusal-repeat110-a6000-20260901.json` | setcx18 | lora | 88 | 59 | 67.0% |
| `lora_serving_eval__qwen38-refusal-repeat110-a6000-20260901.json` | setcx18 | lora-contract | 88 | 0 | 0.0% |
| `lora_serving_eval__qwen38-refusal-repeat110-a6000-20260901.json` | setcx18 | scale025 | 88 | 60 | 68.2% |
| `lora_serving_eval__qwen38-refusal-repeat110-a6000-20260901.json` | setcx18 | scale050 | 88 | 59 | 67.0% |
| `lora_serving_eval__qwen38-refusal-repeat110-a6000-20260901.json` | setcx18 | scale075 | 88 | 60 | 68.2% |
| `lora_serving_eval__qwen38-roster-factorial-a6000-20260901.json` | seriesa16 | base | 133 | 96 | 72.2% |
| `lora_serving_eval__qwen38-roster-factorial-a6000-20260901.json` | seriesa16 | lora | 133 | 98 | 73.7% |
| `lora_serving_eval__qwen38-roster-factorial-a6000-20260901.json` | seriesa16 | tuned-gold-guaranteed | 133 | 99 | 74.4% |
| `lora_serving_eval__qwen38-roster-factorial-a6000-20260901.json` | seriesa16 | tuned-open | 133 | 63 | 47.4% |
| `lora_serving_eval__qwen38-roster-factorial-a6000-20260901.json` | seriesa16 | tuned-reversed | 133 | 100 | 75.2% |
| `lora_serving_eval__qwen38-roster-factorial-a6000-20260901.json` | seriesd3 | base | 162 | 107 | 66.0% |
| `lora_serving_eval__qwen38-roster-factorial-a6000-20260901.json` | seriesd3 | lora | 162 | 90 | 55.6% |
| `lora_serving_eval__qwen38-roster-factorial-a6000-20260901.json` | seriesd3 | tuned-gold-guaranteed | 162 | 95 | 58.6% |
| `lora_serving_eval__qwen38-roster-factorial-a6000-20260901.json` | seriesd3 | tuned-open | 162 | 67 | 41.4% |
| `lora_serving_eval__qwen38-roster-factorial-a6000-20260901.json` | seriesd3 | tuned-reversed | 162 | 83 | 51.2% |
| `lora_serving_eval__qwen38-roster-factorial-a6000-20260901.json` | setcx18 | base | 88 | 64 | 72.7% |
| `lora_serving_eval__qwen38-roster-factorial-a6000-20260901.json` | setcx18 | lora | 88 | 64 | 72.7% |
| `lora_serving_eval__qwen38-roster-factorial-a6000-20260901.json` | setcx18 | tuned-gold-guaranteed | 88 | 66 | 75.0% |
| `lora_serving_eval__qwen38-roster-factorial-a6000-20260901.json` | setcx18 | tuned-open | 88 | 38 | 43.2% |
| `lora_serving_eval__qwen38-roster-factorial-a6000-20260901.json` | setcx18 | tuned-reversed | 88 | 65 | 73.9% |
| `lora_serving_eval__qwen38-setcx18-UD-Q2_K_XL-graphs_off-a6000-tnr0-20260902.json` | setcx18 | base | 88 | 63 | 71.6% |
| `lora_serving_eval__qwen38-setcx18-UD-Q2_K_XL-graphs_off-a6000-tnr0-20260902.json` | setcx18 | base-contract | 88 | 0 | 0.0% |
| `lora_serving_eval__qwen38-setcx18-UD-Q2_K_XL-graphs_off-a6000-tnr0-20260902.json` | setcx18 | lora | 88 | 67 | 76.1% |
| `lora_serving_eval__qwen38-setcx18-UD-Q2_K_XL-graphs_off-a6000-tnr0-20260902.json` | setcx18 | lora-contract | 88 | 0 | 0.0% |
| `lora_serving_eval__qwen38-setcx18-UD-Q2_K_XL-graphs_off-a6000-tnr0-20260902.json` | setcx18 | scale025 | 88 | 64 | 72.7% |
| `lora_serving_eval__qwen38-setcx18-UD-Q2_K_XL-graphs_off-a6000-tnr0-20260902.json` | setcx18 | scale050 | 88 | 64 | 72.7% |
| `lora_serving_eval__qwen38-setcx18-UD-Q2_K_XL-graphs_off-a6000-tnr0-20260902.json` | setcx18 | scale075 | 88 | 66 | 75.0% |
| `lora_serving_eval__qwen38-setcx18-UD-Q2_K_XL-reasoning_off-a6000-tnr0-20260902.json` | setcx18 | base | 88 | 63 | 71.6% |
| `lora_serving_eval__qwen38-setcx18-UD-Q2_K_XL-reasoning_off-a6000-tnr0-20260902.json` | setcx18 | base-contract | 88 | 0 | 0.0% |
| `lora_serving_eval__qwen38-setcx18-UD-Q2_K_XL-reasoning_off-a6000-tnr0-20260902.json` | setcx18 | lora | 88 | 67 | 76.1% |
| `lora_serving_eval__qwen38-setcx18-UD-Q2_K_XL-reasoning_off-a6000-tnr0-20260902.json` | setcx18 | lora-contract | 88 | 0 | 0.0% |
| `lora_serving_eval__qwen38-setcx18-UD-Q2_K_XL-reasoning_off-a6000-tnr0-20260902.json` | setcx18 | scale025 | 88 | 64 | 72.7% |
| `lora_serving_eval__qwen38-setcx18-UD-Q2_K_XL-reasoning_off-a6000-tnr0-20260902.json` | setcx18 | scale050 | 88 | 64 | 72.7% |
| `lora_serving_eval__qwen38-setcx18-UD-Q2_K_XL-reasoning_off-a6000-tnr0-20260902.json` | setcx18 | scale075 | 88 | 66 | 75.0% |
| `lora_serving_eval__qwen38_27b_fp8_author_heldout_balanced-q4km-clean-gold-cloud-20260827.json` | seriesa16 | base | 133 | 97 | 72.9% |
| `lora_serving_eval__qwen38_27b_fp8_author_heldout_balanced-q4km-clean-gold-cloud-20260827.json` | seriesa16 | lora | 133 | 98 | 73.7% |
| `lora_serving_eval__qwen38_27b_fp8_author_heldout_balanced-q4km-clean-gold-cloud-20260827.json` | seriesd3 | base | 162 | 106 | 65.4% |
| `lora_serving_eval__qwen38_27b_fp8_author_heldout_balanced-q4km-clean-gold-cloud-20260827.json` | seriesd3 | lora | 162 | 92 | 56.8% |
| `lora_serving_eval__qwen38_27b_fp8_author_heldout_balanced-q4km-clean-gold-cloud-20260827.json` | setcx18 | base | 88 | 65 | 73.9% |
| `lora_serving_eval__qwen38_27b_fp8_author_heldout_balanced-q4km-clean-gold-cloud-20260827.json` | setcx18 | lora | 88 | 64 | 72.7% |
| `lora_serving_eval__scout-q4km-corrected-gold-a100-20260830.json` | seriesa16 | base | 133 | 60 | 45.1% |
| `lora_serving_eval__scout-q4km-corrected-gold-a100-20260830.json` | seriesd3 | base | 162 | 74 | 45.7% |
| `lora_serving_eval__scout-q4km-corrected-gold-a100-20260830.json` | setcx18 | base | 88 | 55 | 62.5% |
| `lora_serving_eval__specdecode-ngram-20260924.json` | seriesb03 | base | 66 | 65 | 98.5% |
| `narrator_prior__seriesa16__qwen__qwen3-14b__local-llamacpp.json` | seriesa16 | baseline | 139 | 72 | 51.8% |
| `narrator_prior__seriesa16__qwen__qwen3-14b__local-llamacpp.json` | seriesa16 | narrator | 139 | 78 | 56.1% |
| `narrator_prior__seriesb03__qwen__qwen3-14b__local-llamacpp.json` | seriesb03 | baseline | 400 | 229 | 57.2% |
| `narrator_prior__seriesb03__qwen__qwen3-14b__local-llamacpp.json` | seriesb03 | narrator | 400 | 241 | 60.2% |
| `narrator_prior__seriesd3__qwen__qwen3-14b__local-llamacpp.json` | seriesd3 | baseline | 162 | 62 | 38.3% |
| `narrator_prior__seriesd3__qwen__qwen3-14b__local-llamacpp.json` | seriesd3 | narrator | 162 | 63 | 38.9% |
| `narrator_prior__setcx18__qwen__qwen3-14b__local-llamacpp.json` | setcx18 | baseline | 99 | 64 | 64.6% |
| `narrator_prior__setcx18__qwen__qwen3-14b__local-llamacpp.json` | setcx18 | narrator | 99 | 65 | 65.7% |
| `qwen38_forced_choice__qwen38-fp8-author-balanced-forced-choice-a6000-20260902b.json` | seriesd3 | base | 8 | 1 | 12.5% |
| `qwen38_forced_choice__qwen38-fp8-author-balanced-forced-choice-a6000-20260902b.json` | seriesd3 | tuned | 8 | 1 | 12.5% |
| `reasoning_arms__qwen__qwen3-14b.json` | seriesa16 | baseline | 139 | 55 | 39.6% |
| `reasoning_arms__qwen__qwen3-14b.json` | seriesa16 | because | 139 | 70 | 50.4% |
| `reasoning_arms__qwen__qwen3-14b.json` | seriesa16 | scaffold | 139 | 57 | 41.0% |
| `reasoning_arms__qwen__qwen3-14b.json` | seriesa16 | scaffold_thinking | 139 | 67 | 48.2% |
| `reasoning_arms__qwen__qwen3-14b.json` | seriesa16 | thinking | 139 | 58 | 41.7% |
| `reasoning_arms__seriesb03__google__gemma-3-27b__thunder-a6000.json` | seriesb03 | baseline | 400 | 286 | 71.5% |
| `reasoning_arms__seriesb03__google__gemma-3-27b__thunder-a6000.json` | seriesb03 | because | 400 | 289 | 72.2% |
| `reasoning_arms__seriesb03__google__gemma-3-27b__thunder-a6000.json` | seriesb03 | scaffold | 400 | 273 | 68.2% |
| `reasoning_arms__seriesb03__google__gemma-3-27b__thunder-a6000.json` | seriesb03 | scaffold_thinking | 400 | 273 | 68.2% |
| `reasoning_arms__seriesb03__google__gemma-3-27b__thunder-a6000.json` | seriesb03 | thinking | 400 | 285 | 71.2% |
| `reasoning_arms__seriesb03__mistralai__magistral-small__thunder-a6000-loopback.json` | seriesb03 | baseline | 400 | 256 | 64.0% |
| `reasoning_arms__seriesb03__mistralai__magistral-small__thunder-a6000-loopback.json` | seriesb03 | because | 400 | 247 | 61.8% |
| `reasoning_arms__seriesb03__mistralai__magistral-small__thunder-a6000-loopback.json` | seriesb03 | scaffold | 400 | 208 | 52.0% |
| `reasoning_arms__seriesb03__mistralai__magistral-small__thunder-a6000-loopback.json` | seriesb03 | scaffold_thinking | 400 | 208 | 52.0% |
| `reasoning_arms__seriesb03__mistralai__magistral-small__thunder-a6000-loopback.json` | seriesb03 | thinking | 400 | 252 | 63.0% |
| `reasoning_arms__seriesb03__qwen__qwen3-14b.json` | seriesb03 | baseline | 400 | 226 | 56.5% |
| `reasoning_arms__seriesb03__qwen__qwen3-14b.json` | seriesb03 | because | 400 | 219 | 54.8% |
| `reasoning_arms__seriesb03__qwen__qwen3-14b.json` | seriesb03 | scaffold | 400 | 210 | 52.5% |
| `reasoning_arms__seriesb03__qwen__qwen3-14b.json` | seriesb03 | scaffold_thinking | 400 | 226 | 56.5% |
| `reasoning_arms__seriesb03__qwen__qwen3-14b.json` | seriesb03 | thinking | 400 | 265 | 66.2% |
| `reasoning_arms__seriesb03__qwen__qwen3-32b__thunder-a6000-loopback.json` | seriesb03 | baseline | 400 | 269 | 67.2% |
| `reasoning_arms__seriesb03__qwen__qwen3-32b__thunder-a6000-loopback.json` | seriesb03 | because | 400 | 270 | 67.5% |
| `reasoning_arms__seriesb03__qwen__qwen3-32b__thunder-a6000-loopback.json` | seriesb03 | scaffold | 400 | 231 | 57.8% |
| `reasoning_arms__seriesb03__qwen__qwen3-32b__thunder-a6000-loopback.json` | seriesb03 | scaffold_thinking | 400 | 274 | 68.5% |
| `reasoning_arms__seriesb03__qwen__qwen3-32b__thunder-a6000-loopback.json` | seriesb03 | thinking | 400 | 289 | 72.2% |
| `reasoning_arms__seriesd3__qwen__qwen3-14b__local-llamacpp.json` | seriesd3 | baseline | 162 | 70 | 43.2% |
| `reasoning_arms__seriesd3__qwen__qwen3-14b__local-llamacpp.json` | seriesd3 | because | 162 | 77 | 47.5% |
| `reasoning_arms__seriesd3__qwen__qwen3-14b__local-llamacpp.json` | seriesd3 | scaffold | 162 | 63 | 38.9% |
| `reasoning_arms__seriesd3__qwen__qwen3-14b__local-llamacpp.json` | seriesd3 | scaffold_thinking | 162 | 70 | 43.2% |
| `reasoning_arms__seriesd3__qwen__qwen3-14b__local-llamacpp.json` | seriesd3 | thinking | 162 | 63 | 38.9% |
| `reasoning_arms__setcx18__qwen__qwen3-14b__local-llamacpp.json` | setcx18 | baseline | 99 | 61 | 61.6% |
| `reasoning_arms__setcx18__qwen__qwen3-14b__local-llamacpp.json` | setcx18 | because | 99 | 62 | 62.6% |
| `reasoning_arms__setcx18__qwen__qwen3-14b__local-llamacpp.json` | setcx18 | scaffold | 99 | 56 | 56.6% |
| `reasoning_arms__setcx18__qwen__qwen3-14b__local-llamacpp.json` | setcx18 | scaffold_thinking | 99 | 68 | 68.7% |
| `reasoning_arms__setcx18__qwen__qwen3-14b__local-llamacpp.json` | setcx18 | thinking | 99 | 68 | 68.7% |
| `reasoning_check__seriesa16__qwen__qwen3-14b__local-llamacpp.json` | seriesa16 | plain | 139 | 71 | 51.1% |
| `reasoning_check__seriesa16__qwen__qwen3-14b__local-llamacpp.json` | seriesa16 | reasoned | 139 | 67 | 48.2% |
| `reasoning_check__seriesb03__qwen__qwen3-14b__local-llamacpp.json` | seriesb03 | plain | 396 | 230 | 58.1% |
| `reasoning_check__seriesb03__qwen__qwen3-14b__local-llamacpp.json` | seriesb03 | reasoned | 396 | 235 | 59.3% |
| `reasoning_check__seriesd3__qwen__qwen3-14b__local-llamacpp.json` | seriesd3 | plain | 162 | 66 | 40.7% |
| `reasoning_check__seriesd3__qwen__qwen3-14b__local-llamacpp.json` | seriesd3 | reasoned | 162 | 67 | 41.4% |
| `reasoning_check__setcx18__qwen__qwen3-14b__local-llamacpp.json` | setcx18 | plain | 99 | 62 | 62.6% |
| `reasoning_check__setcx18__qwen__qwen3-14b__local-llamacpp.json` | setcx18 | reasoned | 99 | 58 | 58.6% |
| `reexamine__qwen__qwen3-14b.json` | seriesa16 | baseline | 139 | 69 | 49.6% |
| `reexamine__qwen__qwen3-14b.json` | seriesa16 | narration | 139 | 48 | 34.5% |
| `reexamine__qwen__qwen3-14b.json` | seriesa16 | narrator | 139 | 72 | 51.8% |
| `reexamine__qwen__qwen3-14b.json` | seriesa16 | prose | 139 | 66 | 47.5% |
| `reexamine__qwen__qwen3-14b.json` | seriesa16 | voting | 139 | 69 | 49.6% |
| `roster_quality__seriesa16__llama-3.3-70b__thunder-a6000-70b.json` | seriesa16 | augmented | 133 | 92 | 69.2% |
| `roster_quality__seriesa16__llama-3.3-70b__thunder-a6000-70b.json` | seriesa16 | generated | 133 | 92 | 69.2% |
| `roster_quality__seriesa16__llama-3.3-70b__thunder-a6000-70b.json` | seriesa16 | gold | 133 | 93 | 69.9% |
| `roster_quality__seriesa16__llama-3.3-70b__thunder-a6000-70b.json` | seriesa16 | inflated | 133 | 91 | 68.4% |
| `roster_quality__seriesa16__qwen__qwen3-14b__local-llamacpp.json` | seriesa16 | augmented | 133 | 69 | 51.9% |
| `roster_quality__seriesa16__qwen__qwen3-14b__local-llamacpp.json` | seriesa16 | generated | 133 | 65 | 48.9% |
| `roster_quality__seriesa16__qwen__qwen3-14b__local-llamacpp.json` | seriesa16 | gold | 133 | 65 | 48.9% |
| `roster_quality__seriesa16__qwen__qwen3-14b__local-llamacpp.json` | seriesa16 | inflated | 133 | 64 | 48.1% |
| `roster_quality__seriesb03__llama-3.3-70b__thunder-a6000-70b.json` | seriesb03 | augmented | 385 | 330 | 85.7% |
| `roster_quality__seriesb03__llama-3.3-70b__thunder-a6000-70b.json` | seriesb03 | generated | 385 | 327 | 84.9% |
| `roster_quality__seriesb03__llama-3.3-70b__thunder-a6000-70b.json` | seriesb03 | gold | 385 | 323 | 83.9% |
| `roster_quality__seriesb03__llama-3.3-70b__thunder-a6000-70b.json` | seriesb03 | inflated | 385 | 322 | 83.6% |
| `roster_quality__seriesb03__qwen__qwen3-14b__local-llamacpp.json` | seriesb03 | augmented | 385 | 245 | 63.6% |
| `roster_quality__seriesb03__qwen__qwen3-14b__local-llamacpp.json` | seriesb03 | generated | 385 | 230 | 59.7% |
| `roster_quality__seriesb03__qwen__qwen3-14b__local-llamacpp.json` | seriesb03 | gold | 385 | 237 | 61.6% |
| `roster_quality__seriesb03__qwen__qwen3-14b__local-llamacpp.json` | seriesb03 | inflated | 385 | 235 | 61.0% |
| `roster_quality__seriesd3__llama-3.3-70b__thunder-a6000-70b.json` | seriesd3 | augmented | 162 | 101 | 62.3% |
| `roster_quality__seriesd3__llama-3.3-70b__thunder-a6000-70b.json` | seriesd3 | generated | 162 | 97 | 59.9% |
| `roster_quality__seriesd3__llama-3.3-70b__thunder-a6000-70b.json` | seriesd3 | gold | 162 | 108 | 66.7% |
| `roster_quality__seriesd3__llama-3.3-70b__thunder-a6000-70b.json` | seriesd3 | inflated | 162 | 101 | 62.3% |
| `roster_quality__seriesd3__qwen__qwen3-14b__local-llamacpp.json` | seriesd3 | augmented | 162 | 73 | 45.1% |
| `roster_quality__seriesd3__qwen__qwen3-14b__local-llamacpp.json` | seriesd3 | generated | 162 | 66 | 40.7% |
| `roster_quality__seriesd3__qwen__qwen3-14b__local-llamacpp.json` | seriesd3 | gold | 162 | 69 | 42.6% |
| `roster_quality__seriesd3__qwen__qwen3-14b__local-llamacpp.json` | seriesd3 | inflated | 162 | 50 | 30.9% |
| `roster_quality__setcx18__llama-3.3-70b__thunder-a6000-70b.json` | setcx18 | augmented | 92 | 73 | 79.3% |
| `roster_quality__setcx18__llama-3.3-70b__thunder-a6000-70b.json` | setcx18 | generated | 92 | 74 | 80.4% |
| `roster_quality__setcx18__llama-3.3-70b__thunder-a6000-70b.json` | setcx18 | gold | 92 | 76 | 82.6% |
| `roster_quality__setcx18__llama-3.3-70b__thunder-a6000-70b.json` | setcx18 | inflated | 92 | 73 | 79.3% |
| `roster_quality__setcx18__qwen__qwen3-14b__local-llamacpp.json` | setcx18 | augmented | 92 | 66 | 71.7% |
| `roster_quality__setcx18__qwen__qwen3-14b__local-llamacpp.json` | setcx18 | generated | 92 | 62 | 67.4% |
| `roster_quality__setcx18__qwen__qwen3-14b__local-llamacpp.json` | setcx18 | gold | 92 | 64 | 69.6% |
| `roster_quality__setcx18__qwen__qwen3-14b__local-llamacpp.json` | setcx18 | inflated | 92 | 61 | 66.3% |
| `roster_warmup.json` | seriesa16 | incremental | 139 | 38 | 27.3% |
| `roster_warmup.json` | seriesa16 | oracle | 139 | 49 | 35.3% |
| `roster_warmup.json` | seriesa16 | warm | 139 | 45 | 32.4% |
| `roster_warmup__ministral-3-14b-instruct-2512.json` | seriesa16 | incremental | 139 | 57 | 41.0% |
| `roster_warmup__ministral-3-14b-instruct-2512.json` | seriesa16 | oracle | 139 | 65 | 46.8% |
| `roster_warmup__ministral-3-14b-instruct-2512.json` | seriesa16 | warm | 139 | 62 | 44.6% |
| `scene_cast__seriesa16__llama-3.3-70b__thunder-a6000-70b.json` | seriesa16 | full | 133 | 92 | 69.2% |
| `scene_cast__seriesa16__llama-3.3-70b__thunder-a6000-70b.json` | seriesa16 | scene | 133 | 83 | 62.4% |
| `scene_cast__seriesa16__llama-3.3-70b__thunder-a6000-70b.json` | seriesa16 | scene+2 | 133 | 94 | 70.7% |
| `scene_cast__seriesa16__qwen__qwen3-14b__local-llamacpp-look6.json` | seriesa16 | full | 133 | 69 | 51.9% |
| `scene_cast__seriesa16__qwen__qwen3-14b__local-llamacpp-look6.json` | seriesa16 | scene | 133 | 69 | 51.9% |
| `scene_cast__seriesa16__qwen__qwen3-14b__local-llamacpp-look6.json` | seriesa16 | scene+2 | 133 | 70 | 52.6% |
| `scene_cast__seriesa16__qwen__qwen3-14b__local-llamacpp.json` | seriesa16 | full | 133 | 69 | 51.9% |
| `scene_cast__seriesa16__qwen__qwen3-14b__local-llamacpp.json` | seriesa16 | scene | 133 | 70 | 52.6% |
| `scene_cast__seriesa16__qwen__qwen3-14b__local-llamacpp.json` | seriesa16 | scene+2 | 133 | 69 | 51.9% |
| `scene_cast__seriesb03__llama-3.3-70b__thunder-a6000-70b.json` | seriesb03 | full | 385 | 330 | 85.7% |
| `scene_cast__seriesb03__llama-3.3-70b__thunder-a6000-70b.json` | seriesb03 | scene | 385 | 327 | 84.9% |
| `scene_cast__seriesb03__llama-3.3-70b__thunder-a6000-70b.json` | seriesb03 | scene+2 | 385 | 334 | 86.8% |
| `scene_cast__seriesb03__qwen__qwen3-14b__local-llamacpp-look1.json` | seriesb03 | full | 385 | 245 | 63.6% |
| `scene_cast__seriesb03__qwen__qwen3-14b__local-llamacpp-look1.json` | seriesb03 | scene | 385 | 254 | 66.0% |
| `scene_cast__seriesb03__qwen__qwen3-14b__local-llamacpp-look1.json` | seriesb03 | scene+2 | 385 | 252 | 65.5% |
| `scene_cast__seriesb03__qwen__qwen3-14b__local-llamacpp-look6.json` | seriesb03 | full | 385 | 245 | 63.6% |
| `scene_cast__seriesb03__qwen__qwen3-14b__local-llamacpp-look6.json` | seriesb03 | scene | 385 | 240 | 62.3% |
| `scene_cast__seriesb03__qwen__qwen3-14b__local-llamacpp-look6.json` | seriesb03 | scene+2 | 385 | 243 | 63.1% |
| `scene_cast__seriesb03__qwen__qwen3-14b__local-llamacpp.json` | seriesb03 | full | 385 | 254 | 66.0% |
| `scene_cast__seriesb03__qwen__qwen3-14b__local-llamacpp.json` | seriesb03 | scene | 385 | 243 | 63.1% |
| `scene_cast__seriesb03__qwen__qwen3-14b__local-llamacpp.json` | seriesb03 | scene+2 | 385 | 245 | 63.6% |
| `scene_cast__seriesd3__llama-3.3-70b__thunder-a6000-70b.json` | seriesd3 | full | 162 | 104 | 64.2% |
| `scene_cast__seriesd3__llama-3.3-70b__thunder-a6000-70b.json` | seriesd3 | scene | 162 | 89 | 54.9% |
| `scene_cast__seriesd3__llama-3.3-70b__thunder-a6000-70b.json` | seriesd3 | scene+2 | 162 | 101 | 62.3% |
| `scene_cast__seriesd3__qwen__qwen3-14b__local-llamacpp.json` | seriesd3 | full | 162 | 73 | 45.1% |
| `scene_cast__seriesd3__qwen__qwen3-14b__local-llamacpp.json` | seriesd3 | scene | 162 | 63 | 38.9% |
| `scene_cast__seriesd3__qwen__qwen3-14b__local-llamacpp.json` | seriesd3 | scene+2 | 162 | 66 | 40.7% |
| `scene_cast__setcx18__llama-3.3-70b__thunder-a6000-70b.json` | setcx18 | full | 92 | 75 | 81.5% |
| `scene_cast__setcx18__llama-3.3-70b__thunder-a6000-70b.json` | setcx18 | scene | 92 | 74 | 80.4% |
| `scene_cast__setcx18__llama-3.3-70b__thunder-a6000-70b.json` | setcx18 | scene+2 | 92 | 74 | 80.4% |
| `scene_cast__setcx18__qwen__qwen3-14b__local-llamacpp.json` | setcx18 | full | 92 | 66 | 71.7% |
| `scene_cast__setcx18__qwen__qwen3-14b__local-llamacpp.json` | setcx18 | scene | 92 | 63 | 68.5% |
| `scene_cast__setcx18__qwen__qwen3-14b__local-llamacpp.json` | setcx18 | scene+2 | 92 | 63 | 68.5% |
| `tag_priority__seriesa16__llama-3.3-70b__thunder-a6000-70b.json` | seriesa16 | baseline | 136 | 92 | 67.6% |
| `tag_priority__seriesa16__llama-3.3-70b__thunder-a6000-70b.json` | seriesa16 | tagfirst | 136 | 90 | 66.2% |
| `tag_priority__seriesa16__qwen__qwen3-14b__local-llamacpp.json` | seriesa16 | baseline | 139 | 71 | 51.1% |
| `tag_priority__seriesa16__qwen__qwen3-14b__local-llamacpp.json` | seriesa16 | tagfirst | 139 | 63 | 45.3% |
| `tag_priority__seriesb03__llama-3.3-70b__thunder-a6000-70b.json` | seriesb03 | baseline | 396 | 327 | 82.6% |
| `tag_priority__seriesb03__llama-3.3-70b__thunder-a6000-70b.json` | seriesb03 | tagfirst | 396 | 328 | 82.8% |
| `tag_priority__seriesb03__mistralai__magistral-small__local-llamacpp.json` | seriesb03 | baseline | 396 | 280 | 70.7% |
| `tag_priority__seriesb03__mistralai__magistral-small__local-llamacpp.json` | seriesb03 | tagfirst | 396 | 273 | 68.9% |
| `tag_priority__seriesb03__qwen__qwen3-14b__local-llamacpp-rep1.json` | seriesb03 | baseline | 396 | 251 | 63.4% |
| `tag_priority__seriesb03__qwen__qwen3-14b__local-llamacpp-rep1.json` | seriesb03 | tagfirst | 396 | 247 | 62.4% |
| `tag_priority__seriesb03__qwen__qwen3-14b__local-llamacpp-rep2.json` | seriesb03 | baseline | 396 | 247 | 62.4% |
| `tag_priority__seriesb03__qwen__qwen3-14b__local-llamacpp-rep2.json` | seriesb03 | tagfirst | 396 | 247 | 62.4% |
| `tag_priority__seriesb03__qwen__qwen3-14b__local-llamacpp-rep3.json` | seriesb03 | baseline | 396 | 247 | 62.4% |
| `tag_priority__seriesb03__qwen__qwen3-14b__local-llamacpp-rep3.json` | seriesb03 | tagfirst | 396 | 247 | 62.4% |
| `tag_priority__seriesb03__qwen__qwen3-14b__local-llamacpp.json` | seriesb03 | baseline | 400 | 226 | 56.5% |
| `tag_priority__seriesb03__qwen__qwen3-14b__local-llamacpp.json` | seriesb03 | tagfirst | 400 | 252 | 63.0% |
| `tag_priority__seriesd3__qwen__qwen3-14b__local-llamacpp.json` | seriesd3 | baseline | 162 | 66 | 40.7% |
| `tag_priority__seriesd3__qwen__qwen3-14b__local-llamacpp.json` | seriesd3 | tagfirst | 162 | 70 | 43.2% |
| `tag_priority__setcx18__mistralai__magistral-small__local-llamacpp.json` | setcx18 | baseline | 99 | 68 | 68.7% |
| `tag_priority__setcx18__mistralai__magistral-small__local-llamacpp.json` | setcx18 | tagfirst | 99 | 64 | 64.6% |
| `tag_priority__setcx18__qwen__qwen3-14b__local-llamacpp.json` | setcx18 | baseline | 99 | 64 | 64.6% |
| `tag_priority__setcx18__qwen__qwen3-14b__local-llamacpp.json` | setcx18 | tagfirst | 99 | 65 | 65.7% |
| `two_by_two.json` | seriesa16 | A | 139 | 27 | 19.4% |
| `two_by_two.json` | seriesa16 | B | 139 | 3 | 2.2% |
| `two_by_two.json` | seriesa16 | C | 139 | 48 | 34.5% |
| `two_by_two.json` | seriesa16 | D | 139 | 26 | 18.7% |
| `voting__seriesa16__qwen__qwen3-14b__local-llamacpp.json` | seriesa16 | greedy | 139 | 66 | 47.5% |
| `voting__seriesa16__qwen__qwen3-14b__local-llamacpp.json` | seriesa16 | vote3 | 139 | 68 | 48.9% |
| `voting__seriesa16__qwen__qwen3-14b__local-llamacpp.json` | seriesa16 | vote5 | 139 | 68 | 48.9% |
| `voting__seriesb03__qwen__qwen3-14b__local-llamacpp.json` | seriesb03 | greedy | 400 | 223 | 55.8% |
| `voting__seriesb03__qwen__qwen3-14b__local-llamacpp.json` | seriesb03 | vote3 | 400 | 232 | 58.0% |
| `voting__seriesb03__qwen__qwen3-14b__local-llamacpp.json` | seriesb03 | vote5 | 400 | 231 | 57.8% |
| `voting__seriesd3__qwen__qwen3-14b__local-llamacpp.json` | seriesd3 | greedy | 162 | 66 | 40.7% |
| `voting__seriesd3__qwen__qwen3-14b__local-llamacpp.json` | seriesd3 | vote3 | 162 | 62 | 38.3% |
| `voting__setcx18__qwen__qwen3-14b__local-llamacpp.json` | setcx18 | greedy | 99 | 64 | 64.6% |
| `voting__setcx18__qwen__qwen3-14b__local-llamacpp.json` | setcx18 | vote3 | 99 | 63 | 63.6% |

## Not indexed

These records have no published per-arm attribution scores. Local-only records explain why the original trace is unavailable.

| artifact | why |
|---|---|
| `adapter_listening.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `adapter_listening_ratings.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `adapter_listening_v2.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `adapter_listening_v2_ratings.json` | SKIPPED: 'rows' is not a list of scored arms |
| `adapter_stop_check_aishell3.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `adapter_stop_check_kokoro.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `adapter_stop_check_ljspeech.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `addressee_confusion.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `addressee_confusion_riqua.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `aishell3_SSB0748_generate.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `aishell3_SSB0748_score.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `aishell3_generate.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `aishell3_score.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `aligned_japanese_accent__n150.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `alignment_diagnosis.json` | SKIPPED: 'rows' is not a list of scored arms |
| `alignment_diagnosis_trimmed.json` | SKIPPED: 'rows' is not a list of scored arms |
| `alignment_diagnosis_zh.json` | SKIPPED: 'rows' is not a list of scored arms |
| `anchor_length_audit.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `anchor_length_probe.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `annotator_evidence.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `aozora_quote_coverage.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `arm_audio_statistics.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `arm_audio_statistics_dnsmos.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `arm_audio_statistics_fourarm.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `asr2_hybrid__kokoro.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `asr2_whisper_cpp__ggml-base.bin.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `asr2_whisper_cpp__ggml-large-v3.bin.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `asr2_whisper_cpp_hybrid__ggml-base.bin.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `asr_backends__aishell3.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `asr_backends__kokoro.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `asr_backends__ljspeech.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `asr_backends_large__aishell3.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `asr_backends_large__kokoro.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `asr_backends_large__ljspeech.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `asr_energy_vad_ja.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `asr_hybrid_zh.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `asr_ja_control_preexisting_kouyahijiri.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `asr_ja_cutting_control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `asr_ja_hypotheses.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `asr_ja_largev3_hybrid.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `asr_ja_largev3_readings.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `asr_ja_reader__botchan-by-soseki-natsume-2.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `asr_ja_reader__gan-by-ogai-mori.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `asr_ja_reader__kouyahijiri-by-kyoka-izumi.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `asr_ja_reader__kusamakura-by-soseki-natsume.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `asr_ja_reading_per_reader.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `asr_ja_readings.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `asr_ja_trimmed.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `asr_japanese_leadin.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `asr_readalong_ja_confirmation.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `asr_silero_vad_ja.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `asr_silero_vad_ja_holdout.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `asr_silero_whisper_ja_confirmation.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `asr_silero_whisper_ja_offset20.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `asr_zh_ggml-base.bin.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `asr_zh_ggml-large-v3.bin.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `attribution_hybrid__anne_pilot.json` | SKIPPED: 'rows' is not a list of scored arms |
| `attribution_hybrid__evidence_direct_pilot.json` | SKIPPED: 'rows' is not a list of scored arms |
| `attribution_hybrid__evidence_joint_pilot.json` | SKIPPED: 'rows' is not a list of scored arms |
| `attribution_hybrid__evidence_joint_robustness2.json` | SKIPPED: 'rows' is not a list of scored arms |
| `attribution_hybrid__mixed_adapter_joint_pilot.json` | SKIPPED: 'rows' is not a list of scored arms |
| `attribution_hybrid__open5_pilot.json` | SKIPPED: 'rows' is not a list of scored arms |
| `attribution_hybrid__sequence_joint_pilot.json` | SKIPPED: 'rows' is not a list of scored arms |
| `attribution_hybrid__sequence_repeat_joint_pilot.json` | SKIPPED: 'rows' is not a list of scored arms |
| `audible_errors.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `audio_views.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `background_speakers_ab.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `background_speakers_eval.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `background_speakers_threepass.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `baseline_heldout__husky_baritone_40s_m_2.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `baseline_heldout__husky_baritone_40s_m_scifi.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `baseline_heldout__husky_tenor_30s_m_literary.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `baseline_heldout__silky_baritone_30s_m_fantasy.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `baseline_heldout__warm_baritone_30s_m_2.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `baseline_heldout__warm_baritone_30s_m_scifi.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `blinded_listening.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `blinded_listening_ratings.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `candidate_restriction.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `candidate_scoring_feasibility.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `candidate_scoring_feasibility__endpoint.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `cascade_state__seriesa16__a6000-batchtrig.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `cascade_state__seriesa16__a6000-contig.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `cascade_state__seriesa16__local-batchtrig.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `cascade_state__seriesa16__thunder-a6000.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `cascade_state__seriesa16__tuned-cheap-arm.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `cascade_state__seriesb03__a6000-batchtrig.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `cascade_state__seriesb03__a6000-contig.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `cascade_state__seriesb03__local-batchtrig.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `cascade_state__seriesb03__local-bt-rep1.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `cascade_state__seriesb03__local-bt-rep2.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `cascade_state__seriesb03__thunder-a6000.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `cascade_state__seriesb03__tuned-cheap-arm.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `cascade_state__seriesd3__a6000-batchtrig.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `cascade_state__seriesd3__a6000-newbook.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `cascade_state__seriesd3__local-batchtrig.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `cascade_state__seriesd3__tuned-cheap-arm.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `cascade_state__setcx18__a6000-batchtrig.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `cascade_state__setcx18__a6000-newbook.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `cascade_state__setcx18__local-batchtrig.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `cascade_state__setcx18__tuned-cheap-arm.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `chapter_cuts_20260914.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `chapter_cuts_cleangold_20260914.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `chapter_manifest.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `chapter_validation.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `character_distinctiveness.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `character_traits.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `chinese_attribution__r16_seed20260904__jy_test__20260908.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `chinese_attribution__r16_seed20260904__wp_test__20260908.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `chinese_attribution__r16_seed20260905__jy_test__20260908.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `chinese_attribution__r16_seed20260905__wp_test__20260908.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `chinese_attribution__r16_seed20260906__jy_test__20260908.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `chinese_attribution__r16_seed20260906__wp_test__20260908.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `chinese_attribution__r32_seed20260904__jy_test__20260908.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `chinese_attribution__r32_seed20260904__wp_test__20260908.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `chinese_attribution__r32_seed20260905__jy_test__20260908.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `chinese_attribution__r32_seed20260905__wp_test__20260908.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `chinese_attribution__r32_seed20260906__jy_test__20260908.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `chinese_attribution__r32_seed20260906__wp_test__20260908.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `chinese_attribution__r8_seed20260904__jy_test__20260908.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `chinese_attribution__r8_seed20260904__wp_test__20260908.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `chinese_attribution__r8_seed20260905__jy_test__20260908.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `chinese_attribution__r8_seed20260905__wp_test__20260908.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `chinese_attribution__r8_seed20260906__jy_test__20260908.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `chinese_attribution__r8_seed20260906__wp_test__20260908.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `chinese_attribution_frame.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `chinese_attribution_jy.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `chinese_attribution_jy_fixed.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `chinese_attribution_wp.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `chinese_attribution_wp_fixed.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `chunk11_stability.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `chunk_completion.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `chunk_completion_goal31.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `chunk_completion_qwen3.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `clone_vs_lora_seeded.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `cluster_vs_name.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `constraint_refine.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `contextual_mandarin_tone_generated_n150.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `contextual_mandarin_tone_n150.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `corpus_hnr_baseline.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `cpu_chain_release.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `crossbook_normalization.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `crossbook_normalization_pilot.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `crowd_group_rule_chapter.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `crowd_group_rule_gate.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `crowd_group_rule_pdnc.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `ctc_japanese_boundary_n10.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `ctc_japanese_boundary_n150.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `custom_voice_instruct_drift__ryan_arc1_20260918.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `dataset_prosodic_spread.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `dataset_ref_audit.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `dataset_source_identification.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `dataset_speaker_consistency.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `dataset_speaker_consistency_n10.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `dataset_tone_spread.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `dead_air_scan_20260918.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `decontaminate_batch1.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `decontaminate_batch2.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `decontaminate_batch3.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `decontaminate_batch4.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `decontaminate_batch5.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `decontaminate_batch6.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `descriptor_candidates.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `dialogue_attribution.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `dialogue_attribution_library.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `dialogue_map_compare.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `dialogue_map_compare_fresh.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `dila_candidate_logprob_canary__qwen3-14b__20260908.json` | SKIPPED: 'rows' is not a list of scored arms |
| `distill_eval__qwen35_35b_a3b_bf16_speaker_longcontext_tophalf_5epoch-corrected-gold-a100-loaderfix-20260828.INVALID.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `distill_eval__qwen38_27b_fp8_author_heldout_balanced-fp8-corrected-gold-a100-loaderfix-20260829.CORRECTION.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `distill_eval__qwen38_27b_fp8_author_heldout_balanced_lr2e5_1epoch-fp8-corrected-gold-a100-20260830.CORRECTION.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `distill_eval__qwen38_27b_nf4_author_heldout_balanced-corrected-gold-a6000-loaderfix-20260829.CORRECTION.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `duration_length_intervention.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `duration_outlier_analysis.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `duration_probe.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `duration_probe_20260811_overnight.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `duration_probe_20260811_rerun.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `duration_probe_same_speaker_20260815.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `earcheck_separator_key.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `earcheck_separator_package.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `earcheck_separator_results.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `ecapa_duration_confound.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `elson_trigram__seriesa16.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `elson_trigram__seriesb03.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `elson_trigram__seriesd3.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `elson_trigram__setcx18.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `elson_trigram_w3200.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `epub_extraction_fidelity.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `epub_extractor_comparison.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `evidence_adjudication__pilot.json` | SKIPPED: 'rows' is not a list of scored arms |
| `expected_prosody__ja_n150.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `expected_prosody__zh_n150.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `expected_prosody_fusion__ja_n150.json` | SKIPPED: 'rows' is not a list of scored arms |
| `expected_prosody_fusion__zh_n150.json` | SKIPPED: 'rows' is not a list of scored arms |
| `expected_prosody_ja.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `expected_prosody_ja_n200.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `expected_prosody_zh.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `expected_prosody_zh_n200.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `external_comparability.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `fallback_policy.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `final_release_after_remaining_gpu_research.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `fix_verification.json` | SKIPPED: not a result object (list) |
| `floor_test__nofloor_4ep__fidelity.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `floor_test__nofloor_4ep_ga4__fidelity.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `frontend_exposure.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `full_api_gpu_20260816.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `full_sequence_scoring__llamacpp_calibration.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `gate_known_bad.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `gate_known_good.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `gate_postpromotion__breathy_alto_50s_f_fantasy_n20.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__breathy_alto_50s_f_fantasy.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__breathy_baritone_40s_m_literary.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__breathy_baritone_40s_m_military_1.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__breathy_baritone_40s_m_military_2.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__breathy_mezzo_20s_f_scifi.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__breathy_tenor_18s_m_supernatural.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__breathy_tenor_20s_m_fantasy.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__breathy_tenor_50s_m_fantasy.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__crisp_mezzo_30s_f.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__crisp_tenor_20s_m.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__crisp_tenor_30s_m_fantasy.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__gravelly_baritone_50s_m_scifi.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__husky_alto_40s_f.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__husky_baritone_20s_m_anime.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__husky_baritone_20s_m_supernatural.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__husky_baritone_35s_m.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__husky_baritone_40s_m_1.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__husky_baritone_40s_m_2.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__husky_baritone_40s_m_military.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__husky_baritone_40s_m_scifi.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__husky_baritone_50s_m_gothic.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__husky_baritone_50s_m_military.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__husky_soprano_20s_f.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__husky_tenor_30s_m.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__husky_tenor_30s_m_fantasy.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__husky_tenor_30s_m_literary.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__silky_alto_40s_f.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__silky_alto_40s_f_cyberpunk.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__silky_alto_40s_f_literary_1.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__silky_baritone_30s_m.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__silky_baritone_30s_m_fantasy.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__silky_baritone_40s_m_scifi.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__silky_baritone_45s_m.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__silky_mezzo_10s_f_fantasy.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__silky_mezzo_30s_f_fantasy.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__silky_mezzo_30s_f_supernatural.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__velvety_mezzo_30s_f_gothic.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__warm_alto_40s_f_1.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__warm_alto_40s_f_2.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__warm_alto_50s_f_anime.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__warm_alto_50s_f_gothic.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__warm_baritone_30s_m_1.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__warm_baritone_30s_m_2.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__warm_baritone_30s_m_3.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__warm_baritone_30s_m_fantasy_1.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__warm_baritone_30s_m_fantasy_2.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__warm_baritone_30s_m_scifi.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__warm_baritone_40s_m_1.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__warm_baritone_40s_m_2.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__warm_baritone_40s_m_4.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__warm_baritone_40s_m_5.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__warm_baritone_40s_m_fantasy.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__warm_baritone_40s_m_military.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__warm_baritone_40s_m_scifi.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__warm_baritone_50s_m.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__warm_baritone_50s_m_gothic.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__warm_bass_50s_m_fantasy.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__warm_mezzo_20s_f_anime.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__warm_mezzo_30s_f.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__warm_mezzo_30s_f_fantasy_1.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__warm_mezzo_30s_f_fantasy_2.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__warm_tenor_20s_m.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__warm_tenor_20s_m_scifi.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__warm_tenor_25s_m_military.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__warm_tenor_30s_m_1.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__warm_tenor_30s_m_2.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_promote__warm_tenor_30s_m_gothic.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_recheck__silky_alto_40s_f_literary_1.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_recheck__silky_baritone_45s_m.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_recheck__velvety_mezzo_30s_f_gothic.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `gate_reference_rank1__breathy_alto_50s_f_fantasy.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `gate_reference_rank1__husky_baritone_20s_m_supernatural.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `gate_reference_rank1__husky_baritone_40s_m_2.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `gate_reference_rank1__husky_baritone_40s_m_scifi.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `gate_reference_rank1__husky_soprano_20s_f.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `gate_reference_rank1__husky_tenor_30s_m_literary.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `gate_reference_rank1__silky_alto_40s_f_literary_1.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `gate_reference_rank1__silky_baritone_30s_m_fantasy.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `gate_reference_rank1__silky_baritone_45s_m.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `gate_reference_rank1__silky_mezzo_30s_f_supernatural.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `gate_reference_rank1__velvety_mezzo_30s_f_gothic.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `gate_reference_rank1__warm_alto_50s_f_gothic.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `gate_reference_rank1__warm_baritone_30s_m_2.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `gate_reference_rank1__warm_baritone_30s_m_scifi.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `gate_reference_rank1__warm_baritone_50s_m_gothic.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `gate_reference_rank1__warm_bass_50s_m_fantasy.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `gate_reference_rank1__warm_mezzo_20s_f_anime.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `gate_reference_rank1__warm_mezzo_30s_f.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `gate_reference_rank1__warm_tenor_20s_m.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `gate_reference_rank1__warm_tenor_20s_m_scifi.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `gate_reference_rank1__warm_tenor_30s_m_gothic.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `gate_reference_rank2__breathy_alto_50s_f_fantasy.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `gate_reference_rank2__husky_baritone_20s_m_supernatural.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `gate_reference_rank2__silky_alto_40s_f_literary_1.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `gate_reference_rank2__silky_baritone_45s_m.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `gate_reference_rank2__velvety_mezzo_30s_f_gothic.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `gate_reference_rank2__warm_alto_50s_f_gothic.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `generated_audio_quality.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `generation_realtime_rate.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `generation_realtime_rate__postmerge-20260929.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `generation_realtime_rate_merged_20260912.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded__breathy_alto_50s_f_fantasy__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded__breathy_alto_50s_f_fantasy__rebuilt.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded__breathy_alto_50s_f_fantasy__shipped.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded__breathy_mezzo_20s_f_scifi__rebuilt.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded__breathy_mezzo_20s_f_scifi__shipped.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded__breathy_tenor_18s_m_supernatural__rebuilt.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded__breathy_tenor_18s_m_supernatural__shipped.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded__crisp_mezzo_30s_f__rebuilt.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded__crisp_mezzo_30s_f__shipped.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded__husky_baritone_20s_m_supernatural__rebuilt.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded__husky_baritone_20s_m_supernatural__shipped.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded__velvety_mezzo_30s_f_gothic__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded__velvety_mezzo_30s_f_gothic__rebuilt.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded__velvety_mezzo_30s_f_gothic__shipped.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded__warm_alto_40s_f_1__rebuilt.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded__warm_alto_40s_f_1__shipped.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded__warm_baritone_40s_m_1__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded__warm_baritone_40s_m_1__rebuilt.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded__warm_baritone_40s_m_1__shipped.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded__warm_tenor_20s_m__rebuilt.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded__warm_tenor_20s_m__shipped.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__breathy_alto_50s_f_fantasy.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__breathy_baritone_40s_m_military_1.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__breathy_baritone_40s_m_military_2.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__breathy_mezzo_20s_f_scifi.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__breathy_tenor_18s_m_supernatural.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__breathy_tenor_20s_m_fantasy.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__breathy_tenor_50s_m_fantasy.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__bright_tenor_30s_m.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__crisp_mezzo_30s_f.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__crisp_tenor_20s_m.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__crisp_tenor_30s_m_fantasy.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__gravelly_baritone_50s_m_scifi.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__husky_alto_40s_f.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__husky_baritone_20s_m_anime.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__husky_baritone_20s_m_supernatural.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__husky_baritone_35s_m.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__husky_baritone_40s_m_1.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__husky_baritone_40s_m_2.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__husky_baritone_40s_m_military.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__husky_baritone_40s_m_scifi.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__husky_baritone_50s_m_gothic.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__husky_baritone_50s_m_military.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__husky_soprano_20s_f.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__husky_tenor_30s_m.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__husky_tenor_30s_m_fantasy.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__husky_tenor_30s_m_literary.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__silky_alto_40s_f_cyberpunk.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__silky_alto_40s_f_literary_2.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__silky_baritone_30s_m.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__silky_baritone_30s_m_fantasy.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__silky_baritone_40s_m_scifi.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__silky_mezzo_10s_f_fantasy.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__silky_mezzo_30s_f.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__silky_mezzo_30s_f_fantasy.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__silky_mezzo_30s_f_supernatural.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__warm_alto_40s_f_1.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__warm_alto_40s_f_2.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__warm_alto_40s_f_3.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__warm_alto_50s_f_anime.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__warm_alto_50s_f_gothic.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__warm_baritone_20s_m_postapoc.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__warm_baritone_30s_m_1.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__warm_baritone_30s_m_2.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__warm_baritone_30s_m_3.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__warm_baritone_30s_m_fantasy_1.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__warm_baritone_30s_m_fantasy_2.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__warm_baritone_30s_m_scifi.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__warm_baritone_40s_m_1.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__warm_baritone_40s_m_2.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__warm_baritone_40s_m_3.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__warm_baritone_40s_m_4.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__warm_baritone_40s_m_5.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__warm_baritone_40s_m_military.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__warm_baritone_40s_m_scifi.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__warm_baritone_50s_m.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__warm_baritone_50s_m_gothic.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__warm_bass_50s_m_fantasy.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__warm_mezzo_20s_f_anime.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__warm_mezzo_30s_f.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__warm_mezzo_30s_f_fantasy_1.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__warm_mezzo_30s_f_fantasy_2.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__warm_tenor_20s_m.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__warm_tenor_25s_m_military.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__warm_tenor_30s_m_1.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__warm_tenor_30s_m_2.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `guarded_regate__warm_tenor_30s_m_gothic.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `half_rescue__breathy_alto_50s_f_fantasy__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `half_rescue__velvety_mezzo_30s_f_gothic__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `half_rescue__warm_baritone_40s_m_1__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `hifitts_9017_generate.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `hifitts_9017_score.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `hnr_length_probe.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `homograph_listening_ratings.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `homograph_probe.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `honest_retrains_listening_20260912.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `identity_recheck__breathy_alto_50s_f_fantasy__seed20260902.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `identity_recheck__husky_baritone_20s_m_supernatural__seed20260902.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `identity_recheck__husky_tenor_30s_m__seed20260902.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `identity_recheck__silky_baritone_45s_m__seed20260902.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `identity_recheck__velvety_mezzo_30s_f_gothic__seed20260902.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `identity_recheck__warm_baritone_30s_m_3__seed20260902.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `identity_recheck__warm_baritone_40s_m_1__seed20260902.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `identity_recheck__warm_baritone_50s_m_gothic__seed20260902.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `instruct_audit_20260918.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `instruct_listening.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `instruct_listening_fixed.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `instruct_value.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `instruct_value_seeded.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `instrument_null_test.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `japanese_accent_calibration_key.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `japanese_quote_robustness.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `japanese_text_boundary_n50.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `kansai_otsuka_listening_key.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `kansai_otsuka_listening_package.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `kokoro_generate.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `kokoro_same_speaker_generate.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `kokoro_score.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `lexicon_attributed.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `lexicon_attributed_v2.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `lexicon_backmatter_probe.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `lexicon_candidates.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `lexicon_corpus_candidates.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `lexicon_pilot.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `library_fidelity_control_ryan_seed20260925.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `library_fidelity_merged_20260912_n20_a25.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `library_fidelity_seed_20260827_n20.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `library_fidelity_seed_20260828_n20.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `library_fidelity_seed_20260829_n20.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `library_fidelity_seed_20260831_n20.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `library_fidelity_seed_20260901_n20.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `library_fidelity_seed_20260902_n20.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `library_fidelity_seed_20260903_n20.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `library_fidelity_seed_20260904_n20.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `library_fidelity_seed_20260905_n20.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `library_fidelity_seed_20260906_n20.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `library_fidelity_seed_20260907_n20.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `library_fidelity_seed_20260908_n20.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `library_fidelity_seed_20260909_n20.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `library_fidelity_seed_20260910_n20.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `library_fidelity_seed_20260911_n20.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `library_fidelity_seed_20260912_n20.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `library_fidelity_seed_20260913_n20.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `library_fidelity_seed_20260914_n20.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `library_fidelity_seed_20260915_n20.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `library_fidelity_seed_20260916_n20.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `library_fidelity_seed_20260916_n20_full75.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `library_fidelity_seed_20260917_n20.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `library_fidelity_seed_20260917_n20_full75.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `library_fidelity_seed_20260918_n20.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `library_fidelity_seed_20260918_n20_full75.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `library_fidelity_seed_20260919_n20_full75.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `library_fidelity_seed_20260920_n20_full75.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `library_fidelity_seed_20260921_n20_full75.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `library_fidelity_seed_20260922_n20_full75.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `library_fidelity_seed_20260923_n20_full75.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `library_fidelity_seed_20260924_n20_full75.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `library_fidelity_seed_20260925_n20_full75.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `library_voice_fidelity.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `library_voice_fidelity_n10.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `library_voice_fidelity_postfix.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `library_voice_fidelity_postpromotion_n10.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `library_voice_fidelity_seed_20260824_n20.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `library_voice_fidelity_seed_20260825_n20.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `library_voice_fidelity_seed_20260826_n20.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `library_voice_fidelity_seed_20260830_n20.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `libriquote_2033_narration_adapter_on_narration_generate.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `libriquote_2033_narration_adapter_on_narration_score.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `libriquote_2033_narration_adapter_on_quotes_generate.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `libriquote_2033_narration_adapter_on_quotes_score.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `libriquote_2033_quotes_adapter_on_narration_generate.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `libriquote_2033_quotes_adapter_on_narration_score.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `libriquote_2033_quotes_adapter_on_quotes_generate.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `libriquote_2033_quotes_adapter_on_quotes_score.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `libriquote_4992_narration_adapter_on_narration_generate.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `libriquote_4992_narration_adapter_on_narration_score.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `libriquote_4992_narration_adapter_on_quotes_generate.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `libriquote_4992_narration_adapter_on_quotes_score.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `libriquote_4992_quotes_adapter_on_narration_generate.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `libriquote_4992_quotes_adapter_on_narration_score.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `libriquote_4992_quotes_adapter_on_quotes_generate.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `libriquote_4992_quotes_adapter_on_quotes_score.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `light_novel_coverage.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `listener_impact.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `listening_verdicts.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `ljspeech_generate.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `ljspeech_score.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `local_only__distill_eval__qwen38-effort-low-a6000-tnr4-20260906.json` | Local only. The evaluation trace contains private book text. The repository omits the trace and its scores. |
| `local_only__distill_eval__qwen38-multientry-thinking-low-full-a100-20260901.json` | Local only. The evaluation trace contains private book text. The repository omits the trace and its scores. |
| `local_only__distill_eval__qwen38-multientry-thinking-low-n10-a100-20260831.json` | Local only. The evaluation trace contains private book text. The repository omits the trace and its scores. |
| `local_only__distill_eval__qwen38-multientry-thinking-medium-n10-a100-20260831.json` | Local only. The evaluation trace contains private book text. The repository omits the trace and its scores. |
| `local_only__distill_eval__qwen38-multientry-thinking-xhigh-n10-a100-20260831.json` | Local only. The evaluation trace contains private book text. The repository omits the trace and its scores. |
| `longref__en_generate.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `longref__en_score.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `longref__ja_generate.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `longref__ja_score.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `longref__zh_generate.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `longref__zh_score.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `lora_merge_speed_probe__9070xt-20260912-fixed.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `lora_merge_speed_probe__9070xt-20260912.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `lora_scale_sweep__r32_seed20260904__seriesb03__20260908.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `lora_serving_eval__llama33-q4km-corrected-gold-a100-20260830.CORRECTION.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `lora_serving_eval__muse-glimmer-30b-author-balanced-tplfix-a6000-gold-schema-checked-20260911.ARM_INVALID.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `lora_serving_eval__muse-glimmer-30b-hardcases-a6000-gold-schema-checked-20260911.ARM_INVALID.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `lora_serving_eval__muse-glimmer-30b-task4k-a6000-gold-schema-checked-20260911.ARM_INVALID.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `lora_serving_eval__qwen35-9b-q4km-clean-gold-local-20260827.CORRECTION.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `lora_serving_eval__qwen35-9b-q6k-baseline-clean-gold-local-20260827.CORRECTION.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `lora_serving_eval__qwen35-9b-q8-baseline-clean-gold-local-20260827.CORRECTION.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `lora_serving_eval__qwen38-author-balanced-refusal-scale-contract-a6000-20260901d.ARM_INVALID.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `lora_serving_eval__scout-q4km-corrected-gold-a100-20260830.CORRECTION.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `medoid_counterexample.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `medoid_library_retrain.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `modernbooknlp_direct__Persuasion.json` | SKIPPED: 'rows' is not a list of scored arms |
| `modernbooknlp_direct__TheGambler.json` | SKIPPED: 'rows' is not a list of scored arms |
| `modernbooknlp_direct__TheSunAlsoRises.json` | SKIPPED: 'rows' is not a list of scored arms |
| `modernbooknlp_direct__anneofgreengables.json` | SKIPPED: 'rows' is not a list of scored arms |
| `modernbooknlp_joint__Persuasion.json` | SKIPPED: 'rows' is not a list of scored arms |
| `modernbooknlp_joint__TheGambler.json` | SKIPPED: 'rows' is not a list of scored arms |
| `modernbooknlp_joint__TheSunAlsoRises.json` | SKIPPED: 'rows' is not a list of scored arms |
| `modernbooknlp_joint__anneofgreengables.json` | SKIPPED: 'rows' is not a list of scored arms |
| `name_consistency.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `name_variant_triage.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `nonprose_category_expansion.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `nonprose_category_expansion_pilot.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `nonprose_gate.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `nonprose_mechanism.json` | SKIPPED: 'rows' is not a list of scored arms |
| `nonprose_replication.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `nonprose_replication_pilot.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `nonprose_split.json` | SKIPPED: 'rows' is not a list of scored arms |
| `nonprose_split_v2.json` | SKIPPED: 'rows' is not a list of scored arms |
| `offbyone_turns.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `overnight_release.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `paired_arm_check__lr2e4_r16_20260907.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `pass2_keep_scope_ab.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `pdnc_character_style_selector__pilot.json` | SKIPPED: 'rows' is not a list of scored arms |
| `pdnc_context_audit.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `pdnc_eval.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pdnc_eval__goal13_development_ahandfulofdust.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pdnc_eval__goal13_development_thegambler.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pdnc_eval__goal13_development_themysteriousaffairatstyles.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pdnc_eval__goal13_heldout_emma.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pdnc_eval__goal13_heldout_mansfieldpark.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pdnc_eval__goal13_heldout_northangerabbey.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pdnc_eval__goal13_heldout_persuasion.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pdnc_eval__goal13_heldout_senseandsensibility.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pdnc_eval__goal13mm_development_ahandfulofdust.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pdnc_eval__goal13mm_development_thegambler.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pdnc_eval__goal13mm_development_themysteriousaffairatstyles.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pdnc_eval__goal13mm_heldout_emma.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pdnc_eval__goal13mm_heldout_mansfieldpark.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pdnc_eval__goal13mm_heldout_northangerabbey.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pdnc_eval__goal13mm_heldout_persuasion.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pdnc_eval__goal13mm_heldout_senseandsensibility.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pdnc_eval__mixed_adapter_clean_heldout_n900.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pdnc_eval__mixed_adapter_clean_heldout_n900_b10.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pdnc_eval__qwen35_9b_author_five_new_heldout_20260828.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pdnc_eval__qwen3_14b_r16_seed20260905_canary.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pdnc_eval__qwen3_14b_r32_seed20260904_canary.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pdnc_eval__r16_seed20260904__canary__20260908.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pdnc_eval__r16_seed20260905__canary__20260908.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pdnc_eval__r16_seed20260906__canary__20260908.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pdnc_eval__r32_seed20260904__canary__20260908.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pdnc_eval__r32_seed20260905__canary__20260908.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pdnc_eval__r32_seed20260906__canary__20260908.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pdnc_eval__r8_seed20260904__canary__20260908.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pdnc_eval__r8_seed20260905__canary__20260908.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pdnc_eval__r8_seed20260906__canary__20260908.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pdnc_eval_full.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pdnc_eval_full_summary.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pdnc_eval_mixed.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pdnc_failure_telemetry.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pdnc_generalisation.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pdnc_luar_character_selector__pilot.json` | SKIPPED: 'rows' is not a list of scored arms |
| `pdnc_new_adapter_adapter_author_heldout_balanced_full_b5.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pdnc_new_adapter_adapter_speaker_hardcases_split_nonmajor_full_b5.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pdnc_new_adapter_adapter_speaker_longcontext_tophalf_5epoch_full_b5.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pdnc_old_adapter_adapter_ln_full_b5.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pdnc_old_adapter_adapter_ln_n200_b5.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pdnc_old_adapter_adapter_mixed_full_b5.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pdnc_old_adapter_adapter_mixed_n200_b5.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pdnc_old_adapter_attrib-lora-25_n200_b5.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pdnc_old_adapter_attrib-lora-50_n200_b5.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pdnc_old_adapter_attrib-lora-75_n200_b5.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pdnc_old_adapter_attrib-lora-alldata_n200_b5.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pdnc_old_adapter_attrib-lora-f16_full_b5.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pdnc_old_adapter_attrib-lora-f16_n200_b5.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pdnc_pilots_paired.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `pitch_profile_matrix.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pitch_profile_matrix_pilot.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pitch_quality_SSB0748.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pitch_quality_longref.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pitch_quality_probe.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pitch_quality_probe_n200.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pitch_separation.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pitch_stability.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pr308_narration_context__seriesa16_setcx18__current.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `production_trigram_audit.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `proper_noun_pronunciation.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `prose_vs_nonprose.json` | SKIPPED: 'rows' is not a list of scored arms |
| `prose_vs_nonprose_v2.json` | SKIPPED: 'rows' is not a list of scored arms |
| `prose_vs_nonprose_v3.json` | SKIPPED: 'rows' is not a list of scored arms |
| `prosody_fidelity_en.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `prosody_fidelity_en_n100.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `prosody_fidelity_en_n150.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `prosody_fidelity_en_n40.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `prosody_fidelity_ja.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `prosody_fidelity_ja_n100.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `prosody_fidelity_ja_n150.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `prosody_fidelity_ja_n40.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `prosody_fidelity_zh.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `prosody_fidelity_zh_n100.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `prosody_fidelity_zh_n150.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `prosody_fidelity_zh_n40.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `prosody_hifitts_9017.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `prosody_libriquote_2033_narration_adapter_on_narration.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `prosody_libriquote_2033_narration_adapter_on_quotes.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `prosody_libriquote_2033_quotes_adapter_on_narration.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `prosody_libriquote_2033_quotes_adapter_on_quotes.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `prosody_libriquote_4992_narration_adapter_on_narration.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `prosody_libriquote_4992_narration_adapter_on_quotes.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `prosody_libriquote_4992_quotes_adapter_on_narration.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `prosody_libriquote_4992_quotes_adapter_on_quotes.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `prosody_second_english__husky_baritone_50s_m_military.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `prosody_second_english__husky_soprano_20s_f.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `prosody_second_english__silky_alto_40s_f.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `prosody_second_english__silky_baritone_30s_m.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `prosody_second_english__silky_baritone_40s_m_scifi.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `prosody_second_english__warm_baritone_30s_m_1.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `prosody_second_english__warm_baritone_30s_m_scifi.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `prosody_second_english__warm_baritone_50s_m.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `prosody_time_split__warm_baritone_30s_m_1.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `prune_retrain__breathy_alto_50s_f_fantasy__control_rep2_fidelity.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `prune_retrain__breathy_alto_50s_f_fantasy__fidelity.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `prune_retrain__husky_baritone_20s_m_supernatural__control_rep2_fidelity.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `prune_retrain__husky_baritone_20s_m_supernatural__fidelity.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `prune_retrain__silky_baritone_30s_m__control_rep2_fidelity.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `prune_retrain__silky_baritone_30s_m__fidelity.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `prune_retrain__silky_baritone_45s_m__control_rep2_fidelity.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `prune_retrain__silky_baritone_45s_m__fidelity.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `prune_retrain__warm_alto_50s_f_gothic__control_rep2_fidelity.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `prune_retrain__warm_alto_50s_f_gothic__fidelity.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `quote_segmenter_pdnc_20260918.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `realizable_router.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `reasoning_trace_probe__usual_suspects_20260914.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `rebuild_newexp__breathy_mezzo_20s_f_scifi__rebuilt.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `rebuild_newexp__breathy_mezzo_20s_f_scifi__shipped.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `rebuild_newexp__breathy_tenor_18s_m_supernatural__rebuilt.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `rebuild_newexp__breathy_tenor_18s_m_supernatural__shipped.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `rebuild_newexp__warm_alto_40s_f_1__rebuilt.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `rebuild_newexp__warm_alto_40s_f_1__shipped.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `rebuild_newexp__warm_tenor_20s_m__rebuilt.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `rebuild_newexp__warm_tenor_20s_m__shipped.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `ref_clip_edges.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `ref_clip_match.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_audit.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_intervention__husky_baritone_20s_m_anime.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_intervention_sharp.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_rank1_all21.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `reference_rank1_pilot.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `reference_rank2_failed.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `reference_spread__21seed_aggregate_20260828.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `reference_spread__en.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm0.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm0_seed20260825.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm0_seed20260826.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm0_seed20260827.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm0_seed20260828.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm0_seed20260829.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm0_seed20260830.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm0_seed20260831.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm0_seed20260901.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm0_seed20260902.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm0_seed20260903.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm0_seed20260904.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm0_seed20260905.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm0_seed20260906.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm0_seed20260907.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm0_seed20260908.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm0_seed20260909.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm0_seed20260910.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm0_seed20260911.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm0_seed20260912.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm0_seed20260913.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm0_seed20260914.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm1.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm1_seed20260825.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm1_seed20260826.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm1_seed20260827.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm1_seed20260828.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm1_seed20260829.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm1_seed20260830.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm1_seed20260831.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm1_seed20260901.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm1_seed20260902.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm1_seed20260903.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm1_seed20260904.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm1_seed20260905.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm1_seed20260906.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm1_seed20260907.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm1_seed20260908.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm1_seed20260909.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm1_seed20260910.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm1_seed20260911.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm1_seed20260912.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm1_seed20260913.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm1_seed20260914.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm2.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm2_seed20260825.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm2_seed20260826.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm2_seed20260827.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm2_seed20260828.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm2_seed20260829.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm2_seed20260830.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm2_seed20260831.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm2_seed20260901.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm2_seed20260902.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm2_seed20260903.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm2_seed20260904.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm2_seed20260905.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm2_seed20260906.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm2_seed20260907.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm2_seed20260908.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm2_seed20260909.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm2_seed20260910.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm2_seed20260911.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm2_seed20260912.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm2_seed20260913.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm2_seed20260914.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm3.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm3_seed20260825.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm3_seed20260826.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm3_seed20260827.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm3_seed20260828.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm3_seed20260829.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm3_seed20260830.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm3_seed20260831.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm3_seed20260901.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm3_seed20260902.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm3_seed20260903.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm3_seed20260904.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm3_seed20260905.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm3_seed20260906.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm3_seed20260907.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm3_seed20260908.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm3_seed20260909.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm3_seed20260910.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm3_seed20260911.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm3_seed20260912.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm3_seed20260913.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_generate_arm3_seed20260914.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm0.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm0_seed20260825.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm0_seed20260826.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm0_seed20260827.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm0_seed20260828.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm0_seed20260829.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm0_seed20260830.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm0_seed20260831.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm0_seed20260901.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm0_seed20260902.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm0_seed20260903.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm0_seed20260904.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm0_seed20260905.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm0_seed20260906.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm0_seed20260907.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm0_seed20260908.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm0_seed20260909.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm0_seed20260910.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm0_seed20260911.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm0_seed20260912.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm0_seed20260913.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm0_seed20260914.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm1.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm1_seed20260825.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm1_seed20260826.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm1_seed20260827.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm1_seed20260828.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm1_seed20260829.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm1_seed20260830.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm1_seed20260831.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm1_seed20260901.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm1_seed20260902.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm1_seed20260903.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm1_seed20260904.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm1_seed20260905.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm1_seed20260906.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm1_seed20260907.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm1_seed20260908.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm1_seed20260909.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm1_seed20260910.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm1_seed20260911.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm1_seed20260912.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm1_seed20260913.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm1_seed20260914.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm2.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm2_seed20260825.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm2_seed20260826.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm2_seed20260827.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm2_seed20260828.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm2_seed20260829.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm2_seed20260830.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm2_seed20260831.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm2_seed20260901.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm2_seed20260902.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm2_seed20260903.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm2_seed20260904.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm2_seed20260905.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm2_seed20260906.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm2_seed20260907.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm2_seed20260908.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm2_seed20260909.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm2_seed20260910.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm2_seed20260911.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm2_seed20260912.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm2_seed20260913.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm2_seed20260914.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm3.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm3_seed20260825.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm3_seed20260826.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm3_seed20260827.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm3_seed20260828.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm3_seed20260829.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm3_seed20260830.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm3_seed20260831.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm3_seed20260901.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm3_seed20260902.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm3_seed20260903.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm3_seed20260904.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm3_seed20260905.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm3_seed20260906.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm3_seed20260907.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm3_seed20260908.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm3_seed20260909.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm3_seed20260910.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm3_seed20260911.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm3_seed20260912.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm3_seed20260913.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_spread__en_score_arm3_seed20260914.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__breathy_alto_50s_f_fantasy.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__breathy_baritone_40s_m_military_1.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__breathy_baritone_40s_m_military_2.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__breathy_mezzo_20s_f_scifi.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__breathy_tenor_18s_m_supernatural.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__breathy_tenor_20s_m_fantasy.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__breathy_tenor_50s_m_fantasy.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__bright_tenor_30s_m.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__crisp_mezzo_30s_f.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__crisp_tenor_20s_m.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__crisp_tenor_30s_m_fantasy.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__gravelly_baritone_50s_m_scifi.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__husky_alto_40s_f.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__husky_baritone_20s_m_anime.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__husky_baritone_20s_m_supernatural.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__husky_baritone_35s_m.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__husky_baritone_40s_m_1.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__husky_baritone_40s_m_2.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__husky_baritone_40s_m_military.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__husky_baritone_40s_m_scifi.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__husky_baritone_50s_m_gothic.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__husky_baritone_50s_m_military.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__husky_soprano_20s_f.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__husky_tenor_30s_m.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__husky_tenor_30s_m_fantasy.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__husky_tenor_30s_m_literary.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__silky_alto_40s_f_cyberpunk.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__silky_alto_40s_f_literary_2.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__silky_baritone_30s_m.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__silky_baritone_30s_m_fantasy.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__silky_baritone_40s_m_scifi.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__silky_mezzo_10s_f_fantasy.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__silky_mezzo_30s_f.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__silky_mezzo_30s_f_fantasy.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__silky_mezzo_30s_f_supernatural.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__velvety_mezzo_30s_f_gothic.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__warm_alto_40s_f_1.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__warm_alto_40s_f_2.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__warm_alto_40s_f_3.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__warm_alto_50s_f_anime.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__warm_alto_50s_f_gothic.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__warm_baritone_20s_m_postapoc.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__warm_baritone_30s_m_1.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__warm_baritone_30s_m_2.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__warm_baritone_30s_m_3.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__warm_baritone_30s_m_fantasy_1.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__warm_baritone_30s_m_fantasy_2.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__warm_baritone_30s_m_scifi.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__warm_baritone_40s_m_1.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__warm_baritone_40s_m_2.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__warm_baritone_40s_m_3.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__warm_baritone_40s_m_4.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__warm_baritone_40s_m_5.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__warm_baritone_40s_m_fantasy.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__warm_baritone_40s_m_military.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__warm_baritone_40s_m_scifi.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__warm_baritone_50s_m.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__warm_baritone_50s_m_gothic.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__warm_bass_50s_m_fantasy.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__warm_mezzo_20s_f_anime.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__warm_mezzo_30s_f.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__warm_mezzo_30s_f_fantasy_1.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__warm_mezzo_30s_f_fantasy_2.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__warm_tenor_20s_m.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__warm_tenor_25s_m_military.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__warm_tenor_30s_m_1.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__warm_tenor_30s_m_2.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `regate_vf__warm_tenor_30s_m_gothic.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `repair_candidate_reference_text.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `repetition_scan.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `rescore_vf__breathy_alto_50s_f_fantasy.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `rescore_vf__crisp_mezzo_30s_f.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `rescore_vf__husky_baritone_20s_m_supernatural.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `rescore_vf__husky_tenor_30s_m.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `rescore_vf__velvety_mezzo_30s_f_gothic.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `rescore_vf__warm_baritone_30s_m_3.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `rescore_vf__warm_baritone_40s_m_1.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `rescore_vf__warm_baritone_50s_m_gothic.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `residual_errors.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `respelling_dot_allrows_n1600.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `respelling_e_row__ay.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `respelling_e_row__ay_n1200.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `respelling_e_row__ay_n1600.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `respelling_e_row__ay_n800.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `respelling_e_row__ay_sample2.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `respelling_e_row__e.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `respelling_e_row__ei.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `respelling_earcheck.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `respelling_five_terms_ja.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `respelling_five_terms_unattributed.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `respelling_hyphen_allrows_n1600.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `respelling_measure.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `respelling_measure_rescored.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `respelling_measure_shipped_neither_20260913.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `respelling_none_allrows.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `respelling_none_allrows_n1600.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `respelling_none_allrows_n3200.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `respelling_pauses.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `respelling_pauses_allrows.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `respelling_pauses_allrows_4arm.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `respelling_pauses_separators.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `respelling_pauses_separators_3arm.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `respelling_rule_b.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `respelling_rule_b_rescored.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `respelling_selectivity.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `respelling_separator__dot.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `respelling_separator__none.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `respelling_separator__none_n400.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `respelling_separator__space.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `respelling_space_allrows_n1600.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `retrain_bad_refs.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `retrain_honest.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `retrain_rebuild_group.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `retrofit_dialogue_map.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `riqua_coverage.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `robotic_proxy_clips.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `roster_order_bias.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `run_lengths.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `scale_vs_register.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `scene_aware_casting.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `scene_narrowing_w3200.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `script_text_fidelity.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `script_text_fidelity_fresh.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `second_english__husky_baritone_50s_m_military_generate.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `second_english__husky_soprano_20s_f_generate.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `second_english__silky_alto_40s_f_generate.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `second_english__silky_baritone_30s_m_generate.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `second_english__silky_baritone_40s_m_scifi_generate.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `second_english__warm_baritone_30s_m_1_generate.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `second_english__warm_baritone_30s_m_scifi_generate.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `second_english__warm_baritone_50s_m_generate.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `second_rater_listening.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `second_rater_ratings.json` | SKIPPED: 'rows' is not a list of scored arms |
| `seed_adapter_quality_probe.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `seed_adapter_quality_probe_n10.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `seed_adapter_quality_ratings.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `seed_adapter_quality_ratings_n10.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `seed_instruction_controls.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `segmentation_classifier.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `selection_gap_recheck.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `shipped_book_lexicon_coverage.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `shipped_term_triage.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `shipping_readiness.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `shipping_voices_listening_20260912.json` | SKIPPED: 'rows' is not a list of scored arms |
| `simd_benchmark.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `source_coverage_single.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `source_encoding_audit.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `split_quote_evidence.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `stack_overlap.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `stage6_instruction_source.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `stage6_scene_aware_casting.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `statistic_discriminability.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `symbolization.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `symbolization_owari.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `text_audio_alignment_pilot.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `three_pass_vs_single.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `three_pass_vs_single_fallback.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `three_pass_vs_single_mapped.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `three_pass_vs_single_pdnc.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `three_pass_vs_single_pdnc_resumed.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `three_pass_vs_single_qwen3.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `three_pass_vs_single_setcx18.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `thunder_attribution_verification__20260930.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `thunder_audio_verification__20260930.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `thunder_completed_followups_verification__20260930.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `thunder_completed_quality_verification__20260930.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `thunder_cpu_followups_verification__20260930.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `thunder_fullchapter_speed_verification__20260930.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `thunder_identity_verification__20260930.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `thunder_japanese_development_verification__20260930.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `thunder_listening_followup_verification__20260930.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `tight_gate__local_dataset_001_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_001_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_001_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_001_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_002_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_002_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_002_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_002_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_003_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_003_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_003_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_003_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_004_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_004_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_004_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_004_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_005_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_005_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_005_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_005_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_006_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_006_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_006_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_006_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_008_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_008_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_008_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_008_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_009_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_009_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_009_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_009_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_010_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_010_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_010_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_010_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_011_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_011_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_011_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_011_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_012_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_012_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_012_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_012_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_013_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_013_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_013_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_013_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_014_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_014_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_014_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_014_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_015_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_015_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_015_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_015_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_016_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_016_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_016_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_016_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_017_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_017_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_017_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_017_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_018_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_018_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_018_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_018_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_019_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_019_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_019_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_019_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_021_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_021_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_021_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_021_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_022_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_022_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_022_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_022_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_023_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_023_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_023_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_023_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_024_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_024_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_024_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_024_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_025_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_025_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_025_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_025_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_026_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_026_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_026_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_026_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_027_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_027_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_027_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_027_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_028_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_028_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_028_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_028_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_029_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_029_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_029_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_029_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_030_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_030_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_030_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_030_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_031_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_031_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_031_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_031_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_032_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_032_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_032_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_032_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_033_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_033_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_033_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_033_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_034_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_034_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_034_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_034_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_035_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_035_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_035_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_035_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_036_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_036_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_036_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_036_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_037_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_037_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_037_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_037_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_038_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_038_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_038_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_038_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_039_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_039_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_039_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_039_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_040_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_040_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_040_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_040_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_041_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_041_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_041_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_041_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_042_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_042_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_042_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_042_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_043_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_043_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_043_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_043_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_044_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_044_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_044_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_044_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_045_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_045_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_045_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_045_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_046_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_046_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_046_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_046_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_047_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_047_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_047_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_047_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_048_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_048_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_048_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_048_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_049_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_049_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_049_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_049_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_050_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_050_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_050_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_050_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_051_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_051_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_051_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_052_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_052_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_052_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_053_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_053_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_053_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_054_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_054_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_054_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_055_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_055_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_055_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_056_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_056_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_056_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_056_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_057_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_057_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_057_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_058_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_058_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_058_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_rebuild__breathy_alto_50s_f_fantasy__rebuilt.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_rebuild__breathy_alto_50s_f_fantasy__shipped.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_rebuild__crisp_mezzo_30s_f__rebuilt.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_rebuild__crisp_mezzo_30s_f__shipped.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_rebuild__husky_baritone_20s_m_supernatural__rebuilt.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_rebuild__husky_baritone_20s_m_supernatural__shipped.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_rebuild__velvety_mezzo_30s_f_gothic__rebuilt.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_rebuild__velvety_mezzo_30s_f_gothic__shipped.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_rebuild__warm_baritone_40s_m_1__rebuilt.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_rebuild__warm_baritone_40s_m_1__shipped.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `time_skip_traits.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `time_skip_traits_v2.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `time_skip_traits_v3.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `time_split__warm_baritone_30s_m_1_generate.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `tone_spread_sensitivity.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `training_composition.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `training_determinism.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `trivial_baselines.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `tts_batch_quality__tnr0-a6000-20260929.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tts_batch_quality_control__tnr0-a6000-20260929.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `tts_boundary_audit.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `tts_output_validation_adapter_seed20260925.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `tts_output_validation_control_seed20260925.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `tuned_disagreement.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `two_stage_attribution.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `two_stage_diagnostic.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `two_stage_diagnostic2.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `two_stage_selection_gap.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `two_stage_selection_gap_w3200.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `unseen_gate__breathy_baritone_40s_m_military_2__clean.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `unseen_gate__breathy_baritone_40s_m_military_2__shipped.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `unseen_gate__breathy_tenor_50s_m_fantasy__clean.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `unseen_gate__breathy_tenor_50s_m_fantasy__shipped.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `unseen_gate__husky_baritone_40s_m_scifi__clean.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `unseen_gate__husky_baritone_40s_m_scifi__shipped.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `unseen_gate__husky_tenor_30s_m__clean.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `unseen_gate__husky_tenor_30s_m__shipped.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `unseen_gate__husky_tenor_30s_m_literary__clean.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `unseen_gate__husky_tenor_30s_m_literary__shipped.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `unseen_gate__silky_baritone_40s_m_scifi__clean.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `unseen_gate__silky_baritone_40s_m_scifi__shipped.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `validation_baseline.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `validation_manifest.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `validation_smoke.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `voice_adapter_health.json` | SKIPPED: 'rows' is not a list of scored arms |
| `voice_blending.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `voice_data_saturation.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `voice_data_saturation_seeded.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `voice_drift_2000__husky_tenor_30s_m_literary.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `voice_drift_2000__warm_baritone_40s_m_2.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `voice_drift_2000__warm_mezzo_30s_f_fantasy_2.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `voice_drift__husky_baritone_20s_m_anime.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `voice_drift__husky_tenor_30s_m_literary.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `voice_drift__warm_mezzo_30s_f_fantasy_2.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `voice_val_contamination_audit_20260928.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `weak_supervision.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `wider_tts_NARRATOR.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `wider_tts__test_voice.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `wider_tts_pilot_lora.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `wp2021_coverage.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
