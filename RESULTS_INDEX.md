# Results index

Generated 2026-12-12 from `ab_test_runtime/experiments/` — 1820 artifacts, 3123 arms.

Regenerate with `python3 collect_results.py`. Machine-readable copy in `results_index.csv`.

`resolution_tier` says how confidently an artifact's origin is known: `provenance` records the script and its arguments and can be re-run exactly (`replayable=yes`); `git+naming` means the producing script and the commit that added the file are known but the arguments are not, so it can be read but not reproduced; `none` is neither. 999 of 4414 rows are replayable.

`cited_by_goal` is populated on 340 rows of 4414. It lists goals that cite an artifact by filename. An empty value means no filename citation was found for that artifact.

`evidence_status` comes from the committed audit snapshots. `supported_structure` validates provenance shape only; `supported_measurement` is the strongest attribution classification. `not_audited` is explicit and must not be treated as support.

`dirty=True` means tracked files were modified when the artifact was written: the numbers are inspectable but the run is not reproducible from its recorded commit.

**`closed-oracle` arms are invalidated.** Their candidate sets were built from the pre-gold labels, so the arm was shown shortlists derived from answers that have since changed. `valid=ok` on those rows means internally consistent, NOT trustworthy — do not read them as results.

**`qwen35_35b_a3b_bf16_speaker_longcontext_tophalf_5epoch` is invalidated.** Its tuned arm returned an empty prediction on 266 of 383 rows (69%), against 3-10% for every sibling run in the same batch. The 25.6% it reports measures a generation failure, not attribution accuracy — see its `.INVALID.json` sidecar. Do not read it as a result.

`closed_set.json` and `two_by_two.json` predate the environment contract and captured no `context_length` or `parallel`, which cannot be reconstructed. Their rows and summaries were recomputed and are internally consistent, but the runs are not comparable to artifacts that record an environment: inspectable, not citable.


## batch_alignment

| book | model | env | backend | ctx | arm | n | acc | evidence | valid | dirty | elapsed |
|---|---|---|---|---:|---|---:|---:|---|---|---|---:|
| local_series_0103 | qwen3-14b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda | 32768 | aligned | 385 | 70.9% | exploratory | ok | False | 1295.5s |
| local_series_0103 | qwen3-14b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda | 32768 | fixed | 385 | 71.4% | exploratory | ok | False | 1295.5s |

## batch_contiguity

| book | model | env | backend | ctx | arm | n | acc | evidence | valid | dirty | elapsed |
|---|---|---|---|---:|---|---:|---:|---|---|---|---:|
| local_series_0103 | qwen3-14b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda | 32768 | contiguous | 385 | 74.5% | exploratory | ok | False | 5518.1s |
| local_series_0103 | qwen3-14b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda | 32768 | scattered | 385 | 57.9% | exploratory | ok | False | 5518.1s |
| local_tag_04 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | contiguous | 92 | 75.0% | exploratory | ok | False | 10801.7s |
| local_tag_04 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | scattered | 92 | 67.4% | exploratory | ok | False | 10801.7s |
| local_series_0016 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | contiguous | 133 | 68.4% | exploratory | ok | False | 15992.9s |
| local_series_0016 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | scattered | 133 | 31.6% | exploratory | ok | False | 15992.9s |
| local_series_053 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | contiguous | 162 | 53.7% | exploratory | ok | False | 19624.4s |
| local_series_053 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | scattered | 162 | 35.2% | exploratory | ok | False | 19624.4s |

## batch_size

| book | model | env | backend | ctx | arm | n | acc | evidence | valid | dirty | elapsed |
|---|---|---|---|---:|---|---:|---:|---|---|---|---:|
| local_series_0103 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | b1 | 400 | 60.5% | exploratory | ok | False | 3853.3s |
| local_series_0103 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | b25 | 400 | 79.2% | exploratory | ok | False | 3853.3s |
| local_series_0103 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | b5 | 400 | 69.0% | exploratory | ok | False | 3853.3s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | b1 | 400 | 54.0% | exploratory | ok | False | 2298.0s |
| local_series_0103 | qwen3-14b | cloud-a6000-LM | LM Studio loopback | 16384 | b1 | 400 | 52.8% | exploratory | ok | False | 2647.3s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | b10 | 400 | 54.0% | exploratory | ok | False | 2298.0s |
| local_series_0103 | qwen3-14b | cloud-a6000-LM | LM Studio loopback | 16384 | b10 | 400 | 52.0% | exploratory | ok | False | 2647.3s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | b100 | 400 | 62.3% | exploratory | ok | True | 2990.1s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | b25 | 400 | 59.8% | exploratory | ok | True | 2990.1s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | b25 | 400 | 55.5% | exploratory | ok | False | 2298.0s |
| local_series_0103 | qwen3-14b | cloud-a6000-LM | LM Studio loopback | 16384 | b25 | 400 | 55.8% | exploratory | ok | False | 2647.3s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | b5 | 400 | 54.0% | exploratory | ok | False | 2298.0s |
| local_series_0103 | qwen3-14b | cloud-a6000-LM | LM Studio loopback | 16384 | b5 | 400 | 52.0% | exploratory | ok | False | 2647.3s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | b50 | 400 | 63.7% | exploratory | ok | True | 2990.1s |
| local_tag_04 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | b10 | 99 | 68.7% | exploratory | ok | False | 1851.3s |
| local_tag_04 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | b25 | 99 | 66.7% | exploratory | ok | False | 1851.3s |
| local_tag_04 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | b5 | 99 | 54.5% | exploratory | ok | False | 1851.3s |
| local_tag_04 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | b50 | 99 | 54.5% | exploratory | ok | False | 1851.3s |
| local_series_0016 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | b1 | 139 | 30.2% | exploratory | ok | False | 952.5s |
| local_series_0016 | qwen3-14b | cloud-a6000-LM | LM Studio loopback | 16384 | b1 | 139 | 28.8% | exploratory | ok | False | 1396.6s |
| local_series_0016 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | b10 | 139 | 46.0% | exploratory | ok | False | 952.5s |
| local_series_0016 | qwen3-14b | cloud-a6000-LM | LM Studio loopback | 16384 | b10 | 139 | 38.1% | exploratory | ok | False | 1396.6s |
| local_series_0016 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | b100 | 139 | 49.6% | exploratory | ok | True | 3425.6s |
| local_series_0016 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | b25 | 139 | 51.8% | exploratory | ok | True | 3425.6s |
| local_series_0016 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | b25 | 139 | 49.6% | exploratory | ok | False | 952.5s |
| local_series_0016 | qwen3-14b | cloud-a6000-LM | LM Studio loopback | 16384 | b25 | 139 | 46.8% | exploratory | ok | False | 1396.6s |
| local_series_0016 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | b5 | 139 | 40.3% | exploratory | ok | False | 952.5s |
| local_series_0016 | qwen3-14b | cloud-a6000-LM | LM Studio loopback | 16384 | b5 | 139 | 37.4% | exploratory | ok | False | 1396.6s |
| local_series_0016 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | b50 | 139 | 48.9% | exploratory | ok | True | 3425.6s |
| local_series_053 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | b10 | 162 | 36.4% | exploratory | ok | False | 2716.3s |
| local_series_053 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | b100 | 162 | 46.3% | exploratory | ok | True | 8526.1s |
| local_series_053 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | b100 | 162 | 46.3% | exploratory | ok | True | 8230.1s |
| local_series_053 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | b25 | 162 | 40.7% | exploratory | ok | True | 8526.1s |
| local_series_053 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | b25 | 162 | 40.7% | exploratory | ok | True | 8230.1s |
| local_series_053 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | b25 | 162 | 39.5% | exploratory | ok | False | 2716.3s |
| local_series_053 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | b5 | 162 | 26.5% | exploratory | ok | False | 2716.3s |
| local_series_053 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | b50 | 162 | 47.5% | exploratory | ok | True | 8526.1s |
| local_series_053 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | b50 | 162 | 47.5% | exploratory | ok | True | 8230.1s |
| local_series_053 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | b50 | 162 | 46.3% | exploratory | ok | False | 2716.3s |

## because_production

| book | model | env | backend | ctx | arm | n | acc | evidence | valid | dirty | elapsed |
|---|---|---|---|---:|---|---:|---:|---|---|---|---:|
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 16384 | baseline | 400 | 55.5% | exploratory | ok | False | 4766.2s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 16384 | thinking | 400 | 63.7% | exploratory | ok | False | 4766.2s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 16384 | baseline | 139 | 49.6% | exploratory | ok | False | 2668.6s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 16384 | baseline | 139 | 49.6% | exploratory | ok | True | 4564.3s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 16384 | because | 139 | 42.4% | exploratory | ok | True | 4564.3s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 16384 | scaffold_thinking | 139 | 43.2% | exploratory | ok | True | 4564.3s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 16384 | thinking | 139 | 52.5% | exploratory | ok | False | 2668.6s |

## booknlp_baseline

| book | model | env | backend | ctx | arm | n | acc | evidence | valid | dirty | elapsed |
|---|---|---|---|---:|---|---:|---:|---|---|---|---:|
| ? | booknlp-big | local-lmstudio | lmstudio |  | booknlp | 1226 | 54.2% | exploratory | None | None | s |

## candidate_id

| book | model | env | backend | ctx | arm | n | acc | evidence | valid | dirty | elapsed |
|---|---|---|---|---:|---|---:|---:|---|---|---|---:|
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 16384 | id | 147 | 35.4% | historical_only | ok | False | 68.3s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 16384 | name | 147 | 49.0% | historical_only | ok | False | 68.3s |

## cascade

| book | model | env | backend | ctx | arm | n | acc | evidence | valid | dirty | elapsed |
|---|---|---|---|---:|---|---:|---:|---|---|---|---:|
| local_series_0103 | qwen3-14b + llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | cascade | 396 | 73.7% | exploratory | ok | False | 0.1s |
| local_series_0103 | qwen3-14b + llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | cascade | 400 | 77.8% | exploratory | ok | False | 0.1s |
| local_series_0103 | qwen3-14b + llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda | 16384 | cascade | 396 | 84.6% | exploratory | ok | False | 0.2s |
| local_series_0103 | qwen3-14b + llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | cheap-w1 | 396 | 57.3% | exploratory | ok | False | 0.1s |
| local_series_0103 | qwen3-14b + llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | cheap-w1 | 400 | 55.8% | exploratory | ok | False | 0.1s |
| local_series_0103 | qwen3-14b + llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda | 16384 | cheap-w1 | 396 | 82.3% | exploratory | ok | False | 0.2s |
| local_tag_04 | gemma-3-27b | cloud-a6000-LM | LM Studio loopback | 16384 | cascade | 99 | 65.7% | exploratory | ok | False | 0.1s |
| local_tag_04 | gemma-3-27b | cloud-a6000-LM | LM Studio loopback | 16384 | cheap-w1 | 99 | 62.6% | exploratory | ok | False | 0.1s |
| local_tag_04 | qwen3-14b + llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | cascade | 99 | 69.7% | exploratory | ok | False | 0.1s |
| local_tag_04 | qwen3-14b + llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | cascade | 99 | 73.7% | exploratory | ok | False | 0.1s |
| local_tag_04 | qwen3-14b + llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda | 16384 | cascade | 99 | 63.6% | exploratory | ok | False | 0.1s |
| local_tag_04 | qwen3-14b + llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | cheap-w1 | 99 | 62.6% | exploratory | ok | False | 0.1s |
| local_tag_04 | qwen3-14b + llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | cheap-w1 | 99 | 62.6% | exploratory | ok | False | 0.1s |
| local_tag_04 | qwen3-14b + llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda | 16384 | cheap-w1 | 99 | 57.6% | exploratory | ok | False | 0.1s |
| local_series_0016 | qwen3-14b + llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | cascade | 136 | 64.0% | exploratory | ok | False | 0.1s |
| local_series_0016 | qwen3-14b + llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | cascade | 139 | 64.0% | exploratory | ok | False | 0.1s |
| local_series_0016 | qwen3-14b + llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda | 16384 | cascade | 136 | 61.8% | exploratory | ok | False | 0.1s |
| local_series_0016 | qwen3-14b + llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | cheap-w1 | 136 | 50.0% | exploratory | ok | False | 0.1s |
| local_series_0016 | qwen3-14b + llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | cheap-w1 | 139 | 47.5% | exploratory | ok | False | 0.1s |
| local_series_0016 | qwen3-14b + llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda | 16384 | cheap-w1 | 136 | 55.1% | exploratory | ok | False | 0.1s |
| local_series_0016 | qwen3-32b | cloud-a6000-LM | LM Studio loopback | 16384 | cascade | 139 | 45.3% | exploratory | ok | False | 0.1s |
| local_series_0016 | qwen3-32b | cloud-a6000-LM | LM Studio loopback | 16384 | cheap-w1 | 139 | 47.5% | exploratory | ok | False | 0.1s |
| local_series_053 | gemma-3-27b | cloud-a6000-LM | LM Studio loopback | 16384 | cascade | 162 | 46.3% | exploratory | ok | False | 0.1s |
| local_series_053 | gemma-3-27b | cloud-a6000-LM | LM Studio loopback | 16384 | cheap-w1 | 162 | 42.6% | exploratory | ok | False | 0.1s |
| local_series_053 | qwen3-14b + llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | cascade | 162 | 54.9% | exploratory | ok | False | 0.1s |
| local_series_053 | qwen3-14b + llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | cascade | 162 | 56.2% | exploratory | ok | False | 0.1s |
| local_series_053 | qwen3-14b + llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda | 16384 | cascade | 162 | 59.9% | exploratory | ok | False | 0.1s |
| local_series_053 | qwen3-14b + llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | cheap-w1 | 162 | 40.1% | exploratory | ok | False | 0.1s |
| local_series_053 | qwen3-14b + llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | cheap-w1 | 162 | 42.0% | exploratory | ok | False | 0.1s |
| local_series_053 | qwen3-14b + llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda | 16384 | cheap-w1 | 162 | 54.3% | exploratory | ok | False | 0.1s |

## closed_set

| book | model | env | backend | ctx | arm | n | acc | evidence | valid | dirty | elapsed |
|---|---|---|---|---:|---|---:|---:|---|---|---|---:|
| local_series_0103 | gemma-4-e4b-uncensored-hau | local-lmstudio | lmstudio | 32768 | closed-6 | 400 | 59.8% | historical_only | ok | False | 198.1s |
| local_series_0103 | gemma-4-e4b-uncensored-hau | local-lmstudio | lmstudio | 32768 | closed-oracle | 400 | 65.5% | historical_only | ok | False | 198.1s |
| local_series_0103 | gemma-4-e4b-uncensored-hau | local-lmstudio | lmstudio | 32768 | open | 400 | 57.2% | historical_only | ok | False | 198.1s |
| local_series_0103 | gemma-3-27b | cloud-a6000-lmstudio | lmstudio | 16384 | closed-6 | 400 | 62.3% | historical_only | ok | False | 1206.5s |
| local_series_0103 | gemma-3-27b | cloud-a6000-lmstudio | lmstudio | 16384 | closed-oracle | 400 | 70.5% | historical_only | ok | False | 1206.5s |
| local_series_0103 | gemma-3-27b | cloud-a6000-lmstudio | lmstudio | 16384 | open | 400 | 61.5% | historical_only | ok | False | 1206.5s |
| local_series_0103 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda b10 | 8192 | closed-6 | 400 | 76.5% | exploratory | ok | False | 1489.6s |
| local_series_0103 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda b10 | 8192 | closed-oracle | 400 | 83.0% | exploratory | ok | False | 1489.6s |
| local_series_0103 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda b10 | 8192 | open | 400 | 75.8% | exploratory | ok | False | 1489.6s |
| local_series_0103 | ministral-3-14b-instruct-2 | local-lmstudio | lmstudio | 16384 | closed-6 | 400 | 52.5% | historical_only | ok | False | 285.2s |
| local_series_0103 | ministral-3-14b-instruct-2 | local-lmstudio | lmstudio | 16384 | closed-oracle | 400 | 58.2% | historical_only | ok | False | 285.2s |
| local_series_0103 | ministral-3-14b-instruct-2 | local-lmstudio | lmstudio | 16384 | open | 400 | 51.5% | historical_only | ok | False | 285.2s |
| local_series_0103 | magistral-small | local-llamacpp-hip | llama.cpp-hip | 16384 | closed-6 | 396 | 64.4% | supported_measurement | ok | False | 470.2s |
| local_series_0103 | magistral-small | cloud-a6000-lmstudio | lmstudio | 16384 | closed-6 | 400 | 58.0% | historical_only | ok | False | 854.3s |
| local_series_0103 | magistral-small | local-llamacpp-hip | llama.cpp-hip | 16384 | closed-oracle | 396 | 77.3% | supported_measurement | ok | False | 470.2s |
| local_series_0103 | magistral-small | cloud-a6000-lmstudio | lmstudio | 16384 | closed-oracle | 400 | 70.8% | historical_only | ok | False | 854.3s |
| local_series_0103 | magistral-small | local-llamacpp-hip | llama.cpp-hip | 16384 | open | 396 | 64.1% | supported_measurement | ok | False | 470.2s |
| local_series_0103 | magistral-small | cloud-a6000-lmstudio | lmstudio | 16384 | open | 400 | 61.3% | historical_only | ok | False | 854.3s |
| local_series_0103 | qwen3-14b | cloud-a6000-lmstudio | lmstudio | 98304 | closed-6 | 400 | 60.8% | historical_only | ok | False | 915.3s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 16384 | closed-6 | 400 | 60.5% | historical_only | ok | False | 291.8s |
| local_series_0103 | qwen3-14b | cloud-a6000-lmstudio | lmstudio | 98304 | closed-6 | 400 | 60.8% | historical_only | ok | False | 915.3s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | closed-6 | 396 | 64.4% | supported_measurement | ok | False | 261.7s |
| local_series_0103 | qwen3-14b | cloud-a6000-lmstudio | lmstudio | 98304 | closed-oracle | 400 | 72.8% | historical_only | ok | False | 915.3s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 16384 | closed-oracle | 400 | 72.5% | historical_only | ok | False | 291.8s |
| local_series_0103 | qwen3-14b | cloud-a6000-lmstudio | lmstudio | 98304 | closed-oracle | 400 | 72.8% | historical_only | ok | False | 915.3s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | closed-oracle | 396 | 73.7% | supported_measurement | ok | False | 261.7s |
| local_series_0103 | qwen3-14b | cloud-a6000-lmstudio | lmstudio | 98304 | open | 400 | 61.3% | historical_only | ok | False | 915.3s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 16384 | open | 400 | 60.8% | historical_only | ok | False | 291.8s |
| local_series_0103 | qwen3-14b | cloud-a6000-lmstudio | lmstudio | 98304 | open | 400 | 61.3% | historical_only | ok | False | 915.3s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | open | 396 | 62.6% | supported_measurement | ok | False | 261.7s |
| local_series_0103 | qwen3-32b | cloud-a6000-lmstudio | lmstudio | 16384 | closed-6 | 400 | 61.5% | historical_only | ok | False | 1430.8s |
| local_series_0103 | qwen3-32b | cloud-a6000-lmstudio | lmstudio | 16384 | closed-oracle | 400 | 76.2% | historical_only | ok | False | 1430.8s |
| local_series_0103 | qwen3-32b | cloud-a6000-lmstudio | lmstudio | 16384 | open | 400 | 61.8% | historical_only | ok | False | 1430.8s |
| local_tag_04 | magistral-small | local-llamacpp-hip | llama.cpp-hip | 16384 | closed-6 | 99 | 70.7% | supported_measurement | ok | False | 97.5s |
| local_tag_04 | magistral-small | local-llamacpp-hip | llama.cpp-hip | 16384 | closed-oracle | 99 | 78.8% | supported_measurement | ok | False | 97.5s |
| local_tag_04 | magistral-small | local-llamacpp-hip | llama.cpp-hip | 16384 | open | 99 | 65.7% | supported_measurement | ok | False | 97.5s |
| local_tag_04 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | closed-6 | 99 | 60.6% | supported_measurement | ok | False | 62.6s |
| local_tag_04 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | closed-oracle | 99 | 72.7% | supported_measurement | ok | False | 62.6s |
| local_tag_04 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | open | 99 | 66.7% | supported_measurement | ok | False | 62.6s |
| local_series_0016 | gemma-4-e4b-uncensored-hau | local-lmstudio | lmstudio | 32768 | closed-6 | 147 | 38.8% | exploratory | ok | False | 81.9s |
| local_series_0016 | gemma-4-e4b-uncensored-hau | local-lmstudio | lmstudio | 32768 | closed-oracle | 147 | 49.7% | exploratory | ok | False | 81.9s |
| local_series_0016 | gemma-4-e4b-uncensored-hau | local-lmstudio | lmstudio | 32768 | open | 147 | 39.5% | exploratory | ok | False | 81.9s |
| local_series_0016 | gemma-3-27b | cloud-a6000-lmstudio | lmstudio | 16384 | closed-6 | 139 | 44.6% | historical_only | ok | False | 421.3s |
| local_series_0016 | gemma-3-27b | cloud-a6000-lmstudio | lmstudio | 16384 | closed-oracle | 139 | 59.0% | historical_only | ok | False | 421.3s |
| local_series_0016 | gemma-3-27b | cloud-a6000-lmstudio | lmstudio | 16384 | open | 139 | 55.4% | historical_only | ok | False | 421.3s |
| local_series_0016 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda b10 | 8192 | closed-6 | 139 | 60.4% | exploratory | ok | False | 445.8s |
| local_series_0016 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda b10 | 8192 | closed-oracle | 139 | 74.8% | exploratory | ok | False | 445.8s |
| local_series_0016 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda b10 | 8192 | open | 139 | 59.7% | exploratory | ok | False | 445.8s |
| local_series_0016 | phi-4 | local-lmstudio | lmstudio | 16384 | closed-6 | 147 | 32.7% | exploratory | ok | False | 112.6s |
| local_series_0016 | phi-4 | local-lmstudio | lmstudio | 16384 | closed-oracle | 147 | 59.2% | exploratory | ok | False | 112.6s |
| local_series_0016 | phi-4 | local-lmstudio | lmstudio | 16384 | open | 147 | 45.6% | exploratory | ok | False | 112.6s |
| local_series_0016 | ministral-3-14b-instruct-2 | local-lmstudio | lmstudio | 16384 | closed-6 | 147 | 41.5% | exploratory | ok | False | 64.0s |
| local_series_0016 | ministral-3-14b-instruct-2 | local-lmstudio | lmstudio | 16384 | closed-oracle | 147 | 61.2% | exploratory | ok | False | 64.0s |
| local_series_0016 | ministral-3-14b-instruct-2 | local-lmstudio | lmstudio | 16384 | open | 147 | 47.6% | exploratory | ok | False | 64.0s |
| local_series_0016 | ministral-3-14b-instruct-2 | local-lmstudio | lmstudio | 16384 | closed-6 | 147 | 40.8% | exploratory | ok | False | 84.9s |
| local_series_0016 | ministral-3-14b-instruct-2 | local-lmstudio | lmstudio | 16384 | closed-oracle | 147 | 59.2% | exploratory | ok | False | 84.9s |
| local_series_0016 | ministral-3-14b-instruct-2 | local-lmstudio | lmstudio | 16384 | open | 147 | 46.9% | exploratory | ok | False | 84.9s |
| local_series_0016 | magistral-small | local-llamacpp-hip | llama.cpp-hip b101 | 8192 | closed-6 | 139 | 45.3% | historical_only | ok | False | 100.5s |
| local_series_0016 | magistral-small | cloud-a6000-lmstudio | lmstudio | 16384 | closed-6 | 139 | 45.3% | historical_only | ok | False | 254.3s |
| local_series_0016 | magistral-small | local-llamacpp-hip | llama.cpp-hip b101 | 8192 | closed-oracle | 139 | 57.6% | historical_only | ok | False | 100.5s |
| local_series_0016 | magistral-small | cloud-a6000-lmstudio | lmstudio | 16384 | closed-oracle | 139 | 56.8% | historical_only | ok | False | 254.3s |
| local_series_0016 | magistral-small | local-llamacpp-hip | llama.cpp-hip b101 | 8192 | open | 139 | 53.2% | historical_only | ok | False | 100.5s |
| local_series_0016 | magistral-small | cloud-a6000-lmstudio | lmstudio | 16384 | open | 139 | 52.5% | historical_only | ok | False | 254.3s |
| local_series_0016 | qwen3-14b | cloud-a6000-lmstudio | lmstudio | 98304 | closed-6 | 139 | 38.8% | historical_only | ok | False | 317.6s |
| local_series_0016 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | closed-6 | 136 | 40.4% | supported_measurement | ok | False | 65.2s |
| local_series_0016 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip b101 | 16384 | closed-6 | 139 | 38.8% | historical_only | ok | False | 81.7s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 16384 | closed-6 | 139 | 39.6% | historical_only | ok | False | 90.6s |
| local_series_0016 | qwen3-14b | local-llamacpp-vulkan | llama.cpp-vulkan b | 16384 | closed-6 | 139 | 39.6% | historical_only | ok | False | 87.6s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 16384 | closed-6 | 147 | 36.7% | exploratory | ok | False | 92.7s |
| local_series_0016 | qwen3-14b | cloud-a6000-lmstudio | lmstudio | 98304 | closed-oracle | 139 | 66.9% | historical_only | ok | False | 317.6s |
| local_series_0016 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | closed-oracle | 136 | 66.2% | supported_measurement | ok | False | 65.2s |
| local_series_0016 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip b101 | 16384 | closed-oracle | 139 | 66.9% | historical_only | ok | False | 81.7s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 16384 | closed-oracle | 139 | 66.2% | historical_only | ok | False | 90.6s |
| local_series_0016 | qwen3-14b | local-llamacpp-vulkan | llama.cpp-vulkan b | 16384 | closed-oracle | 139 | 66.9% | historical_only | ok | False | 87.6s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 16384 | closed-oracle | 147 | 66.0% | exploratory | ok | False | 92.7s |
| local_series_0016 | qwen3-14b | cloud-a6000-lmstudio | lmstudio | 98304 | open | 139 | 50.4% | historical_only | ok | False | 317.6s |
| local_series_0016 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | open | 136 | 52.9% | supported_measurement | ok | False | 65.2s |
| local_series_0016 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip b101 | 16384 | open | 139 | 48.2% | historical_only | ok | False | 81.7s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 16384 | open | 139 | 49.6% | historical_only | ok | False | 90.6s |
| local_series_0016 | qwen3-14b | local-llamacpp-vulkan | llama.cpp-vulkan b | 16384 | open | 139 | 49.6% | historical_only | ok | False | 87.6s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 16384 | open | 147 | 48.3% | exploratory | ok | False | 92.7s |
| local_series_0016 | qwen3-32b | cloud-a6000-lmstudio | lmstudio | 16384 | closed-6 | 139 | 46.8% | historical_only | ok | False | 496.9s |
| local_series_0016 | qwen3-32b | cloud-a6000-lmstudio | lmstudio | 16384 | closed-oracle | 139 | 64.0% | historical_only | ok | False | 496.9s |
| local_series_0016 | qwen3-32b | cloud-a6000-lmstudio | lmstudio | 16384 | open | 139 | 52.5% | historical_only | ok | False | 496.9s |
| local_series_0016 | qwen3.5-9b-uncensored-hauh | local-lmstudio | lmstudio |  | closed-6 | 147 | 34.7% | exploratory | ['no LM Studio load state recorded', 'en | True | 138.3s |
| local_series_0016 | qwen3.5-9b-uncensored-hauh | local-lmstudio | lmstudio | 32768 | closed-6 | 147 | 34.7% | exploratory | ok | False | 150.0s |
| local_series_0016 | qwen3.5-9b-uncensored-hauh | local-lmstudio | lmstudio |  | closed-oracle | 147 | 49.0% | exploratory | ['no LM Studio load state recorded', 'en | True | 138.3s |
| local_series_0016 | qwen3.5-9b-uncensored-hauh | local-lmstudio | lmstudio | 32768 | closed-oracle | 147 | 49.0% | exploratory | ok | False | 150.0s |
| local_series_0016 | qwen3.5-9b-uncensored-hauh | local-lmstudio | lmstudio |  | open | 147 | 35.4% | exploratory | ['no LM Studio load state recorded', 'en | True | 138.3s |
| local_series_0016 | qwen3.5-9b-uncensored-hauh | local-lmstudio | lmstudio | 32768 | open | 147 | 35.4% | exploratory | ok | False | 150.0s |
| local_series_053 | magistral-small | local-llamacpp-hip | llama.cpp-hip | 16384 | closed-6 | 162 | 41.4% | supported_measurement | ok | False | 165.9s |
| local_series_053 | magistral-small | local-llamacpp-hip | llama.cpp-hip | 16384 | closed-oracle | 162 | 57.4% | supported_measurement | ok | False | 165.9s |
| local_series_053 | magistral-small | local-llamacpp-hip | llama.cpp-hip | 16384 | open | 162 | 46.9% | supported_measurement | ok | False | 165.9s |
| local_series_053 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | closed-6 | 162 | 42.6% | supported_measurement | ok | False | 110.4s |
| local_series_053 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | closed-oracle | 162 | 51.9% | supported_measurement | ok | False | 110.4s |
| local_series_053 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | open | 162 | 47.5% | supported_measurement | ok | False | 110.4s |

## committed_history

| book | model | env | backend | ctx | arm | n | acc | evidence | valid | dirty | elapsed |
|---|---|---|---|---:|---|---:|---:|---|---|---|---:|
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip b101 | 16384 | none | 400 | 63.5% | historical_only | ok | False | 337.5s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip b101 | 16384 | oracle | 400 | 63.5% | historical_only | ok | False | 337.5s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip b101 | 16384 | predicted | 400 | 62.3% | historical_only | ok | False | 337.5s |
| local_tag_04 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | none | 99 | 63.6% | supported_measurement | ok | False | 80.8s |
| local_tag_04 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | oracle | 99 | 60.6% | supported_measurement | ok | False | 80.8s |
| local_tag_04 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | predicted | 99 | 63.6% | supported_measurement | ok | False | 80.8s |
| local_series_0016 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | none | 136 | 50.7% | supported_measurement | ok | False | 77.8s |
| local_series_0016 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | oracle | 136 | 54.4% | supported_measurement | ok | False | 77.8s |
| local_series_0016 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | predicted | 136 | 47.8% | supported_measurement | ok | False | 77.8s |
| local_series_053 | qwen3-14b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda | 32768 | gated | 162 | 48.8% | exploratory | ok | False | 417.6s |
| local_series_053 | qwen3-14b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda | 32768 | gated | 162 | 48.8% | exploratory | ok | False | 579.9s |
| local_series_053 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | none | 162 | 50.0% | supported_measurement | ok | False | 116.4s |
| local_series_053 | qwen3-14b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda | 32768 | none | 162 | 50.0% | exploratory | ok | False | 417.6s |
| local_series_053 | qwen3-14b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda | 32768 | none | 162 | 50.0% | exploratory | ok | False | 579.9s |
| local_series_053 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | oracle | 162 | 59.3% | supported_measurement | ok | False | 116.4s |
| local_series_053 | qwen3-14b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda | 32768 | oracle | 162 | 59.3% | exploratory | ok | False | 417.6s |
| local_series_053 | qwen3-14b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda | 32768 | oracle | 162 | 59.3% | exploratory | ok | False | 579.9s |
| local_series_053 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | predicted | 162 | 46.9% | supported_measurement | ok | False | 116.4s |
| local_series_053 | qwen3-14b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda | 32768 | predicted | 162 | 48.1% | exploratory | ok | False | 417.6s |
| local_series_053 | qwen3-14b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda | 32768 | predicted | 162 | 48.1% | exploratory | ok | False | 579.9s |

## context_width

| book | model | env | backend | ctx | arm | n | acc | evidence | valid | dirty | elapsed |
|---|---|---|---|---:|---|---:|---:|---|---|---|---:|
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip b101 | 16384 | w1 | 400 | 55.8% | historical_only | ok | False | 1003.4s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip b101 | 16384 | w15 | 400 | 61.5% | historical_only | ok | False | 1003.4s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip b101 | 16384 | w4 | 400 | 62.0% | historical_only | ok | False | 1003.4s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip b101 | 16384 | w40 | 400 | 60.5% | historical_only | ok | False | 1003.4s |
| local_tag_04 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | w1 | 99 | 48.5% | supported_measurement | ok | False | 146.2s |
| local_tag_04 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | w15 | 99 | 63.6% | supported_measurement | ok | False | 146.2s |
| local_tag_04 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | w4 | 99 | 65.7% | supported_measurement | ok | False | 146.2s |
| local_series_0016 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | w1 | 136 | 38.2% | supported_measurement | ok | False | 140.1s |
| local_series_0016 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | w15 | 136 | 45.6% | supported_measurement | ok | False | 140.1s |
| local_series_0016 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | w4 | 136 | 55.9% | supported_measurement | ok | False | 140.1s |
| local_series_053 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | w1 | 162 | 41.4% | supported_measurement | ok | False | 238.7s |
| local_series_053 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | w15 | 162 | 46.3% | supported_measurement | ok | False | 238.7s |
| local_series_053 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | w4 | 162 | 46.9% | supported_measurement | ok | False | 238.7s |

## context_width_production

| book | model | env | backend | ctx | arm | n | acc | evidence | valid | dirty | elapsed |
|---|---|---|---|---:|---|---:|---:|---|---|---|---:|
| local_series_0103 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | w1 | 400 | 79.2% | exploratory | ok | False | 4704.6s |
| local_series_0103 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | w4 | 400 | 76.8% | exploratory | ok | False | 4704.6s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | w1 | 400 | 59.8% | exploratory | ok | False | 1914.8s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | w1 | 400 | 58.0% | exploratory | ok | False | 1897.4s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | w1 | 400 | 58.0% | exploratory | ok | False | 1882.6s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 16384 | w1 | 400 | 57.0% | exploratory | ok | False | 1426.2s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | w4 | 400 | 69.8% | exploratory | ok | False | 1914.8s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | w4 | 400 | 69.8% | exploratory | ok | False | 1897.4s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | w4 | 400 | 69.8% | exploratory | ok | False | 1882.6s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 16384 | w4 | 400 | 67.5% | exploratory | ok | False | 1426.2s |
| local_tag_04 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | w1 | 99 | 70.7% | exploratory | ok | False | 4411.0s |
| local_tag_04 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | w4 | 99 | 72.7% | exploratory | ok | False | 4411.0s |
| local_tag_04 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | w1 | 99 | 65.7% | exploratory | ok | False | 1317.4s |
| local_tag_04 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | w4 | 99 | 68.7% | exploratory | ok | False | 1317.4s |
| local_series_0016 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | w1 | 139 | 66.9% | exploratory | ok | False | 2904.1s |
| local_series_0016 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | w4 | 139 | 59.0% | exploratory | ok | False | 2904.1s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 16384 | w1 | 139 | 49.6% | exploratory | ok | False | 826.8s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 16384 | w4 | 139 | 44.6% | exploratory | ok | False | 826.8s |
| local_series_053 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | w1 | 162 | 59.3% | exploratory | ok | False | 5596.8s |
| local_series_053 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | w4 | 162 | 62.3% | exploratory | ok | False | 5596.8s |
| local_series_053 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | w1 | 162 | 40.1% | exploratory | ok | False | 2955.3s |
| local_series_053 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | w4 | 162 | 40.1% | exploratory | ok | False | 2955.3s |

## distill_eval

| book | model | env | backend | ctx | arm | n | acc | evidence | valid | dirty | elapsed |
|---|---|---|---|---:|---|---:|---:|---|---|---|---:|
| local_series_0103 | Qwen3.8-27B | local-lmstudio | lmstudio | 32768 | base | 100 | 90.0% | historical_only | ok | False | 125385.4s |
| local_series_0103 | Qwen3.8-27B | local-lmstudio | lmstudio | 32768 | tuned | 100 | 90.0% | historical_only | ok | False | 125385.4s |
| local_series_0103 | Qwen3-14B | local-lmstudio | lmstudio | 32768 | base | 385 | 68.8% | exploratory | ok | False | 40304.5s |
| local_series_0103 | Qwen3-14B | local-lmstudio | lmstudio | 32768 | base | 385 | 68.8% | exploratory | ok | False | 40991.3s |
| local_series_0103 | Qwen3-14B | local-lmstudio | lmstudio | 32768 | base | 385 | 68.8% | exploratory | ok | False | 23636.2s |
| local_series_0103 | Qwen3-14B | local-lmstudio | lmstudio | 32768 | base | 385 | 68.8% | exploratory | ok | False | 50138.1s |
| local_series_0103 | Qwen3-14B | local-lmstudio | lmstudio | 32768 | tuned | 385 | 84.4% | exploratory | ok | False | 40304.5s |
| local_series_0103 | Qwen3-14B | local-lmstudio | lmstudio | 32768 | tuned | 385 | 78.7% | exploratory | ok | False | 40991.3s |
| local_series_0103 | Qwen3-14B | local-lmstudio | lmstudio | 32768 | tuned | 385 | 68.3% | exploratory | ok | False | 23636.2s |
| local_series_0103 | Qwen3-14B | local-lmstudio | lmstudio | 32768 | tuned | 385 | 78.4% | exploratory | ok | False | 50138.1s |
| local_tag_04 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | base | 88 | 61.4% | exploratory | ok | False | 6678.2s |
| local_tag_04 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | base | 88 | 61.4% | exploratory | ok | False | 6705.1s |
| local_tag_04 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | base | 88 | 61.4% | exploratory | ok | False | 6666.3s |
| local_tag_04 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | base | 88 | 62.5% | exploratory | ok | False | 6539.6s |
| local_tag_04 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | base | 88 | 60.2% | exploratory | ok | False | 4222.4s |
| local_tag_04 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | base | 88 | 61.4% | exploratory | ok | False | 4123.4s |
| local_tag_04 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | base | 88 | 62.5% | exploratory | ok | False | 4339.3s |
| local_tag_04 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | base | 88 | 61.4% | exploratory | ok | False | 4217.4s |
| local_tag_04 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | base | 88 | 60.2% | exploratory | ok | False | 6468.8s |
| local_tag_04 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | base | 88 | 62.5% | exploratory | ok | False | 6254.9s |
| local_tag_04 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | base | 88 | 61.4% | exploratory | ok | False | 6444.9s |
| local_tag_04 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | base | 88 | 61.4% | exploratory | ok | False | 12633.8s |
| local_tag_04 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | base | 88 | 61.4% | exploratory | ok | False | 12249.7s |
| local_tag_04 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | base | 88 | 61.4% | exploratory | ok | False | 12328.6s |
| local_tag_04 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | base | 88 | 61.4% | exploratory | ok | False | 12852.6s |
| local_tag_04 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | base | 88 | 61.4% | exploratory | ok | False | 12125.9s |
| local_tag_04 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | base | 88 | 61.4% | exploratory | ok | False | 11630.4s |
| local_tag_04 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | base | 88 | 61.4% | exploratory | ok | False | 12965.7s |
| local_tag_04 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | tuned | 88 | 70.5% | exploratory | ok | False | 6678.2s |
| local_tag_04 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | tuned | 88 | 67.0% | exploratory | ok | False | 6705.1s |
| local_tag_04 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | tuned | 88 | 68.2% | exploratory | ok | False | 6666.3s |
| local_tag_04 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | tuned | 88 | 71.6% | exploratory | ok | False | 6539.6s |
| local_tag_04 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | tuned | 88 | 75.0% | exploratory | ok | False | 4222.4s |
| local_tag_04 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | tuned | 88 | 76.1% | exploratory | ok | False | 4123.4s |
| local_tag_04 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | tuned | 88 | 75.0% | exploratory | ok | False | 4339.3s |
| local_tag_04 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | tuned | 88 | 73.9% | exploratory | ok | False | 4217.4s |
| local_tag_04 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | tuned | 88 | 68.2% | exploratory | ok | False | 6468.8s |
| local_tag_04 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | tuned | 88 | 77.3% | exploratory | ok | False | 6254.9s |
| local_tag_04 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | tuned | 88 | 63.6% | exploratory | ok | False | 6444.9s |
| local_tag_04 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | tuned | 88 | 69.3% | exploratory | ok | False | 12633.8s |
| local_tag_04 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | tuned | 88 | 70.5% | exploratory | ok | False | 12249.7s |
| local_tag_04 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | tuned | 88 | 68.2% | exploratory | ok | False | 12328.6s |
| local_tag_04 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | tuned | 88 | 69.3% | exploratory | ok | False | 12852.6s |
| local_tag_04 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | tuned | 88 | 73.9% | exploratory | ok | False | 12125.9s |
| local_tag_04 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | tuned | 88 | 72.7% | exploratory | ok | False | 11630.4s |
| local_tag_04 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | tuned | 88 | 67.0% | exploratory | ok | False | 12965.7s |
| local_tag_04 | Qwen3.5-27B | local-lmstudio | lmstudio | 32768 | base | 88 | 78.4% | exploratory | ok | False | 41016.0s |
| local_tag_04 | Qwen3.5-27B | local-lmstudio | lmstudio | 32768 | base | 10 | 90.0% | exploratory | ok | False | 3116.6s |
| local_tag_04 | Qwen3.5-27B | local-lmstudio | lmstudio | 32768 | base | 88 | 78.4% | exploratory | ok | False | 46972.6s |
| local_tag_04 | Qwen3.5-27B | local-lmstudio | lmstudio | 32768 | base | 88 | 78.4% | exploratory | ok | False | 42125.5s |
| local_tag_04 | Qwen3.5-27B | local-lmstudio | lmstudio | 32768 | base | 88 | 78.4% | exploratory | ok | False | 44817.8s |
| local_tag_04 | Qwen3.5-27B | local-lmstudio | lmstudio | 32768 | base | 88 | 78.4% | exploratory | ok | False | 43536.4s |
| local_tag_04 | Qwen3.5-27B | local-lmstudio | lmstudio | 32768 | tuned | 88 | 76.1% | exploratory | ok | False | 41016.0s |
| local_tag_04 | Qwen3.5-27B | local-lmstudio | lmstudio | 32768 | tuned | 10 | 80.0% | exploratory | ok | False | 3116.6s |
| local_tag_04 | Qwen3.5-27B | local-lmstudio | lmstudio | 32768 | tuned | 88 | 78.4% | exploratory | ok | False | 46972.6s |
| local_tag_04 | Qwen3.5-27B | local-lmstudio | lmstudio | 32768 | tuned | 88 | 76.1% | exploratory | ok | False | 42125.5s |
| local_tag_04 | Qwen3.5-27B | local-lmstudio | lmstudio | 32768 | tuned | 88 | 77.3% | exploratory | ok | False | 44817.8s |
| local_tag_04 | Qwen3.5-27B | local-lmstudio | lmstudio | 32768 | tuned | 88 | 76.1% | exploratory | ok | False | 43536.4s |
| local_tag_04 | Qwen3.5-35B-A3B | local-lmstudio | lmstudio | 32768 | base | 88 | 76.1% | exploratory | ok | False | 13576.8s |
| local_tag_04 | Qwen3.5-35B-A3B | local-lmstudio | lmstudio | 32768 | base | 88 | 76.1% | exploratory | ok | False | 13881.0s |
| local_tag_04 | Qwen3.5-35B-A3B | local-lmstudio | lmstudio | 32768 | base | 88 | 76.1% | exploratory | ok | False | 13647.9s |
| local_tag_04 | Qwen3.5-35B-A3B | local-lmstudio | lmstudio | 32768 | base | 88 | 76.1% | exploratory | ok | False | 14009.3s |
| local_tag_04 | Qwen3.5-35B-A3B | local-lmstudio | lmstudio | 32768 | base | 88 | 76.1% | exploratory | ok | False | 13804.9s |
| local_tag_04 | Qwen3.5-35B-A3B | local-lmstudio | lmstudio | 32768 | base | 88 | 76.1% | exploratory | ok | False | 27294.0s |
| local_tag_04 | Qwen3.5-35B-A3B | local-lmstudio | lmstudio | 32768 | tuned | 88 | 76.1% | exploratory | ok | False | 13576.8s |
| local_tag_04 | Qwen3.5-35B-A3B | local-lmstudio | lmstudio | 32768 | tuned | 88 | 64.8% | exploratory | ok | False | 13881.0s |
| local_tag_04 | Qwen3.5-35B-A3B | local-lmstudio | lmstudio | 32768 | tuned | 88 | 76.1% | exploratory | ok | False | 13647.9s |
| local_tag_04 | Qwen3.5-35B-A3B | local-lmstudio | lmstudio | 32768 | tuned | 88 | 71.6% | exploratory | ok | False | 14009.3s |
| local_tag_04 | Qwen3.5-35B-A3B | local-lmstudio | lmstudio | 32768 | tuned | 88 | 76.1% | exploratory | ok | False | 13804.9s |
| local_tag_04 | Qwen3.5-35B-A3B | local-lmstudio | lmstudio | 32768 | tuned | 88 | 25.0% | exploratory | ok | False | 27294.0s |
| local_tag_04 | Qwen3.5-9B | local-lmstudio | lmstudio | 32768 | base | 88 | 64.8% | supported_measurement | ok | False | 4420.8s |
| local_tag_04 | Qwen3.5-9B | local-lmstudio | lmstudio | 32768 | base | 88 | 64.8% | supported_measurement | ok | False | 4272.4s |
| local_tag_04 | Qwen3.5-9B | local-lmstudio | lmstudio | 32768 | base | 88 | 64.8% | exploratory | ok | False | 19058.8s |
| local_tag_04 | Qwen3.5-9B | local-lmstudio | lmstudio | 32768 | base | 88 | 64.8% | exploratory | ok | False | 18449.6s |
| local_tag_04 | Qwen3.5-9B | local-lmstudio | lmstudio | 32768 | base | 88 | 64.8% | exploratory | ok | False | 16187.8s |
| local_tag_04 | Qwen3.5-9B | local-lmstudio | lmstudio | 32768 | tuned | 88 | 62.5% | supported_measurement | ok | False | 4420.8s |
| local_tag_04 | Qwen3.5-9B | local-lmstudio | lmstudio | 32768 | tuned | 88 | 59.1% | supported_measurement | ok | False | 4272.4s |
| local_tag_04 | Qwen3.5-9B | local-lmstudio | lmstudio | 32768 | tuned | 88 | 60.2% | exploratory | ok | False | 19058.8s |
| local_tag_04 | Qwen3.5-9B | local-lmstudio | lmstudio | 32768 | tuned | 88 | 59.1% | exploratory | ok | False | 18449.6s |
| local_tag_04 | Qwen3.5-9B | local-lmstudio | lmstudio | 32768 | tuned | 88 | 58.0% | exploratory | ok | False | 16187.8s |
| local_tag_04 | Qwen3.8-27B | local-lmstudio | lmstudio | 32768 | base | 88 | 65.9% | historical_only | ok | False | 125385.4s |
| local_tag_04 | Qwen3.8-27B | local-lmstudio | lmstudio | 32768 | base | 88 | 72.7% | supported_measurement | ok | False | 9583.0s |
| local_tag_04 | Qwen3.8-27B | local-lmstudio | lmstudio | 32768 | base | 88 | 0.0% | exploratory | ok | False | 8840.7s |
| local_tag_04 | Qwen3.8-27B | local-lmstudio | lmstudio | 32768 | base | 88 | 72.7% | supported_measurement | ok | False | 9701.7s |
| local_tag_04 | Qwen3.8-27B | local-lmstudio | lmstudio | 32768 | base | 88 | 72.7% | supported_measurement | ok | False | 9593.6s |
| local_tag_04 | Qwen3.8-27B | local-lmstudio | lmstudio | 32768 | base | 88 | 72.7% | exploratory | ok | False | 47025.9s |
| local_tag_04 | Qwen3.8-27B | local-lmstudio | lmstudio | 32768 | base | 88 | 72.7% | exploratory | ok | False | 44789.2s |
| local_tag_04 | Qwen3.8-27B | local-lmstudio | lmstudio | 32768 | base | 88 | 72.7% | exploratory | ok | False | 46101.9s |
| local_tag_04 | Qwen3.8-27B | local-lmstudio | lmstudio | 32768 | tuned | 88 | 76.1% | historical_only | ok | False | 125385.4s |
| local_tag_04 | Qwen3.8-27B | local-lmstudio | lmstudio | 32768 | tuned | 88 | 77.3% | supported_measurement | ok | False | 9583.0s |
| local_tag_04 | Qwen3.8-27B | local-lmstudio | lmstudio | 32768 | tuned | 88 | 0.0% | exploratory | ok | False | 8840.7s |
| local_tag_04 | Qwen3.8-27B | local-lmstudio | lmstudio | 32768 | tuned | 88 | 79.5% | supported_measurement | ok | False | 9701.7s |
| local_tag_04 | Qwen3.8-27B | local-lmstudio | lmstudio | 32768 | tuned | 88 | 69.3% | supported_measurement | ok | False | 9593.6s |
| local_tag_04 | Qwen3.8-27B | local-lmstudio | lmstudio | 32768 | tuned | 88 | 77.3% | exploratory | ok | False | 47025.9s |
| local_tag_04 | Qwen3.8-27B | local-lmstudio | lmstudio | 32768 | tuned | 88 | 70.5% | exploratory | ok | False | 44789.2s |
| local_tag_04 | Qwen3.8-27B | local-lmstudio | lmstudio | 32768 | tuned | 88 | 77.3% | exploratory | ok | False | 46101.9s |
| local_tag_04 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | base | 88 | 75.0% | exploratory | ok | False | 19197.8s |
| local_tag_04 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | base | 88 | 73.9% | exploratory | ok | False | 14320.0s |
| local_tag_04 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | base | 88 | 73.9% | exploratory | ok | False | 13769.2s |
| local_tag_04 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | base | 88 | 73.9% | exploratory | ok | False | 13722.5s |
| local_tag_04 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | base | 88 | 73.9% | exploratory | ok | False | 15856.9s |
| local_tag_04 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | base | 88 | 73.9% | exploratory | ok | False | 15987.6s |
| local_tag_04 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | base | 88 | 73.9% | exploratory | ok | False | 16363.7s |
| local_tag_04 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | base | 88 | 73.9% | exploratory | ok | False | 18069.2s |
| local_tag_04 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | base | 88 | 75.0% | exploratory | ok | False | 12184.7s |
| local_tag_04 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | base | 88 | 73.9% | exploratory | ok | False | 18656.4s |
| local_tag_04 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | base | 88 | 75.0% | exploratory | ok | False | 12546.9s |
| local_tag_04 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | base | 88 | 73.9% | exploratory | ok | False | 26754.7s |
| local_tag_04 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | base | 88 | 73.9% | exploratory | ok | False | 15444.0s |
| local_tag_04 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | tuned | 88 | 72.7% | exploratory | ok | False | 19197.8s |
| local_tag_04 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | tuned | 88 | 73.9% | exploratory | ok | False | 14320.0s |
| local_tag_04 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | tuned | 88 | 71.6% | exploratory | ok | False | 13769.2s |
| local_tag_04 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | tuned | 88 | 70.5% | exploratory | ok | False | 13722.5s |
| local_tag_04 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | tuned | 88 | 69.3% | exploratory | ok | False | 15856.9s |
| local_tag_04 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | tuned | 88 | 70.5% | exploratory | ok | False | 15987.6s |
| local_tag_04 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | tuned | 88 | 76.1% | exploratory | ok | False | 16363.7s |
| local_tag_04 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | tuned | 88 | 71.6% | exploratory | ok | False | 18069.2s |
| local_tag_04 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | tuned | 88 | 71.6% | exploratory | ok | False | 12184.7s |
| local_tag_04 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | tuned | 88 | 76.1% | exploratory | ok | False | 18656.4s |
| local_tag_04 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | tuned | 88 | 75.0% | exploratory | ok | False | 12546.9s |
| local_tag_04 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | tuned | 88 | 71.6% | exploratory | ok | False | 26754.7s |
| local_tag_04 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | tuned | 88 | 77.3% | exploratory | ok | False | 15444.0s |
| local_tag_04 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | base | 1 | 0.0% | exploratory | ok | False | 1.9s |
| local_tag_04 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | base | 1 | 0.0% | exploratory | ok | False | 2.0s |
| local_tag_04 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | base | 88 | 70.5% | exploratory | ok | False | 57561.8s |
| local_tag_04 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | base | 10 | 90.0% | exploratory | ok | False | 5016.9s |
| local_tag_04 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | base | 10 | 90.0% | exploratory | ok | False | 5928.3s |
| local_tag_04 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | base | 88 | 76.1% | exploratory | ok | False | 11010.4s |
| local_tag_04 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | base | 10 | 90.0% | exploratory | ok | False | 970.0s |
| local_tag_04 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | base | 10 | 10.0% | exploratory | ok | False | 8963.0s |
| local_tag_04 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | base | 88 | 76.1% | exploratory | ok | False | 15616.2s |
| local_tag_04 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | base | 88 | 0.0% | exploratory | ok | False | 28.6s |
| local_tag_04 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | base | 88 | 76.1% | exploratory | ok | False | 18920.4s |
| local_tag_04 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | base | 88 | 0.0% | exploratory | ok | False | 29.0s |
| local_tag_04 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | base | 88 | 76.1% | exploratory | ok | False | 17394.5s |
| local_tag_04 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | base | 88 | 76.1% | exploratory | ok | False | 16723.5s |
| local_tag_04 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | base | 88 | 76.1% | exploratory | ok | False | 18279.0s |
| local_tag_04 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | tuned | 1 | 0.0% | exploratory | ok | False | 1.9s |
| local_tag_04 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | tuned | 1 | 0.0% | exploratory | ok | False | 2.0s |
| local_tag_04 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | tuned | 88 | 70.5% | exploratory | ok | False | 57561.8s |
| local_tag_04 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | tuned | 10 | 100.0% | exploratory | ok | False | 5016.9s |
| local_tag_04 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | tuned | 10 | 100.0% | exploratory | ok | False | 5928.3s |
| local_tag_04 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | tuned | 88 | 61.4% | exploratory | ok | False | 11010.4s |
| local_tag_04 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | tuned | 10 | 90.0% | exploratory | ok | False | 970.0s |
| local_tag_04 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | tuned | 10 | 10.0% | exploratory | ok | False | 8963.0s |
| local_tag_04 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | tuned | 88 | 61.4% | exploratory | ok | False | 15616.2s |
| local_tag_04 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | tuned | 88 | 0.0% | exploratory | ok | False | 28.6s |
| local_tag_04 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | tuned | 88 | 75.0% | exploratory | ok | False | 18920.4s |
| local_tag_04 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | tuned | 88 | 0.0% | exploratory | ok | False | 29.0s |
| local_tag_04 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | tuned | 88 | 75.0% | exploratory | ok | False | 17394.5s |
| local_tag_04 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | tuned | 88 | 71.6% | exploratory | ok | False | 16723.5s |
| local_tag_04 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | tuned | 88 | 77.3% | exploratory | ok | False | 18279.0s |
| local_tag_04 | Qwen3.8-27B-unsloth-bnb-4b | local-lmstudio | lmstudio | 32768 | base | 88 | 73.9% | exploratory | ok | False | 18131.2s |
| local_tag_04 | Qwen3.8-27B-unsloth-bnb-4b | local-lmstudio | lmstudio | 32768 | tuned | 88 | 67.0% | exploratory | ok | False | 18131.2s |
| local_tag_04 | Qwen3-14B | local-lmstudio | lmstudio | 32768 | base | 92 | 71.7% | exploratory | ok | False | 40304.5s |
| local_tag_04 | Qwen3-14B | local-lmstudio | lmstudio | 32768 | base | 92 | 71.7% | exploratory | ok | False | 40991.3s |
| local_tag_04 | Qwen3-14B | local-lmstudio | lmstudio | 32768 | base | 92 | 71.7% | exploratory | ok | False | 50138.1s |
| local_tag_04 | Qwen3-14B | local-lmstudio | lmstudio | 32768 | tuned | 92 | 75.0% | exploratory | ok | False | 40304.5s |
| local_tag_04 | Qwen3-14B | local-lmstudio | lmstudio | 32768 | tuned | 92 | 75.0% | exploratory | ok | False | 40991.3s |
| local_tag_04 | Qwen3-14B | local-lmstudio | lmstudio | 32768 | tuned | 92 | 75.0% | exploratory | ok | False | 50138.1s |
| local_series_0016 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | base | 133 | 51.1% | exploratory | ok | False | 7319.4s |
| local_series_0016 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | base | 133 | 52.6% | exploratory | ok | False | 14029.3s |
| local_series_0016 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | base | 133 | 51.9% | exploratory | ok | False | 12633.8s |
| local_series_0016 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | base | 133 | 51.9% | exploratory | ok | False | 12249.7s |
| local_series_0016 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | base | 133 | 51.9% | exploratory | ok | False | 12328.6s |
| local_series_0016 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | base | 133 | 51.9% | exploratory | ok | False | 12852.6s |
| local_series_0016 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | base | 133 | 51.9% | exploratory | ok | False | 12125.9s |
| local_series_0016 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | base | 133 | 51.9% | exploratory | ok | False | 11630.4s |
| local_series_0016 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | base | 133 | 51.9% | exploratory | ok | False | 12965.7s |
| local_series_0016 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | tuned | 133 | 59.4% | exploratory | ok | False | 7319.4s |
| local_series_0016 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | tuned | 133 | 58.6% | exploratory | ok | False | 14029.3s |
| local_series_0016 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | tuned | 133 | 51.1% | exploratory | ok | False | 12633.8s |
| local_series_0016 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | tuned | 133 | 54.9% | exploratory | ok | False | 12249.7s |
| local_series_0016 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | tuned | 133 | 50.4% | exploratory | ok | False | 12328.6s |
| local_series_0016 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | tuned | 133 | 52.6% | exploratory | ok | False | 12852.6s |
| local_series_0016 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | tuned | 133 | 54.1% | exploratory | ok | False | 12125.9s |
| local_series_0016 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | tuned | 133 | 57.1% | exploratory | ok | False | 11630.4s |
| local_series_0016 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | tuned | 133 | 49.6% | exploratory | ok | False | 12965.7s |
| local_series_0016 | Qwen3-14B | local-lmstudio | lmstudio | 32768 | base | 133 | 49.6% | supported_measurement | ok | False | 6359.1s |
| local_series_0016 | Qwen3-14B | local-lmstudio | lmstudio | 32768 | base | 133 | 49.6% | supported_measurement | ok | False | 6184.2s |
| local_series_0016 | Qwen3-14B | local-lmstudio | lmstudio | 32768 | base | 133 | 49.6% | supported_measurement | ok | False | 6444.6s |
| local_series_0016 | Qwen3-14B | local-lmstudio | lmstudio | 32768 | tuned | 133 | 59.4% | supported_measurement | ok | False | 6359.1s |
| local_series_0016 | Qwen3-14B | local-lmstudio | lmstudio | 32768 | tuned | 133 | 56.4% | supported_measurement | ok | False | 6184.2s |
| local_series_0016 | Qwen3-14B | local-lmstudio | lmstudio | 32768 | tuned | 133 | 59.4% | supported_measurement | ok | False | 6444.6s |
| local_series_0016 | Qwen3.5-27B | local-lmstudio | lmstudio | 32768 | base | 133 | 71.4% | exploratory | ok | False | 41016.0s |
| local_series_0016 | Qwen3.5-27B | local-lmstudio | lmstudio | 32768 | base | 10 | 80.0% | exploratory | ok | False | 3116.6s |
| local_series_0016 | Qwen3.5-27B | local-lmstudio | lmstudio | 32768 | base | 133 | 71.4% | exploratory | ok | False | 46972.6s |
| local_series_0016 | Qwen3.5-27B | local-lmstudio | lmstudio | 32768 | base | 133 | 71.4% | exploratory | ok | False | 42125.5s |
| local_series_0016 | Qwen3.5-27B | local-lmstudio | lmstudio | 32768 | base | 133 | 71.4% | exploratory | ok | False | 44817.8s |
| local_series_0016 | Qwen3.5-27B | local-lmstudio | lmstudio | 32768 | base | 133 | 71.4% | exploratory | ok | False | 43536.4s |
| local_series_0016 | Qwen3.5-27B | local-lmstudio | lmstudio | 32768 | tuned | 133 | 75.2% | exploratory | ok | False | 41016.0s |
| local_series_0016 | Qwen3.5-27B | local-lmstudio | lmstudio | 32768 | tuned | 10 | 100.0% | exploratory | ok | False | 3116.6s |
| local_series_0016 | Qwen3.5-27B | local-lmstudio | lmstudio | 32768 | tuned | 133 | 72.2% | exploratory | ok | False | 46972.6s |
| local_series_0016 | Qwen3.5-27B | local-lmstudio | lmstudio | 32768 | tuned | 133 | 75.2% | exploratory | ok | False | 42125.5s |
| local_series_0016 | Qwen3.5-27B | local-lmstudio | lmstudio | 32768 | tuned | 133 | 78.2% | exploratory | ok | False | 44817.8s |
| local_series_0016 | Qwen3.5-27B | local-lmstudio | lmstudio | 32768 | tuned | 133 | 78.2% | exploratory | ok | False | 43536.4s |
| local_series_0016 | Qwen3.5-35B-A3B | local-lmstudio | lmstudio | 32768 | base | 133 | 61.7% | exploratory | ok | False | 13576.8s |
| local_series_0016 | Qwen3.5-35B-A3B | local-lmstudio | lmstudio | 32768 | base | 133 | 61.7% | exploratory | ok | False | 13881.0s |
| local_series_0016 | Qwen3.5-35B-A3B | local-lmstudio | lmstudio | 32768 | base | 133 | 61.7% | exploratory | ok | False | 13647.9s |
| local_series_0016 | Qwen3.5-35B-A3B | local-lmstudio | lmstudio | 32768 | base | 133 | 61.7% | exploratory | ok | False | 14009.3s |
| local_series_0016 | Qwen3.5-35B-A3B | local-lmstudio | lmstudio | 32768 | base | 133 | 61.7% | exploratory | ok | False | 13804.9s |
| local_series_0016 | Qwen3.5-35B-A3B | local-lmstudio | lmstudio | 32768 | base | 133 | 61.7% | exploratory | ok | False | 27294.0s |
| local_series_0016 | Qwen3.5-35B-A3B | local-lmstudio | lmstudio | 32768 | tuned | 133 | 61.7% | exploratory | ok | False | 13576.8s |
| local_series_0016 | Qwen3.5-35B-A3B | local-lmstudio | lmstudio | 32768 | tuned | 133 | 73.7% | exploratory | ok | False | 13881.0s |
| local_series_0016 | Qwen3.5-35B-A3B | local-lmstudio | lmstudio | 32768 | tuned | 133 | 61.7% | exploratory | ok | False | 13647.9s |
| local_series_0016 | Qwen3.5-35B-A3B | local-lmstudio | lmstudio | 32768 | tuned | 133 | 69.9% | exploratory | ok | False | 14009.3s |
| local_series_0016 | Qwen3.5-35B-A3B | local-lmstudio | lmstudio | 32768 | tuned | 133 | 61.7% | exploratory | ok | False | 13804.9s |
| local_series_0016 | Qwen3.5-35B-A3B | local-lmstudio | lmstudio | 32768 | tuned | 133 | 22.6% | exploratory | ok | False | 27294.0s |
| local_series_0016 | Qwen3.5-9B | local-lmstudio | lmstudio | 32768 | base | 133 | 45.1% | exploratory | ok | False | 19058.8s |
| local_series_0016 | Qwen3.5-9B | local-lmstudio | lmstudio | 32768 | base | 133 | 45.1% | exploratory | ok | False | 18449.6s |
| local_series_0016 | Qwen3.5-9B | local-lmstudio | lmstudio | 32768 | base | 133 | 45.1% | exploratory | ok | False | 16187.8s |
| local_series_0016 | Qwen3.5-9B | local-lmstudio | lmstudio | 32768 | tuned | 133 | 52.6% | exploratory | ok | False | 19058.8s |
| local_series_0016 | Qwen3.5-9B | local-lmstudio | lmstudio | 32768 | tuned | 133 | 54.9% | exploratory | ok | False | 18449.6s |
| local_series_0016 | Qwen3.5-9B | local-lmstudio | lmstudio | 32768 | tuned | 133 | 51.1% | exploratory | ok | False | 16187.8s |
| local_series_0016 | Qwen3.8-27B | local-lmstudio | lmstudio | 32768 | base | 101 | 65.3% | historical_only | ok | False | 125385.4s |
| local_series_0016 | Qwen3.8-27B | local-lmstudio | lmstudio | 32768 | base | 133 | 72.2% | exploratory | ok | False | 47025.9s |
| local_series_0016 | Qwen3.8-27B | local-lmstudio | lmstudio | 32768 | base | 133 | 72.2% | exploratory | ok | False | 44789.2s |
| local_series_0016 | Qwen3.8-27B | local-lmstudio | lmstudio | 32768 | base | 133 | 72.2% | exploratory | ok | False | 46101.9s |
| local_series_0016 | Qwen3.8-27B | local-lmstudio | lmstudio | 32768 | tuned | 101 | 82.2% | historical_only | ok | False | 125385.4s |
| local_series_0016 | Qwen3.8-27B | local-lmstudio | lmstudio | 32768 | tuned | 133 | 79.7% | exploratory | ok | False | 47025.9s |
| local_series_0016 | Qwen3.8-27B | local-lmstudio | lmstudio | 32768 | tuned | 133 | 71.4% | exploratory | ok | False | 44789.2s |
| local_series_0016 | Qwen3.8-27B | local-lmstudio | lmstudio | 32768 | tuned | 133 | 69.9% | exploratory | ok | False | 46101.9s |
| local_series_0016 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | base | 133 | 72.2% | exploratory | ok | False | 19197.8s |
| local_series_0016 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | base | 133 | 71.4% | exploratory | ok | False | 14320.0s |
| local_series_0016 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | base | 133 | 71.4% | exploratory | ok | False | 13769.2s |
| local_series_0016 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | base | 133 | 71.4% | exploratory | ok | False | 13722.5s |
| local_series_0016 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | base | 133 | 71.4% | exploratory | ok | False | 15856.9s |
| local_series_0016 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | base | 133 | 71.4% | exploratory | ok | False | 15987.6s |
| local_series_0016 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | base | 133 | 71.4% | exploratory | ok | False | 16363.7s |
| local_series_0016 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | base | 133 | 71.4% | exploratory | ok | False | 18069.2s |
| local_series_0016 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | base | 133 | 71.4% | exploratory | ok | False | 12184.7s |
| local_series_0016 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | base | 133 | 71.4% | exploratory | ok | False | 18656.4s |
| local_series_0016 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | base | 133 | 72.2% | exploratory | ok | False | 12546.9s |
| local_series_0016 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | base | 133 | 72.2% | exploratory | ok | False | 26754.7s |
| local_series_0016 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | base | 133 | 71.4% | exploratory | ok | False | 15444.0s |
| local_series_0016 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | tuned | 133 | 75.9% | exploratory | ok | False | 19197.8s |
| local_series_0016 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | tuned | 133 | 73.7% | exploratory | ok | False | 14320.0s |
| local_series_0016 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | tuned | 133 | 75.9% | exploratory | ok | False | 13769.2s |
| local_series_0016 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | tuned | 133 | 77.4% | exploratory | ok | False | 13722.5s |
| local_series_0016 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | tuned | 133 | 77.4% | exploratory | ok | False | 15856.9s |
| local_series_0016 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | tuned | 133 | 76.7% | exploratory | ok | False | 15987.6s |
| local_series_0016 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | tuned | 133 | 73.7% | exploratory | ok | False | 16363.7s |
| local_series_0016 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | tuned | 133 | 76.7% | exploratory | ok | False | 18069.2s |
| local_series_0016 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | tuned | 133 | 76.7% | exploratory | ok | False | 12184.7s |
| local_series_0016 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | tuned | 133 | 72.9% | exploratory | ok | False | 18656.4s |
| local_series_0016 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | tuned | 133 | 73.7% | exploratory | ok | False | 12546.9s |
| local_series_0016 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | tuned | 133 | 71.4% | exploratory | ok | False | 26754.7s |
| local_series_0016 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | tuned | 133 | 71.4% | exploratory | ok | False | 15444.0s |
| local_series_0016 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | base | 3 | 0.0% | exploratory | ok | False | 1.9s |
| local_series_0016 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | base | 3 | 0.0% | exploratory | ok | False | 2.0s |
| local_series_0016 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | base | 133 | 68.4% | exploratory | ok | False | 57561.8s |
| local_series_0016 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | base | 10 | 100.0% | exploratory | ok | False | 5016.9s |
| local_series_0016 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | base | 10 | 100.0% | exploratory | ok | False | 5928.3s |
| local_series_0016 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | base | 133 | 72.2% | exploratory | ok | False | 11010.4s |
| local_series_0016 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | base | 10 | 100.0% | exploratory | ok | False | 970.0s |
| local_series_0016 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | base | 10 | 30.0% | exploratory | ok | False | 8963.0s |
| local_series_0016 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | base | 133 | 72.2% | exploratory | ok | False | 15616.2s |
| local_series_0016 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | base | 133 | 0.0% | exploratory | ok | False | 28.6s |
| local_series_0016 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | base | 133 | 72.2% | exploratory | ok | False | 18920.4s |
| local_series_0016 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | base | 133 | 0.0% | exploratory | ok | False | 29.0s |
| local_series_0016 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | base | 133 | 72.2% | exploratory | ok | False | 17394.5s |
| local_series_0016 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | base | 133 | 72.2% | exploratory | ok | False | 16723.5s |
| local_series_0016 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | base | 133 | 72.2% | exploratory | ok | False | 18279.0s |
| local_series_0016 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | tuned | 3 | 0.0% | exploratory | ok | False | 1.9s |
| local_series_0016 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | tuned | 3 | 0.0% | exploratory | ok | False | 2.0s |
| local_series_0016 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | tuned | 133 | 66.9% | exploratory | ok | False | 57561.8s |
| local_series_0016 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | tuned | 10 | 80.0% | exploratory | ok | False | 5016.9s |
| local_series_0016 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | tuned | 10 | 80.0% | exploratory | ok | False | 5928.3s |
| local_series_0016 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | tuned | 133 | 66.2% | exploratory | ok | False | 11010.4s |
| local_series_0016 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | tuned | 10 | 100.0% | exploratory | ok | False | 970.0s |
| local_series_0016 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | tuned | 10 | 0.0% | exploratory | ok | False | 8963.0s |
| local_series_0016 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | tuned | 133 | 66.2% | exploratory | ok | False | 15616.2s |
| local_series_0016 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | tuned | 133 | 0.0% | exploratory | ok | False | 28.6s |
| local_series_0016 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | tuned | 133 | 72.2% | exploratory | ok | False | 18920.4s |
| local_series_0016 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | tuned | 133 | 0.0% | exploratory | ok | False | 29.0s |
| local_series_0016 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | tuned | 133 | 75.9% | exploratory | ok | False | 17394.5s |
| local_series_0016 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | tuned | 133 | 72.2% | exploratory | ok | False | 16723.5s |
| local_series_0016 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | tuned | 133 | 75.2% | exploratory | ok | False | 18279.0s |
| local_series_0016 | Qwen3.8-27B-unsloth-bnb-4b | local-lmstudio | lmstudio | 32768 | base | 133 | 70.7% | exploratory | ok | False | 18131.2s |
| local_series_0016 | Qwen3.8-27B-unsloth-bnb-4b | local-lmstudio | lmstudio | 32768 | tuned | 133 | 73.7% | exploratory | ok | False | 18131.2s |
| local_series_0016 | Qwen3-14B | local-lmstudio | lmstudio | 32768 | base | 133 | 50.4% | exploratory | ok | False | 40304.5s |
| local_series_0016 | Qwen3-14B | local-lmstudio | lmstudio | 32768 | base | 133 | 50.4% | exploratory | ok | False | 40991.3s |
| local_series_0016 | Qwen3-14B | local-lmstudio | lmstudio | 32768 | base | 133 | 50.4% | exploratory | ok | False | 50138.1s |
| local_series_0016 | Qwen3-14B | local-lmstudio | lmstudio | 32768 | tuned | 133 | 72.9% | exploratory | ok | False | 40304.5s |
| local_series_0016 | Qwen3-14B | local-lmstudio | lmstudio | 32768 | tuned | 133 | 62.4% | exploratory | ok | False | 40991.3s |
| local_series_0016 | Qwen3-14B | local-lmstudio | lmstudio | 32768 | tuned | 133 | 62.4% | exploratory | ok | False | 50138.1s |
| local_series_053 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | base | 162 | 39.5% | exploratory | ok | False | 26607.3s |
| local_series_053 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | base | 162 | 38.9% | exploratory | ok | False | 33318.2s |
| local_series_053 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | base | 162 | 38.9% | exploratory | ok | False | 12633.8s |
| local_series_053 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | base | 162 | 38.9% | exploratory | ok | False | 12249.7s |
| local_series_053 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | base | 162 | 38.9% | exploratory | ok | False | 12328.6s |
| local_series_053 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | base | 162 | 38.9% | exploratory | ok | False | 12852.6s |
| local_series_053 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | base | 162 | 38.9% | exploratory | ok | False | 12125.9s |
| local_series_053 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | base | 162 | 38.9% | exploratory | ok | False | 11630.4s |
| local_series_053 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | base | 162 | 38.9% | exploratory | ok | False | 12965.7s |
| local_series_053 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | tuned | 162 | 42.0% | exploratory | ok | False | 26607.3s |
| local_series_053 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | tuned | 162 | 51.2% | exploratory | ok | False | 33318.2s |
| local_series_053 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | tuned | 162 | 38.3% | exploratory | ok | False | 12633.8s |
| local_series_053 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | tuned | 162 | 41.4% | exploratory | ok | False | 12249.7s |
| local_series_053 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | tuned | 162 | 41.4% | exploratory | ok | False | 12328.6s |
| local_series_053 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | tuned | 162 | 43.8% | exploratory | ok | False | 12852.6s |
| local_series_053 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | tuned | 162 | 35.2% | exploratory | ok | False | 12125.9s |
| local_series_053 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | tuned | 162 | 31.5% | exploratory | ok | False | 11630.4s |
| local_series_053 | 40c069824f4251a91eefaf281e | local-lmstudio | lmstudio | 32768 | tuned | 162 | 36.4% | exploratory | ok | False | 12965.7s |
| local_series_053 | Qwen3-14B | local-lmstudio | lmstudio | 32768 | base | 162 | 38.9% | historical_only | ok | False | 16551.1s |
| local_series_053 | Qwen3-14B | local-lmstudio | lmstudio | 32768 | base | 162 | 38.9% | historical_only | ok | False | 15970.8s |
| local_series_053 | Qwen3-14B | local-lmstudio | lmstudio | 32768 | base | 162 | 38.9% | historical_only | ok | False | 16038.1s |
| local_series_053 | Qwen3-14B | local-lmstudio | lmstudio | 32768 | tuned | 162 | 55.6% | historical_only | ok | False | 16551.1s |
| local_series_053 | Qwen3-14B | local-lmstudio | lmstudio | 32768 | tuned | 162 | 36.4% | historical_only | ok | False | 15970.8s |
| local_series_053 | Qwen3-14B | local-lmstudio | lmstudio | 32768 | tuned | 162 | 51.2% | historical_only | ok | False | 16038.1s |
| local_series_053 | Qwen3.5-27B | local-lmstudio | lmstudio | 32768 | base | 162 | 70.4% | exploratory | ok | False | 41016.0s |
| local_series_053 | Qwen3.5-27B | local-lmstudio | lmstudio | 32768 | base | 10 | 90.0% | exploratory | ok | False | 3116.6s |
| local_series_053 | Qwen3.5-27B | local-lmstudio | lmstudio | 32768 | base | 162 | 70.4% | exploratory | ok | False | 46972.6s |
| local_series_053 | Qwen3.5-27B | local-lmstudio | lmstudio | 32768 | base | 162 | 70.4% | exploratory | ok | False | 42125.5s |
| local_series_053 | Qwen3.5-27B | local-lmstudio | lmstudio | 32768 | base | 162 | 70.4% | exploratory | ok | False | 44817.8s |
| local_series_053 | Qwen3.5-27B | local-lmstudio | lmstudio | 32768 | base | 162 | 70.4% | exploratory | ok | False | 43536.4s |
| local_series_053 | Qwen3.5-27B | local-lmstudio | lmstudio | 32768 | tuned | 162 | 70.4% | exploratory | ok | False | 41016.0s |
| local_series_053 | Qwen3.5-27B | local-lmstudio | lmstudio | 32768 | tuned | 10 | 90.0% | exploratory | ok | False | 3116.6s |
| local_series_053 | Qwen3.5-27B | local-lmstudio | lmstudio | 32768 | tuned | 162 | 67.3% | exploratory | ok | False | 46972.6s |
| local_series_053 | Qwen3.5-27B | local-lmstudio | lmstudio | 32768 | tuned | 162 | 70.4% | exploratory | ok | False | 42125.5s |
| local_series_053 | Qwen3.5-27B | local-lmstudio | lmstudio | 32768 | tuned | 162 | 66.0% | exploratory | ok | False | 44817.8s |
| local_series_053 | Qwen3.5-27B | local-lmstudio | lmstudio | 32768 | tuned | 162 | 72.8% | exploratory | ok | False | 43536.4s |
| local_series_053 | Qwen3.5-35B-A3B | local-lmstudio | lmstudio | 32768 | base | 162 | 61.1% | exploratory | ok | False | 13576.8s |
| local_series_053 | Qwen3.5-35B-A3B | local-lmstudio | lmstudio | 32768 | base | 162 | 61.1% | exploratory | ok | False | 13881.0s |
| local_series_053 | Qwen3.5-35B-A3B | local-lmstudio | lmstudio | 32768 | base | 162 | 61.1% | exploratory | ok | False | 13647.9s |
| local_series_053 | Qwen3.5-35B-A3B | local-lmstudio | lmstudio | 32768 | base | 162 | 61.1% | exploratory | ok | False | 14009.3s |
| local_series_053 | Qwen3.5-35B-A3B | local-lmstudio | lmstudio | 32768 | base | 162 | 61.1% | exploratory | ok | False | 13804.9s |
| local_series_053 | Qwen3.5-35B-A3B | local-lmstudio | lmstudio | 32768 | base | 162 | 61.1% | exploratory | ok | False | 27294.0s |
| local_series_053 | Qwen3.5-35B-A3B | local-lmstudio | lmstudio | 32768 | tuned | 162 | 61.1% | exploratory | ok | False | 13576.8s |
| local_series_053 | Qwen3.5-35B-A3B | local-lmstudio | lmstudio | 32768 | tuned | 162 | 67.9% | exploratory | ok | False | 13881.0s |
| local_series_053 | Qwen3.5-35B-A3B | local-lmstudio | lmstudio | 32768 | tuned | 162 | 61.1% | exploratory | ok | False | 13647.9s |
| local_series_053 | Qwen3.5-35B-A3B | local-lmstudio | lmstudio | 32768 | tuned | 162 | 64.8% | exploratory | ok | False | 14009.3s |
| local_series_053 | Qwen3.5-35B-A3B | local-lmstudio | lmstudio | 32768 | tuned | 162 | 61.1% | exploratory | ok | False | 13804.9s |
| local_series_053 | Qwen3.5-35B-A3B | local-lmstudio | lmstudio | 32768 | tuned | 162 | 28.4% | exploratory | ok | False | 27294.0s |
| local_series_053 | Qwen3.5-9B | local-lmstudio | lmstudio | 32768 | base | 162 | 30.2% | exploratory | ok | False | 19058.8s |
| local_series_053 | Qwen3.5-9B | local-lmstudio | lmstudio | 32768 | base | 162 | 30.2% | exploratory | ok | False | 18449.6s |
| local_series_053 | Qwen3.5-9B | local-lmstudio | lmstudio | 32768 | base | 162 | 30.2% | exploratory | ok | False | 16187.8s |
| local_series_053 | Qwen3.5-9B | local-lmstudio | lmstudio | 32768 | tuned | 162 | 33.3% | exploratory | ok | False | 19058.8s |
| local_series_053 | Qwen3.5-9B | local-lmstudio | lmstudio | 32768 | tuned | 162 | 37.7% | exploratory | ok | False | 18449.6s |
| local_series_053 | Qwen3.5-9B | local-lmstudio | lmstudio | 32768 | tuned | 162 | 32.7% | exploratory | ok | False | 16187.8s |
| local_series_053 | Qwen3.8-27B | local-lmstudio | lmstudio | 32768 | base | 100 | 78.0% | historical_only | ok | False | 125385.4s |
| local_series_053 | Qwen3.8-27B | local-lmstudio | lmstudio | 32768 | base | 162 | 62.3% | exploratory | ok | False | 47025.9s |
| local_series_053 | Qwen3.8-27B | local-lmstudio | lmstudio | 32768 | base | 162 | 62.3% | exploratory | ok | False | 44789.2s |
| local_series_053 | Qwen3.8-27B | local-lmstudio | lmstudio | 32768 | base | 162 | 62.3% | exploratory | ok | False | 46101.9s |
| local_series_053 | Qwen3.8-27B | local-lmstudio | lmstudio | 32768 | tuned | 100 | 70.0% | historical_only | ok | False | 125385.4s |
| local_series_053 | Qwen3.8-27B | local-lmstudio | lmstudio | 32768 | tuned | 162 | 63.0% | exploratory | ok | False | 47025.9s |
| local_series_053 | Qwen3.8-27B | local-lmstudio | lmstudio | 32768 | tuned | 162 | 57.4% | exploratory | ok | False | 44789.2s |
| local_series_053 | Qwen3.8-27B | local-lmstudio | lmstudio | 32768 | tuned | 162 | 67.9% | exploratory | ok | False | 46101.9s |
| local_series_053 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | base | 162 | 67.9% | exploratory | ok | False | 19197.8s |
| local_series_053 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | base | 162 | 67.3% | exploratory | ok | False | 14320.0s |
| local_series_053 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | base | 162 | 67.3% | exploratory | ok | False | 13769.2s |
| local_series_053 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | base | 162 | 67.3% | exploratory | ok | False | 13722.5s |
| local_series_053 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | base | 162 | 67.3% | exploratory | ok | False | 15856.9s |
| local_series_053 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | base | 162 | 67.3% | exploratory | ok | False | 15987.6s |
| local_series_053 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | base | 162 | 67.3% | exploratory | ok | False | 16363.7s |
| local_series_053 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | base | 162 | 67.3% | exploratory | ok | False | 18069.2s |
| local_series_053 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | base | 162 | 67.3% | exploratory | ok | False | 12184.7s |
| local_series_053 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | base | 162 | 67.3% | exploratory | ok | False | 18656.4s |
| local_series_053 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | base | 162 | 68.5% | exploratory | ok | False | 12546.9s |
| local_series_053 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | base | 162 | 61.7% | exploratory | ok | False | 26754.7s |
| local_series_053 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | base | 162 | 61.7% | exploratory | ok | False | 15444.0s |
| local_series_053 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | tuned | 162 | 63.6% | exploratory | ok | False | 19197.8s |
| local_series_053 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | tuned | 162 | 65.4% | exploratory | ok | False | 14320.0s |
| local_series_053 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | tuned | 162 | 62.3% | exploratory | ok | False | 13769.2s |
| local_series_053 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | tuned | 162 | 66.0% | exploratory | ok | False | 13722.5s |
| local_series_053 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | tuned | 162 | 67.3% | exploratory | ok | False | 15856.9s |
| local_series_053 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | tuned | 162 | 64.8% | exploratory | ok | False | 15987.6s |
| local_series_053 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | tuned | 162 | 70.4% | exploratory | ok | False | 16363.7s |
| local_series_053 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | tuned | 162 | 66.7% | exploratory | ok | False | 18069.2s |
| local_series_053 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | tuned | 162 | 66.7% | exploratory | ok | False | 12184.7s |
| local_series_053 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | tuned | 162 | 66.0% | exploratory | ok | False | 18656.4s |
| local_series_053 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | tuned | 162 | 66.0% | exploratory | ok | False | 12546.9s |
| local_series_053 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | tuned | 162 | 54.9% | exploratory | ok | False | 26754.7s |
| local_series_053 | Qwen3.8-27B-BF16 | local-lmstudio | lmstudio | 32768 | tuned | 162 | 66.7% | exploratory | ok | False | 15444.0s |
| local_series_053 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | base | 2 | 0.0% | exploratory | ok | False | 1.9s |
| local_series_053 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | base | 2 | 0.0% | exploratory | ok | False | 2.0s |
| local_series_053 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | base | 162 | 57.4% | exploratory | ok | False | 57561.8s |
| local_series_053 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | base | 10 | 80.0% | exploratory | ok | False | 5016.9s |
| local_series_053 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | base | 10 | 30.0% | exploratory | ok | False | 5928.3s |
| local_series_053 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | base | 162 | 67.3% | exploratory | ok | False | 11010.4s |
| local_series_053 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | base | 10 | 80.0% | exploratory | ok | False | 970.0s |
| local_series_053 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | base | 10 | 0.0% | exploratory | ok | False | 8963.0s |
| local_series_053 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | base | 162 | 67.3% | exploratory | ok | False | 15616.2s |
| local_series_053 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | base | 162 | 0.0% | exploratory | ok | False | 28.6s |
| local_series_053 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | base | 162 | 67.3% | exploratory | ok | False | 18920.4s |
| local_series_053 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | base | 162 | 0.0% | exploratory | ok | False | 29.0s |
| local_series_053 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | base | 162 | 67.3% | exploratory | ok | False | 17394.5s |
| local_series_053 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | base | 162 | 67.3% | exploratory | ok | False | 16723.5s |
| local_series_053 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | base | 162 | 67.3% | exploratory | ok | False | 18279.0s |
| local_series_053 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | tuned | 2 | 0.0% | exploratory | ok | False | 1.9s |
| local_series_053 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | tuned | 2 | 0.0% | exploratory | ok | False | 2.0s |
| local_series_053 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | tuned | 162 | 58.6% | exploratory | ok | False | 57561.8s |
| local_series_053 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | tuned | 10 | 40.0% | exploratory | ok | False | 5016.9s |
| local_series_053 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | tuned | 10 | 10.0% | exploratory | ok | False | 5928.3s |
| local_series_053 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | tuned | 162 | 46.9% | exploratory | ok | False | 11010.4s |
| local_series_053 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | tuned | 10 | 0.0% | exploratory | ok | False | 970.0s |
| local_series_053 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | tuned | 10 | 0.0% | exploratory | ok | False | 8963.0s |
| local_series_053 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | tuned | 162 | 46.9% | exploratory | ok | False | 15616.2s |
| local_series_053 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | tuned | 162 | 0.0% | exploratory | ok | False | 28.6s |
| local_series_053 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | tuned | 162 | 56.2% | exploratory | ok | False | 18920.4s |
| local_series_053 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | tuned | 162 | 0.0% | exploratory | ok | False | 29.0s |
| local_series_053 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | tuned | 162 | 64.8% | exploratory | ok | False | 17394.5s |
| local_series_053 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | tuned | 162 | 64.2% | exploratory | ok | False | 16723.5s |
| local_series_053 | Qwen3.8-27B-FP8 | local-lmstudio | lmstudio | 32768 | tuned | 162 | 63.6% | exploratory | ok | False | 18279.0s |
| local_series_053 | Qwen3.8-27B-unsloth-bnb-4b | local-lmstudio | lmstudio | 32768 | base | 162 | 61.1% | exploratory | ok | False | 18131.2s |
| local_series_053 | Qwen3.8-27B-unsloth-bnb-4b | local-lmstudio | lmstudio | 32768 | tuned | 162 | 58.6% | exploratory | ok | False | 18131.2s |
| local_series_053 | Qwen3-14B | local-lmstudio | lmstudio | 32768 | base | 162 | 40.1% | exploratory | ok | False | 40304.5s |
| local_series_053 | Qwen3-14B | local-lmstudio | lmstudio | 32768 | base | 162 | 40.1% | exploratory | ok | False | 40991.3s |
| local_series_053 | Qwen3-14B | local-lmstudio | lmstudio | 32768 | base | 162 | 40.1% | exploratory | ok | False | 23636.2s |
| local_series_053 | Qwen3-14B | local-lmstudio | lmstudio | 32768 | base | 162 | 40.1% | exploratory | ok | False | 50138.1s |
| local_series_053 | Qwen3-14B | local-lmstudio | lmstudio | 32768 | tuned | 162 | 69.1% | exploratory | ok | False | 40304.5s |
| local_series_053 | Qwen3-14B | local-lmstudio | lmstudio | 32768 | tuned | 162 | 51.9% | exploratory | ok | False | 40991.3s |
| local_series_053 | Qwen3-14B | local-lmstudio | lmstudio | 32768 | tuned | 162 | 45.7% | exploratory | ok | False | 23636.2s |
| local_series_053 | Qwen3-14B | local-lmstudio | lmstudio | 32768 | tuned | 162 | 61.1% | exploratory | ok | False | 50138.1s |

## grammar_constraint

| book | model | env | backend | ctx | arm | n | acc | evidence | valid | dirty | elapsed |
|---|---|---|---|---:|---|---:|---:|---|---|---|---:|
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | open-free | 396 | 62.6% | supported_measurement | ok | False | 360.2s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | open-grammar | 396 | 62.6% | supported_measurement | ok | False | 360.2s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | oracle-free | 396 | 74.2% | supported_measurement | ok | False | 360.2s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | oracle-grammar | 396 | 76.8% | supported_measurement | ok | False | 360.2s |
| local_tag_04 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | open-free | 99 | 66.7% | supported_measurement | ok | False | 71.3s |
| local_tag_04 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | open-grammar | 99 | 65.7% | supported_measurement | ok | False | 71.3s |
| local_tag_04 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | oracle-free | 99 | 73.7% | supported_measurement | ok | False | 71.3s |
| local_tag_04 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | oracle-grammar | 99 | 74.7% | supported_measurement | ok | False | 71.3s |
| local_series_0016 | magistral-small | local-llamacpp-hip | llama.cpp-hip b101 | 8192 | open-free | 139 | 53.2% | supported_measurement | ok | False | 114.0s |
| local_series_0016 | magistral-small | local-llamacpp-hip | llama.cpp-hip b101 | 8192 | open-grammar | 139 | 51.8% | supported_measurement | ok | False | 114.0s |
| local_series_0016 | magistral-small | local-llamacpp-hip | llama.cpp-hip b101 | 8192 | oracle-free | 139 | 58.3% | supported_measurement | ok | False | 114.0s |
| local_series_0016 | magistral-small | local-llamacpp-hip | llama.cpp-hip b101 | 8192 | oracle-grammar | 139 | 66.2% | supported_measurement | ok | False | 114.0s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | open-free | 139 | 61.2% | exploratory | ok | False | 1382.5s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | open-grammar | 139 | 59.0% | exploratory | ok | False | 1382.5s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | oracle-free | 139 | 77.0% | exploratory | ok | False | 1382.5s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | oracle-grammar | 139 | 79.1% | exploratory | ok | False | 1382.5s |
| local_series_053 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | open-free | 162 | 47.5% | supported_measurement | ok | False | 135.1s |
| local_series_053 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | open-grammar | 162 | 46.3% | supported_measurement | ok | False | 135.1s |
| local_series_053 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | oracle-free | 162 | 51.9% | supported_measurement | ok | False | 135.1s |
| local_series_053 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | oracle-grammar | 162 | 51.2% | supported_measurement | ok | False | 135.1s |

## joint_scene

| book | model | env | backend | ctx | arm | n | acc | evidence | valid | dirty | elapsed |
|---|---|---|---|---:|---|---:|---:|---|---|---|---:|
| local_series_0103 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | independent | 400 | 71.5% | exploratory | ok | False | 2149.6s |
| local_series_0103 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | joint-chrono | 400 | 63.2% | exploratory | ok | False | 2149.6s |
| local_series_0103 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | joint-shuffled | 400 | 47.8% | exploratory | ok | False | 2149.6s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | independent | 400 | 60.5% | historical_only | ok | False | 498.9s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | joint-chrono | 400 | 57.0% | historical_only | ok | False | 498.9s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | joint-shuffled | 400 | 50.2% | historical_only | ok | False | 498.9s |
| local_tag_04 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | independent | 99 | 76.8% | exploratory | ok | False | 957.2s |
| local_tag_04 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | joint-chrono | 99 | 66.7% | exploratory | ok | False | 957.2s |
| local_tag_04 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | joint-shuffled | 99 | 58.6% | exploratory | ok | False | 957.2s |
| local_tag_04 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | independent | 99 | 61.6% | supported_measurement | ok | False | 199.5s |
| local_tag_04 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | joint-chrono | 99 | 54.5% | supported_measurement | ok | False | 199.5s |
| local_tag_04 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | joint-shuffled | 99 | 54.5% | supported_measurement | ok | False | 199.5s |
| local_series_0016 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | independent | 139 | 59.7% | exploratory | ok | False | 996.8s |
| local_series_0016 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | joint-chrono | 139 | 58.3% | exploratory | ok | False | 996.8s |
| local_series_0016 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | joint-shuffled | 139 | 43.9% | exploratory | ok | False | 996.8s |
| local_series_0016 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | independent | 139 | 51.8% | historical_only | ok | False | 213.6s |
| local_series_0016 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | joint-chrono | 139 | 47.5% | historical_only | ok | False | 213.6s |
| local_series_0016 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | joint-shuffled | 139 | 48.9% | historical_only | ok | False | 213.6s |
| local_series_053 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | independent | 162 | 59.3% | exploratory | ok | False | 1996.3s |
| local_series_053 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | joint-chrono | 162 | 69.8% | exploratory | ok | False | 1996.3s |
| local_series_053 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | joint-shuffled | 162 | 43.8% | exploratory | ok | False | 1996.3s |
| local_series_053 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | independent | 162 | 48.8% | historical_only | ok | False | 538.3s |
| local_series_053 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | joint-chrono | 162 | 45.7% | historical_only | ok | False | 538.3s |
| local_series_053 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | joint-shuffled | 162 | 45.7% | historical_only | ok | False | 538.3s |

## lora_serving_eval

| book | model | env | backend | ctx | arm | n | acc | evidence | valid | dirty | elapsed |
|---|---|---|---|---:|---|---:|---:|---|---|---|---:|
| local_series_0103 | deepseek-v4-pro | local-lmstudio | lmstudio | 131072 | base | 385 | 96.6% | exploratory | ok | True | 13648.7s |
| local_series_0103 | deepseek-v4-pro | local-lmstudio | lmstudio | 131072 | base | 385 | 92.5% | exploratory | ok | True | 1196.6s |
| local_series_0103 | deepseek-v4-pro | local-lmstudio | lmstudio | 131072 | base | 385 | 93.8% | exploratory | ok | True | 1160.4s |
| local_series_0103 | deepseek-v4-pro | local-lmstudio | lmstudio | 131072 | base | 385 | 96.9% | exploratory | ok | True | 1327.3s |
| local_series_0103 | deepseek-v4-pro | local-lmstudio | lmstudio | 131072 | base | 385 | 95.3% | exploratory | ok | True | 1104.2s |
| local_series_0103 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 385 | 54.0% | exploratory | ok | False | 4477.1s |
| local_series_0103 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 385 | 54.0% | exploratory | ok | False | 3830.8s |
| local_series_0103 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 385 | 57.1% | exploratory | ok | False | 7068.1s |
| local_series_0103 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 385 | 55.6% | exploratory | ok | False | 3694.4s |
| local_series_0103 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 385 | 54.0% | exploratory | ok | False | 3952.2s |
| local_series_0103 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 385 | 54.0% | exploratory | ok | False | 3702.3s |
| local_series_0103 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 385 | 54.0% | exploratory | ok | False | 4969.2s |
| local_series_0103 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 385 | 54.0% | exploratory | ok | False | 3704.9s |
| local_series_0103 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 385 | 54.0% | exploratory | ok | False | 3744.4s |
| local_series_0103 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 385 | 54.0% | exploratory | ok | False | 3671.6s |
| local_series_0103 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 385 | 54.0% | exploratory | ok | False | 5767.7s |
| local_series_0103 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 385 | 54.0% | exploratory | ok | False | 3501.2s |
| local_series_0103 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 385 | 54.0% | exploratory | ok | False | 4968.9s |
| local_series_0103 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 385 | 54.0% | exploratory | ok | False | 4924.9s |
| local_series_0103 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 385 | 56.6% | exploratory | ok | False | 4477.1s |
| local_series_0103 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 385 | 51.9% | exploratory | ok | False | 3830.8s |
| local_series_0103 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 385 | 67.3% | exploratory | ok | False | 7068.1s |
| local_series_0103 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 385 | 67.0% | exploratory | ok | False | 3694.4s |
| local_series_0103 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 385 | 59.7% | exploratory | ok | False | 3952.2s |
| local_series_0103 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 385 | 68.6% | exploratory | ok | False | 3702.3s |
| local_series_0103 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 385 | 62.9% | exploratory | ok | False | 4969.2s |
| local_series_0103 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 385 | 64.7% | exploratory | ok | False | 3704.9s |
| local_series_0103 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 385 | 67.3% | exploratory | ok | False | 3744.4s |
| local_series_0103 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 385 | 63.6% | exploratory | ok | False | 3671.6s |
| local_series_0103 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 385 | 69.9% | exploratory | ok | False | 5767.7s |
| local_series_0103 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 385 | 62.6% | exploratory | ok | False | 3501.2s |
| local_series_0103 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 385 | 67.5% | exploratory | ok | False | 4968.9s |
| local_series_0103 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 385 | 68.1% | exploratory | ok | False | 4924.9s |
| local_series_0103 | gemma4-12b-w25 | local-lmstudio | lmstudio | 16384 | base | 66 | 95.5% | exploratory | ok | True | 2343.0s |
| local_series_0103 | gemma4-12b-w25 | local-lmstudio | lmstudio | 16384 | lora | 66 | 97.0% | exploratory | ok | True | 2343.0s |
| local_series_0103 | gemma4-e2b-w25 | local-lmstudio | lmstudio | 16384 | base | 66 | 10.6% | exploratory | ok | True | 1287.6s |
| local_series_0103 | gemma4-e2b-w25 | local-lmstudio | lmstudio | 16384 | lora | 66 | 78.8% | exploratory | ok | True | 1287.6s |
| local_series_0103 | gemma4-e4b-w25 | local-lmstudio | lmstudio | 16384 | base | 66 | 59.1% | exploratory | ok | True | 1388.0s |
| local_series_0103 | gemma4-e4b-w25 | local-lmstudio | lmstudio | 16384 | lora | 66 | 65.2% | exploratory | ok | True | 1388.0s |
| local_series_0103 | muse-base | local-lmstudio | lmstudio | 32768 | base | 385 | 86.8% | historical_only | ok | False | 13601.5s |
| local_series_0103 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 385 | 58.4% | exploratory | ok | False | 12824.3s |
| local_series_0103 | muse-glimmer-30b | local-lmstudio | lmstudio | 16384 | base | 385 | 86.2% | supported_measurement | ok | False | 4501.0s |
| local_series_0103 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 385 | 83.6% | historical_only | ok | False | 19563.9s |
| local_series_0103 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 385 | 83.9% | exploratory | ok | True | 13009.6s |
| local_series_0103 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 385 | 58.7% | exploratory | ok | False | 1920.1s |
| local_series_0103 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 385 | 58.4% | exploratory | ok | False | 1195.4s |
| local_series_0103 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 385 | 58.7% | exploratory | ok | False | 1237.3s |
| local_series_0103 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 385 | 58.4% | exploratory | ok | False | 5076.0s |
| local_series_0103 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 385 | 89.4% | exploratory | ok | False | 21870.9s |
| local_series_0103 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 385 | 58.4% | exploratory | ok | False | 1112.6s |
| local_series_0103 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 385 | 58.7% | exploratory | ok | False | 26074.1s |
| local_series_0103 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 385 | 86.0% | exploratory | ok | True | 16857.1s |
| local_series_0103 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 385 | 58.4% | exploratory | ok | False | 1176.3s |
| local_series_0103 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 385 | 86.0% | exploratory | ok | True | 13113.3s |
| local_series_0103 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 385 | 58.4% | exploratory | ok | False | 8360.7s |
| local_series_0103 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 385 | 81.8% | exploratory | ok | True | 16603.3s |
| local_series_0103 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 385 | 83.4% | exploratory | ok | True | 19078.9s |
| local_series_0103 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 385 | 90.4% | exploratory | ok | True | 670.6s |
| local_series_0103 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 385 | 82.3% | exploratory | ok | True | 15289.0s |
| local_series_0103 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 385 | 91.4% | exploratory | ok | True | 13428.7s |
| local_series_0103 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 385 | 91.4% | exploratory | ok | True | 16770.1s |
| local_series_0103 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 385 | 89.9% | exploratory | ok | True | 14716.5s |
| local_series_0103 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 385 | 89.6% | exploratory | ok | True | 17959.2s |
| local_series_0103 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | lora | 385 | 0.0% | exploratory | ok | False | 12824.3s |
| local_series_0103 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | lora | 385 | 0.0% | exploratory | ok | False | 1920.1s |
| local_series_0103 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | lora | 385 | 65.5% | exploratory | ok | False | 1195.4s |
| local_series_0103 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | lora | 385 | 70.6% | exploratory | ok | False | 1237.3s |
| local_series_0103 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | lora | 385 | 55.3% | exploratory | ok | False | 5076.0s |
| local_series_0103 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | lora | 385 | 84.7% | exploratory | ok | False | 21870.9s |
| local_series_0103 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | lora | 385 | 69.1% | exploratory | ok | False | 1112.6s |
| local_series_0103 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | lora | 385 | 0.0% | exploratory | ok | False | 26074.1s |
| local_series_0103 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | lora | 385 | 86.8% | exploratory | ok | True | 16857.1s |
| local_series_0103 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | lora | 385 | 73.0% | exploratory | ok | False | 1176.3s |
| local_series_0103 | muse-spec | local-lmstudio | lmstudio | 32768 | base | 66 | 98.5% | exploratory | ok | True | 1274.2s |
| local_series_0103 | muse-w25b-iq2xxs-nani | local-lmstudio | lmstudio | 32768 | base | 66 | 13.6% | exploratory | ok | True | 48745.6s |
| local_series_0103 | muse-w25b-iq2xxs-nani | local-lmstudio | lmstudio | 32768 | lora | 66 | 84.8% | exploratory | ok | True | 48745.6s |
| local_series_0103 | muse-w25b-iq3m | local-lmstudio | lmstudio | 32768 | base | 66 | 97.0% | exploratory | ok | True | 7426.9s |
| local_series_0103 | muse-w25b-iq3m | local-lmstudio | lmstudio | 32768 | lora | 66 | 97.0% | exploratory | ok | True | 7426.9s |
| local_series_0103 | muse-w25b-iq3xxs | local-lmstudio | lmstudio | 32768 | base | 66 | 92.4% | exploratory | ok | False | 6174.6s |
| local_series_0103 | muse-w25b-iq3xxs | local-lmstudio | lmstudio | 32768 | base | 66 | 87.9% | exploratory | ok | True | 12795.6s |
| local_series_0103 | muse-w25b-iq3xxs | local-lmstudio | lmstudio | 32768 | lora | 66 | 95.5% | exploratory | ok | False | 6174.6s |
| local_series_0103 | muse-w25b-iq3xxs | local-lmstudio | lmstudio | 32768 | lora | 66 | 95.5% | exploratory | ok | True | 12795.6s |
| local_series_0103 | muse-w25b-q3kxl | local-lmstudio | lmstudio | 32768 | base | 66 | 97.0% | exploratory | ok | True | 6343.7s |
| local_series_0103 | muse-w25b-q3kxl | local-lmstudio | lmstudio | 32768 | base | 66 | 97.0% | exploratory | ok | True | 4336.0s |
| local_series_0103 | muse-w25b-q3kxl | local-lmstudio | lmstudio | 32768 | lora | 66 | 92.4% | exploratory | ok | True | 6343.7s |
| local_series_0103 | muse-w25b-q3kxl | local-lmstudio | lmstudio | 32768 | lora | 66 | 92.4% | exploratory | ok | True | 4336.0s |
| local_series_0103 | muse-w25b-q4km | local-lmstudio | lmstudio | 32768 | base | 66 | 95.5% | exploratory | ok | True | 8411.5s |
| local_series_0103 | muse-w25b-q4km | local-lmstudio | lmstudio | 32768 | base | 66 | 95.5% | exploratory | ok | True | 4337.0s |
| local_series_0103 | muse-w25b-q4km | local-lmstudio | lmstudio | 32768 | lora | 66 | 90.9% | exploratory | ok | True | 8411.5s |
| local_series_0103 | muse-w25b-q4km | local-lmstudio | lmstudio | 32768 | lora | 66 | 90.9% | exploratory | ok | True | 4337.0s |
| local_series_0103 | qwen3-14b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda | 32768 | base | 385 | 64.4% | exploratory | ok | False | 6206.6s |
| local_series_0103 | qwen3-14b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda | 32768 | base | 385 | 64.4% | exploratory | ok | False | 2253.6s |
| local_series_0103 | qwen3-14b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda | 32768 | base | 385 | 64.4% | exploratory | ok | False | 1984.6s |
| local_series_0103 | qwen3-14b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda | 32768 | base | 385 | 64.4% | exploratory | ok | False | 1929.7s |
| local_series_0103 | qwen3-14b | local-ROCm | ROCm | 32768 | base | 385 | 63.6% | exploratory | ok | False | 4494.5s |
| local_series_0103 | qwen3-14b | local-ROCm | ROCm | 32768 | base | 385 | 63.6% | exploratory | ok | False | 6000.3s |
| local_series_0103 | qwen3-14b | local-ROCm | ROCm | 32768 | base | 385 | 63.6% | exploratory | ok | False | 4544.9s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | base | 385 | 79.7% | exploratory | ok | True | 28194.5s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 385 | 64.4% | exploratory | ok | False | 3920.5s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 385 | 72.7% | historical_only | ok | False | 3249.8s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 385 | 74.5% | exploratory | ok | True | 2917.6s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 385 | 71.9% | exploratory | ok | True | 2126.7s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 385 | 72.7% | exploratory | ok | False | 2056.0s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 385 | 74.0% | historical_only | ok | False | 4753.2s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 385 | 74.0% | historical_only | ok | False | 5938.9s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 385 | 74.0% | historical_only | ok | False | 4793.0s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 385 | 53.8% | exploratory | ok | False | 1193.2s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 385 | 53.8% | exploratory | ok | False | 1554.1s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 385 | 82.3% | exploratory | ok | True | 7365.8s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 385 | 77.4% | exploratory | ok | True | 2441.2s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 385 | 83.4% | exploratory | ok | True | 7460.2s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 385 | 80.8% | exploratory | ok | True | 1983.1s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 385 | 87.3% | exploratory | ok | True | 7886.9s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 385 | 83.6% | exploratory | ok | True | 8005.9s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 385 | 53.8% | exploratory | ok | False | 1573.5s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 385 | 53.8% | historical_only | ok | True | 806.9s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 385 | 72.7% | historical_only | ok | True | 5951.0s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 385 | 53.8% | exploratory | ok | False | 1361.0s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 385 | 53.8% | exploratory | ok | False | 1301.1s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 385 | 53.8% | exploratory | ok | False | 1320.8s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 385 | 74.0% | historical_only | ok | False | 4835.2s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 385 | 70.4% | supported_measurement | ok | False | 5221.2s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 385 | 76.4% | exploratory | ok | True | 26158.1s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 385 | 76.9% | exploratory | ok | True | 11599.6s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 385 | 74.0% | historical_only | ok | False | 5573.5s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 385 | 74.0% | historical_only | ok | False | 5180.3s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 385 | 74.0% | historical_only | ok | False | 5428.7s |
| local_series_0103 | qwen3-14b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda | 32768 | lora | 385 | 75.8% | exploratory | ok | False | 6206.6s |
| local_series_0103 | qwen3-14b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda | 32768 | lora | 385 | 68.1% | exploratory | ok | False | 2253.6s |
| local_series_0103 | qwen3-14b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda | 32768 | lora | 385 | 72.7% | exploratory | ok | False | 1984.6s |
| local_series_0103 | qwen3-14b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda | 32768 | lora | 385 | 76.6% | exploratory | ok | False | 1929.7s |
| local_series_0103 | qwen3-14b | local-ROCm | ROCm | 32768 | lora | 385 | 78.4% | exploratory | ok | False | 4494.5s |
| local_series_0103 | qwen3-14b | local-ROCm | ROCm | 32768 | lora | 385 | 72.5% | exploratory | ok | False | 6000.3s |
| local_series_0103 | qwen3-14b | local-ROCm | ROCm | 32768 | lora | 385 | 77.9% | exploratory | ok | False | 4544.9s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | lora | 385 | 83.9% | exploratory | ok | True | 28194.5s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 385 | 80.3% | exploratory | ok | False | 3920.5s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 385 | 68.8% | historical_only | ok | False | 4753.2s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 385 | 73.2% | historical_only | ok | False | 5938.9s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 385 | 74.5% | historical_only | ok | False | 4793.0s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 385 | 63.1% | exploratory | ok | False | 1193.2s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 385 | 68.1% | exploratory | ok | False | 1554.1s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 385 | 74.0% | exploratory | ok | False | 1573.5s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 385 | 74.5% | historical_only | ok | True | 806.9s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 385 | 82.6% | historical_only | ok | True | 5951.0s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 385 | 73.5% | exploratory | ok | False | 1361.0s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 385 | 68.3% | exploratory | ok | False | 1301.1s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 385 | 68.8% | exploratory | ok | False | 1320.8s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 385 | 83.9% | historical_only | ok | False | 4835.2s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 385 | 83.1% | supported_measurement | ok | False | 5221.2s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 385 | 82.6% | exploratory | ok | True | 26158.1s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 385 | 81.6% | exploratory | ok | True | 11599.6s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 385 | 79.0% | historical_only | ok | False | 5573.5s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 385 | 79.0% | historical_only | ok | False | 5180.3s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 385 | 82.1% | historical_only | ok | False | 5428.7s |
| local_series_0103 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 385 | 69.1% | exploratory | ok | False | 4352.7s |
| local_series_0103 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 385 | 72.5% | exploratory | ok | False | 4352.7s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 8192 | base | 385 | 63.4% | historical_only | ok | False | 3355.9s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | base | 385 | 63.6% | exploratory | ok | True | 1456.9s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | base | 385 | 63.6% | exploratory | ok | True | 1799.3s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | base | 385 | 63.6% | exploratory | ok | True | 1441.2s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | lora | 385 | 78.4% | exploratory | ok | True | 1456.9s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | lora | 385 | 72.5% | exploratory | ok | True | 1799.3s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | lora | 385 | 77.9% | exploratory | ok | True | 1441.2s |
| local_series_0103 | qwen3-30b-a3b | local-lmstudio | lmstudio | 32768 | base | 385 | 70.9% | exploratory | ok | True | 1052.5s |
| local_series_0103 | qwen3-30b-a3b | local-lmstudio | lmstudio | 32768 | base | 385 | 86.2% | exploratory | ok | True | 6665.4s |
| local_series_0103 | qwen3-30b-a3b | local-lmstudio | lmstudio | 32768 | base | 385 | 71.2% | exploratory | ok | True | 7129.7s |
| local_series_0103 | qwen3-8b | local-lmstudio | lmstudio | 32768 | base | 385 | 70.1% | exploratory | ok | True | 5048.9s |
| local_series_0103 | qwen3-8b | local-lmstudio | lmstudio | 32768 | base | 385 | 77.9% | exploratory | ok | False | 6088.0s |
| local_series_0103 | qwen3-8b | local-lmstudio | lmstudio | 32768 | base | 385 | 77.9% | exploratory | ok | True | 4812.8s |
| local_series_0103 | qwen3-8b | local-lmstudio | lmstudio | 32768 | base | 385 | 80.8% | exploratory | ok | False | 5801.0s |
| local_series_0103 | qwen3-8b | local-lmstudio | lmstudio | 32768 | base | 385 | 78.4% | exploratory | ok | False | 6099.8s |
| local_series_0103 | qwen3.5-9b | local-lmstudio | lmstudio | 32768 | base | 385 | 73.5% | exploratory | ok | True | 6823.0s |
| local_series_0103 | qwen3.5-9b | local-lmstudio | lmstudio | 32768 | base | 385 | 77.9% | exploratory | ok | False | 6994.6s |
| local_series_0103 | qwen3.5-9b | local-lmstudio | lmstudio | 32768 | base | 385 | 82.6% | exploratory | ok | True | 6378.9s |
| local_series_0103 | qwen3.5-9b | local-lmstudio | lmstudio | 32768 | base | 385 | 83.6% | exploratory | ok | False | 6555.4s |
| local_series_0103 | qwen3.5-9b | local-lmstudio | lmstudio | 32768 | base | 385 | 81.3% | exploratory | ok | False | 7804.8s |
| local_series_0103 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 385 | 85.5% | exploratory | ok | True | 4316.6s |
| local_series_0103 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 385 | 87.8% | exploratory | ok | True | 14974.4s |
| local_series_0103 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 385 | 87.8% | exploratory | ok | True | 3300.4s |
| local_series_0103 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 385 | 91.4% | exploratory | ok | True | 15040.2s |
| local_series_0103 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 385 | 91.7% | exploratory | ok | True | 7207.3s |
| local_series_0103 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 385 | 91.2% | exploratory | ok | True | 14630.6s |
| local_series_0103 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 385 | 91.4% | exploratory | ok | True | 6489.7s |
| local_series_0103 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 385 | 90.6% | exploratory | ok | True | 15843.8s |
| local_series_0103 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 385 | 88.3% | exploratory | ok | True | 7006.5s |
| local_series_0103 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 385 | 90.4% | exploratory | ok | True | 6296.2s |
| local_series_0103 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 385 | 91.7% | exploratory | ok | True | 590.8s |
| local_series_0103 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 385 | 88.1% | exploratory | ok | True | 6319.6s |
| local_series_0103 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | lora | 385 | 90.4% | exploratory | ok | True | 4316.6s |
| local_series_0103 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | lora | 385 | 90.4% | exploratory | ok | True | 14974.4s |
| local_series_0103 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | lora | 385 | 90.6% | exploratory | ok | True | 15040.2s |
| local_series_0103 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | lora | 385 | 92.2% | exploratory | ok | True | 14630.6s |
| local_series_0103 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | lora | 385 | 91.7% | exploratory | ok | True | 15843.8s |
| local_series_0103 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 385 | 85.5% | exploratory | ok | True | 21237.6s |
| local_series_0103 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 385 | 85.5% | exploratory | ok | True | 10995.8s |
| local_series_0103 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 385 | 88.8% | exploratory | ok | True | 25507.1s |
| local_series_0103 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 385 | 88.8% | exploratory | ok | True | 13155.7s |
| local_series_0103 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 385 | 90.9% | exploratory | ok | True | 9660.9s |
| local_series_0103 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 385 | 92.2% | exploratory | ok | True | 28193.4s |
| local_series_0103 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 385 | 87.5% | exploratory | ok | True | 4931.5s |
| local_series_0103 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 385 | 94.3% | exploratory | ok | True | 11077.1s |
| local_series_0103 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 385 | 92.2% | exploratory | ok | True | 13770.4s |
| local_series_0103 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 385 | 90.9% | exploratory | ok | True | 14251.6s |
| local_series_0103 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 385 | 90.1% | exploratory | ok | True | 21237.6s |
| local_series_0103 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 385 | 94.0% | exploratory | ok | True | 25507.1s |
| local_series_0103 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 385 | 93.8% | exploratory | ok | True | 9660.9s |
| local_series_0103 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 385 | 93.8% | exploratory | ok | True | 28193.4s |
| local_series_0103 | qwen38-27b-q4km | local-CUDA | CUDA | 32768 | base | 385 | 88.3% | exploratory | ok | False | 9071.5s |
| local_series_0103 | qwen38-27b-q4km | local-CUDA | CUDA | 32768 | lora | 385 | 89.9% | exploratory | ok | False | 9071.5s |
| local_tag_04 | deepseek-v4-pro | local-lmstudio | lmstudio | 131072 | base | 88 | 90.9% | exploratory | ok | True | 13648.7s |
| local_tag_04 | deepseek-v4-pro | local-lmstudio | lmstudio | 131072 | base | 88 | 85.2% | exploratory | ok | True | 1196.6s |
| local_tag_04 | deepseek-v4-pro | local-lmstudio | lmstudio | 131072 | base | 88 | 84.1% | exploratory | ok | True | 1160.4s |
| local_tag_04 | deepseek-v4-pro | local-lmstudio | lmstudio | 131072 | base | 88 | 84.1% | exploratory | ok | True | 1327.3s |
| local_tag_04 | deepseek-v4-pro | local-lmstudio | lmstudio | 131072 | base | 88 | 83.0% | exploratory | ok | True | 1104.2s |
| local_tag_04 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 88 | 53.4% | exploratory | ok | False | 4477.1s |
| local_tag_04 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 88 | 53.4% | exploratory | ok | False | 3830.8s |
| local_tag_04 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 88 | 55.7% | exploratory | ok | False | 7068.1s |
| local_tag_04 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 88 | 52.3% | exploratory | ok | False | 3694.4s |
| local_tag_04 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 88 | 53.4% | exploratory | ok | False | 3952.2s |
| local_tag_04 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 88 | 53.4% | exploratory | ok | False | 3702.3s |
| local_tag_04 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 88 | 53.4% | exploratory | ok | False | 4969.2s |
| local_tag_04 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 88 | 53.4% | exploratory | ok | False | 3704.9s |
| local_tag_04 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 88 | 54.5% | exploratory | ok | False | 3744.4s |
| local_tag_04 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 88 | 53.4% | exploratory | ok | False | 3671.6s |
| local_tag_04 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 88 | 53.4% | exploratory | ok | False | 5767.7s |
| local_tag_04 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 88 | 53.4% | exploratory | ok | False | 3501.2s |
| local_tag_04 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 88 | 53.4% | exploratory | ok | False | 4968.9s |
| local_tag_04 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 88 | 53.4% | exploratory | ok | False | 4924.9s |
| local_tag_04 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 88 | 55.7% | exploratory | ok | False | 4477.1s |
| local_tag_04 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 88 | 53.4% | exploratory | ok | False | 3830.8s |
| local_tag_04 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 88 | 58.0% | exploratory | ok | False | 7068.1s |
| local_tag_04 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 88 | 58.0% | exploratory | ok | False | 3694.4s |
| local_tag_04 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 88 | 52.3% | exploratory | ok | False | 3952.2s |
| local_tag_04 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 88 | 59.1% | exploratory | ok | False | 3702.3s |
| local_tag_04 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 88 | 60.2% | exploratory | ok | False | 4969.2s |
| local_tag_04 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 88 | 58.0% | exploratory | ok | False | 3704.9s |
| local_tag_04 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 88 | 60.2% | exploratory | ok | False | 3744.4s |
| local_tag_04 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 88 | 56.8% | exploratory | ok | False | 3671.6s |
| local_tag_04 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 88 | 54.5% | exploratory | ok | False | 5767.7s |
| local_tag_04 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 88 | 58.0% | exploratory | ok | False | 3501.2s |
| local_tag_04 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 88 | 58.0% | exploratory | ok | False | 4968.9s |
| local_tag_04 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 88 | 58.0% | exploratory | ok | False | 4924.9s |
| local_tag_04 | gemma4-12b-w25 | local-lmstudio | lmstudio | 16384 | base | 31 | 77.4% | exploratory | ok | True | 2343.0s |
| local_tag_04 | gemma4-12b-w25 | local-lmstudio | lmstudio | 16384 | lora | 31 | 77.4% | exploratory | ok | True | 2343.0s |
| local_tag_04 | gemma4-e2b-w25 | local-lmstudio | lmstudio | 16384 | base | 31 | 0.0% | exploratory | ok | True | 1287.6s |
| local_tag_04 | gemma4-e2b-w25 | local-lmstudio | lmstudio | 16384 | lora | 31 | 71.0% | exploratory | ok | True | 1287.6s |
| local_tag_04 | gemma4-e4b-w25 | local-lmstudio | lmstudio | 16384 | base | 31 | 22.6% | exploratory | ok | True | 1388.0s |
| local_tag_04 | gemma4-e4b-w25 | local-lmstudio | lmstudio | 16384 | lora | 31 | 83.9% | exploratory | ok | True | 1388.0s |
| local_tag_04 | llama-3.3-70b | local-lmstudio | lmstudio | 32768 | base | 88 | 77.3% | exploratory | ok | False | 4021.8s |
| local_tag_04 | llama-4-scout | local-lmstudio | lmstudio | 32768 | base | 88 | 62.5% | exploratory | ok | False | 3282.9s |
| local_tag_04 | muse-base | local-lmstudio | lmstudio | 32768 | base | 88 | 75.0% | historical_only | ok | False | 13601.5s |
| local_tag_04 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 88 | 56.8% | exploratory | ok | False | 12824.3s |
| local_tag_04 | muse-glimmer-30b | local-lmstudio | lmstudio | 16384 | base | 88 | 71.6% | supported_measurement | ok | False | 2411.2s |
| local_tag_04 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 88 | 76.1% | historical_only | ok | False | 19563.9s |
| local_tag_04 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 88 | 76.1% | exploratory | ok | True | 13009.6s |
| local_tag_04 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 88 | 59.1% | exploratory | ok | False | 1920.1s |
| local_tag_04 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 88 | 56.8% | exploratory | ok | False | 1195.4s |
| local_tag_04 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 88 | 59.1% | exploratory | ok | False | 1237.3s |
| local_tag_04 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 88 | 56.8% | exploratory | ok | False | 5076.0s |
| local_tag_04 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 88 | 75.0% | exploratory | ok | False | 21870.9s |
| local_tag_04 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 88 | 56.8% | exploratory | ok | False | 1112.6s |
| local_tag_04 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 88 | 59.1% | exploratory | ok | False | 26074.1s |
| local_tag_04 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 88 | 73.9% | exploratory | ok | True | 16857.1s |
| local_tag_04 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 88 | 56.8% | exploratory | ok | False | 1176.3s |
| local_tag_04 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 88 | 73.9% | exploratory | ok | True | 13113.3s |
| local_tag_04 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 88 | 56.8% | exploratory | ok | False | 8360.7s |
| local_tag_04 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 88 | 73.9% | exploratory | ok | True | 16603.3s |
| local_tag_04 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 88 | 72.7% | exploratory | ok | True | 19078.9s |
| local_tag_04 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 88 | 81.8% | exploratory | ok | True | 670.6s |
| local_tag_04 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 88 | 62.5% | exploratory | ok | True | 15289.0s |
| local_tag_04 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 88 | 87.5% | exploratory | ok | True | 13428.7s |
| local_tag_04 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 88 | 80.7% | exploratory | ok | True | 16770.1s |
| local_tag_04 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 88 | 78.4% | exploratory | ok | True | 14716.5s |
| local_tag_04 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 88 | 78.4% | exploratory | ok | True | 17959.2s |
| local_tag_04 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | lora | 88 | 0.0% | exploratory | ok | False | 12824.3s |
| local_tag_04 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | lora | 88 | 0.0% | exploratory | ok | False | 1920.1s |
| local_tag_04 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | lora | 88 | 62.5% | exploratory | ok | False | 1195.4s |
| local_tag_04 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | lora | 88 | 67.0% | exploratory | ok | False | 1237.3s |
| local_tag_04 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | lora | 88 | 38.6% | exploratory | ok | False | 5076.0s |
| local_tag_04 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | lora | 88 | 70.5% | exploratory | ok | False | 21870.9s |
| local_tag_04 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | lora | 88 | 62.5% | exploratory | ok | False | 1112.6s |
| local_tag_04 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | lora | 88 | 0.0% | exploratory | ok | False | 26074.1s |
| local_tag_04 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | lora | 88 | 73.9% | exploratory | ok | True | 16857.1s |
| local_tag_04 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | lora | 88 | 67.0% | exploratory | ok | False | 1176.3s |
| local_tag_04 | muse-w25b-iq2xxs-nani | local-lmstudio | lmstudio | 32768 | base | 31 | 6.5% | exploratory | ok | True | 48745.6s |
| local_tag_04 | muse-w25b-iq2xxs-nani | local-lmstudio | lmstudio | 32768 | lora | 31 | 90.3% | exploratory | ok | True | 48745.6s |
| local_tag_04 | muse-w25b-iq3m | local-lmstudio | lmstudio | 32768 | base | 31 | 77.4% | exploratory | ok | True | 7426.9s |
| local_tag_04 | muse-w25b-iq3m | local-lmstudio | lmstudio | 32768 | lora | 31 | 90.3% | exploratory | ok | True | 7426.9s |
| local_tag_04 | muse-w25b-iq3xxs | local-lmstudio | lmstudio | 32768 | base | 31 | 83.9% | exploratory | ok | False | 6174.6s |
| local_tag_04 | muse-w25b-iq3xxs | local-lmstudio | lmstudio | 32768 | base | 31 | 87.1% | exploratory | ok | True | 12795.6s |
| local_tag_04 | muse-w25b-iq3xxs | local-lmstudio | lmstudio | 32768 | lora | 31 | 90.3% | exploratory | ok | False | 6174.6s |
| local_tag_04 | muse-w25b-iq3xxs | local-lmstudio | lmstudio | 32768 | lora | 31 | 90.3% | exploratory | ok | True | 12795.6s |
| local_tag_04 | muse-w25b-q3kxl | local-lmstudio | lmstudio | 32768 | base | 31 | 80.6% | exploratory | ok | True | 6343.7s |
| local_tag_04 | muse-w25b-q3kxl | local-lmstudio | lmstudio | 32768 | base | 31 | 83.9% | exploratory | ok | True | 4336.0s |
| local_tag_04 | muse-w25b-q3kxl | local-lmstudio | lmstudio | 32768 | lora | 31 | 87.1% | exploratory | ok | True | 6343.7s |
| local_tag_04 | muse-w25b-q3kxl | local-lmstudio | lmstudio | 32768 | lora | 31 | 87.1% | exploratory | ok | True | 4336.0s |
| local_tag_04 | muse-w25b-q4km | local-lmstudio | lmstudio | 32768 | base | 31 | 87.1% | exploratory | ok | True | 8411.5s |
| local_tag_04 | muse-w25b-q4km | local-lmstudio | lmstudio | 32768 | base | 31 | 87.1% | exploratory | ok | True | 4337.0s |
| local_tag_04 | muse-w25b-q4km | local-lmstudio | lmstudio | 32768 | lora | 31 | 90.3% | exploratory | ok | True | 8411.5s |
| local_tag_04 | muse-w25b-q4km | local-lmstudio | lmstudio | 32768 | lora | 31 | 90.3% | exploratory | ok | True | 4337.0s |
| local_tag_04 | qwen3-14b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda | 32768 | base | 92 | 70.7% | exploratory | ok | False | 6206.6s |
| local_tag_04 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | base | 92 | 73.9% | exploratory | ok | False | 19529.9s |
| local_tag_04 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 88 | 65.9% | historical_only | ok | False | 3249.8s |
| local_tag_04 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 88 | 69.3% | exploratory | ok | True | 2917.6s |
| local_tag_04 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 88 | 67.0% | exploratory | ok | True | 2126.7s |
| local_tag_04 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 88 | 72.7% | exploratory | ok | False | 2056.0s |
| local_tag_04 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 88 | 65.9% | historical_only | ok | False | 4753.2s |
| local_tag_04 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 88 | 65.9% | historical_only | ok | False | 5938.9s |
| local_tag_04 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 88 | 65.9% | historical_only | ok | False | 4793.0s |
| local_tag_04 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 88 | 53.4% | exploratory | ok | False | 1193.2s |
| local_tag_04 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 88 | 53.4% | exploratory | ok | False | 1554.1s |
| local_tag_04 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 88 | 77.3% | exploratory | ok | True | 7365.8s |
| local_tag_04 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 88 | 71.6% | exploratory | ok | True | 2441.2s |
| local_tag_04 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 88 | 78.4% | exploratory | ok | True | 7460.2s |
| local_tag_04 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 88 | 79.5% | exploratory | ok | True | 1983.1s |
| local_tag_04 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 88 | 81.8% | exploratory | ok | True | 7886.9s |
| local_tag_04 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 88 | 77.3% | exploratory | ok | True | 8005.9s |
| local_tag_04 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 88 | 53.4% | exploratory | ok | False | 1573.5s |
| local_tag_04 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 88 | 53.4% | historical_only | ok | True | 806.9s |
| local_tag_04 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 88 | 65.9% | historical_only | ok | True | 5951.0s |
| local_tag_04 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 88 | 53.4% | exploratory | ok | False | 1361.0s |
| local_tag_04 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 88 | 53.4% | exploratory | ok | False | 1301.1s |
| local_tag_04 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 88 | 53.4% | exploratory | ok | False | 1320.8s |
| local_tag_04 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 88 | 65.9% | historical_only | ok | False | 4835.2s |
| local_tag_04 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 88 | 68.2% | supported_measurement | ok | False | 3290.9s |
| local_tag_04 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 88 | 69.3% | exploratory | ok | True | 26158.1s |
| local_tag_04 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 88 | 63.6% | exploratory | ok | True | 11599.6s |
| local_tag_04 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 88 | 65.9% | historical_only | ok | False | 5573.5s |
| local_tag_04 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 88 | 65.9% | historical_only | ok | False | 5180.3s |
| local_tag_04 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 88 | 65.9% | historical_only | ok | False | 5428.7s |
| local_tag_04 | qwen3-14b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda | 32768 | lora | 92 | 67.4% | exploratory | ok | False | 6206.6s |
| local_tag_04 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | lora | 92 | 81.5% | exploratory | ok | False | 19529.9s |
| local_tag_04 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 88 | 56.8% | historical_only | ok | False | 4753.2s |
| local_tag_04 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 88 | 67.0% | historical_only | ok | False | 5938.9s |
| local_tag_04 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 88 | 58.0% | historical_only | ok | False | 4793.0s |
| local_tag_04 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 88 | 55.7% | exploratory | ok | False | 1193.2s |
| local_tag_04 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 88 | 61.4% | exploratory | ok | False | 1554.1s |
| local_tag_04 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 88 | 59.1% | exploratory | ok | False | 1573.5s |
| local_tag_04 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 88 | 58.0% | historical_only | ok | True | 806.9s |
| local_tag_04 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 88 | 65.9% | historical_only | ok | True | 5951.0s |
| local_tag_04 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 88 | 62.5% | exploratory | ok | False | 1361.0s |
| local_tag_04 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 88 | 54.5% | exploratory | ok | False | 1301.1s |
| local_tag_04 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 88 | 58.0% | exploratory | ok | False | 1320.8s |
| local_tag_04 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 88 | 70.5% | historical_only | ok | False | 4835.2s |
| local_tag_04 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 88 | 71.6% | supported_measurement | ok | False | 3290.9s |
| local_tag_04 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 88 | 70.5% | exploratory | ok | True | 26158.1s |
| local_tag_04 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 88 | 65.9% | exploratory | ok | True | 11599.6s |
| local_tag_04 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 88 | 73.9% | historical_only | ok | False | 5573.5s |
| local_tag_04 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 88 | 73.9% | historical_only | ok | False | 5180.3s |
| local_tag_04 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 88 | 65.9% | historical_only | ok | False | 5428.7s |
| local_tag_04 | qwen3.6-27b | local-CUDA | CUDA | 32768 | base | 88 | 73.9% | exploratory | ok | False | 2690.7s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 88 | 75.0% | exploratory | ok | False | 22071.6s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 88 | 75.0% | exploratory | ok | False | 23705.1s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 88 | 71.6% | exploratory | ok | False | 13622.6s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 88 | 73.9% | exploratory | ok | False | 7329.5s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 88 | 59.1% | exploratory | ok | False | 4352.7s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 88 | 72.7% | exploratory | ok | False | 18441.5s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 88 | 76.1% | exploratory | ok | False | 6147.6s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 88 | 71.6% | exploratory | ok | False | 4068.2s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 88 | 71.6% | exploratory | ok | False | 3350.4s |
| local_tag_04 | qwen3.8-27b | local-CUDA | CUDA | 32768 | base | 88 | 73.9% | exploratory | ok | False | 2684.0s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 88 | 69.3% | exploratory | ok | False | 20538.5s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 88 | 64.8% | exploratory | ok | False | 24066.6s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 88 | 72.7% | exploratory | ok | False | 23059.2s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base-contract | 88 | 0.0% | exploratory | ok | False | 22071.6s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base-contract | 88 | 0.0% | exploratory | ok | False | 23705.1s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base-contract | 88 | 0.0% | exploratory | ok | False | 13622.6s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base-contract | 88 | 0.0% | exploratory | ok | False | 18441.5s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base-contract | 88 | 0.0% | exploratory | ok | False | 4068.2s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base-contract | 88 | 0.0% | exploratory | ok | False | 3350.4s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base-contract | 88 | 0.0% | exploratory | ok | False | 20538.5s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base-contract | 88 | 0.0% | exploratory | ok | False | 24066.6s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 88 | 76.1% | exploratory | ok | False | 22071.6s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 88 | 72.7% | exploratory | ok | False | 23705.1s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 88 | 76.1% | exploratory | ok | False | 13622.6s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 88 | 72.7% | exploratory | ok | False | 7329.5s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 88 | 61.4% | exploratory | ok | False | 4352.7s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 88 | 72.7% | exploratory | ok | False | 18441.5s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 88 | 73.9% | exploratory | ok | False | 6147.6s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 88 | 76.1% | exploratory | ok | False | 4068.2s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 88 | 76.1% | exploratory | ok | False | 3350.4s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 88 | 71.6% | exploratory | ok | False | 20538.5s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 88 | 67.0% | exploratory | ok | False | 24066.6s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 88 | 72.7% | exploratory | ok | False | 23059.2s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora-contract | 88 | 0.0% | exploratory | ok | False | 22071.6s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora-contract | 88 | 0.0% | exploratory | ok | False | 23705.1s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora-contract | 88 | 0.0% | exploratory | ok | False | 13622.6s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora-contract | 88 | 0.0% | exploratory | ok | False | 18441.5s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora-contract | 88 | 0.0% | exploratory | ok | False | 4068.2s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora-contract | 88 | 0.0% | exploratory | ok | False | 3350.4s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora-contract | 88 | 0.0% | exploratory | ok | False | 20538.5s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora-contract | 88 | 0.0% | exploratory | ok | False | 24066.6s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale025 | 88 | 75.0% | exploratory | ok | False | 22071.6s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale025 | 88 | 75.0% | exploratory | ok | False | 23705.1s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale025 | 88 | 72.7% | exploratory | ok | False | 13622.6s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale025 | 88 | 75.0% | exploratory | ok | False | 18441.5s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale025 | 88 | 72.7% | exploratory | ok | False | 4068.2s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale025 | 88 | 72.7% | exploratory | ok | False | 3350.4s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale025 | 88 | 70.5% | exploratory | ok | False | 20538.5s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale025 | 88 | 68.2% | exploratory | ok | False | 24066.6s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale050 | 88 | 75.0% | exploratory | ok | False | 22071.6s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale050 | 88 | 77.3% | exploratory | ok | False | 23705.1s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale050 | 88 | 72.7% | exploratory | ok | False | 13622.6s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale050 | 88 | 75.0% | exploratory | ok | False | 18441.5s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale050 | 88 | 72.7% | exploratory | ok | False | 4068.2s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale050 | 88 | 72.7% | exploratory | ok | False | 3350.4s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale050 | 88 | 72.7% | exploratory | ok | False | 20538.5s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale050 | 88 | 67.0% | exploratory | ok | False | 24066.6s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale075 | 88 | 77.3% | exploratory | ok | False | 22071.6s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale075 | 88 | 77.3% | exploratory | ok | False | 23705.1s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale075 | 88 | 75.0% | exploratory | ok | False | 13622.6s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale075 | 88 | 72.7% | exploratory | ok | False | 18441.5s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale075 | 88 | 75.0% | exploratory | ok | False | 4068.2s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale075 | 88 | 75.0% | exploratory | ok | False | 3350.4s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale075 | 88 | 72.7% | exploratory | ok | False | 20538.5s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale075 | 88 | 68.2% | exploratory | ok | False | 24066.6s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | tuned-gold-guaranteed | 88 | 75.0% | exploratory | ok | False | 23059.2s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | tuned-open | 88 | 43.2% | exploratory | ok | False | 23059.2s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | tuned-reversed | 88 | 73.9% | exploratory | ok | False | 23059.2s |
| local_tag_04 | qwen3-14b | local-lmstudio | lmstudio | 8192 | base | 88 | 59.1% | historical_only | ok | False | 3355.9s |
| local_tag_04 | qwen3-30b-a3b | local-lmstudio | lmstudio | 32768 | base | 88 | 69.3% | exploratory | ok | True | 1052.5s |
| local_tag_04 | qwen3-30b-a3b | local-lmstudio | lmstudio | 32768 | base | 88 | 75.0% | exploratory | ok | True | 6665.4s |
| local_tag_04 | qwen3-30b-a3b | local-lmstudio | lmstudio | 32768 | base | 88 | 72.7% | exploratory | ok | True | 7129.7s |
| local_tag_04 | qwen3-8b | local-lmstudio | lmstudio | 32768 | base | 88 | 68.2% | exploratory | ok | True | 5048.9s |
| local_tag_04 | qwen3-8b | local-lmstudio | lmstudio | 32768 | base | 88 | 76.1% | exploratory | ok | False | 6088.0s |
| local_tag_04 | qwen3-8b | local-lmstudio | lmstudio | 32768 | base | 88 | 71.6% | exploratory | ok | True | 4812.8s |
| local_tag_04 | qwen3-8b | local-lmstudio | lmstudio | 32768 | base | 88 | 75.0% | exploratory | ok | False | 5801.0s |
| local_tag_04 | qwen3-8b | local-lmstudio | lmstudio | 32768 | base | 88 | 72.7% | exploratory | ok | False | 6099.8s |
| local_tag_04 | qwen3.5-9b | local-lmstudio | lmstudio | 32768 | base | 88 | 68.2% | exploratory | ok | True | 6823.0s |
| local_tag_04 | qwen3.5-9b | local-lmstudio | lmstudio | 32768 | base | 88 | 72.7% | exploratory | ok | False | 6994.6s |
| local_tag_04 | qwen3.5-9b | local-lmstudio | lmstudio | 32768 | base | 88 | 69.3% | exploratory | ok | True | 6378.9s |
| local_tag_04 | qwen3.5-9b | local-lmstudio | lmstudio | 32768 | base | 88 | 76.1% | exploratory | ok | False | 6555.4s |
| local_tag_04 | qwen3.5-9b | local-lmstudio | lmstudio | 32768 | base | 88 | 71.6% | exploratory | ok | False | 7804.8s |
| local_tag_04 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 88 | 81.8% | exploratory | ok | True | 4316.6s |
| local_tag_04 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 88 | 79.5% | exploratory | ok | True | 14974.4s |
| local_tag_04 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 88 | 81.8% | exploratory | ok | True | 3300.4s |
| local_tag_04 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 88 | 79.5% | exploratory | ok | True | 15040.2s |
| local_tag_04 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 88 | 81.8% | exploratory | ok | True | 7207.3s |
| local_tag_04 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 88 | 79.5% | exploratory | ok | True | 14630.6s |
| local_tag_04 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 88 | 83.0% | exploratory | ok | True | 6489.7s |
| local_tag_04 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 88 | 79.5% | exploratory | ok | True | 15843.8s |
| local_tag_04 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 88 | 83.0% | exploratory | ok | True | 7006.5s |
| local_tag_04 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 88 | 83.0% | exploratory | ok | True | 6296.2s |
| local_tag_04 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 88 | 81.8% | exploratory | ok | True | 590.8s |
| local_tag_04 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 88 | 81.8% | exploratory | ok | True | 6319.6s |
| local_tag_04 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | lora | 88 | 84.1% | exploratory | ok | True | 4316.6s |
| local_tag_04 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | lora | 88 | 80.7% | exploratory | ok | True | 14974.4s |
| local_tag_04 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | lora | 88 | 76.1% | exploratory | ok | True | 15040.2s |
| local_tag_04 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | lora | 88 | 79.5% | exploratory | ok | True | 14630.6s |
| local_tag_04 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | lora | 88 | 84.1% | exploratory | ok | True | 15843.8s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 88 | 78.4% | exploratory | ok | True | 21237.6s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 88 | 78.4% | exploratory | ok | True | 10995.8s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 88 | 87.5% | exploratory | ok | True | 25507.1s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 88 | 87.5% | exploratory | ok | True | 13155.7s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 88 | 79.5% | exploratory | ok | True | 9660.9s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 88 | 87.5% | exploratory | ok | True | 28193.4s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 88 | 83.0% | exploratory | ok | True | 4931.5s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 88 | 88.6% | exploratory | ok | True | 11077.1s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 88 | 87.5% | exploratory | ok | True | 13770.4s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 88 | 84.1% | exploratory | ok | True | 14251.6s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 88 | 79.5% | exploratory | ok | True | 21237.6s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 88 | 81.8% | exploratory | ok | True | 25507.1s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 88 | 79.5% | exploratory | ok | True | 9660.9s |
| local_tag_04 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 88 | 86.4% | exploratory | ok | True | 28193.4s |
| local_tag_04 | qwen35-9b-q4km | local-Vulkan | Vulkan | 32768 | base | 88 | 59.1% | exploratory | ok | False | 1090.3s |
| local_tag_04 | qwen35-9b-q4km+qwen35_9b_b | local-Vulkan | Vulkan | 32768 | base | 88 | 59.1% | exploratory | ok | False | 2352.4s |
| local_tag_04 | qwen35-9b-q4km+qwen35_9b_b | local-Vulkan | Vulkan | 32768 | lora | 88 | 60.2% | exploratory | ok | False | 2352.4s |
| local_tag_04 | qwen35-9b-q4km+qwen35_9b_b | local-Vulkan | Vulkan | 32768 | base | 88 | 59.1% | exploratory | ok | False | 2251.0s |
| local_tag_04 | qwen35-9b-q4km+qwen35_9b_b | local-Vulkan | Vulkan | 32768 | lora | 88 | 58.0% | exploratory | ok | False | 2251.0s |
| local_tag_04 | qwen35-9b-q4km+qwen35_9b_b | local-Vulkan | Vulkan | 32768 | base | 88 | 59.1% | exploratory | ok | False | 2348.9s |
| local_tag_04 | qwen35-9b-q4km+qwen35_9b_b | local-Vulkan | Vulkan | 32768 | lora | 88 | 53.4% | exploratory | ok | False | 2348.9s |
| local_tag_04 | qwen35-9b-q4km-hardcases-r | local-Vulkan | Vulkan | 32768 | base | 88 | 59.1% | exploratory | ok | False | 2306.9s |
| local_tag_04 | qwen35-9b-q4km-hardcases-r | local-Vulkan | Vulkan | 32768 | lora | 88 | 58.0% | exploratory | ok | False | 2306.9s |
| local_tag_04 | qwen35-9b-q6k | local-Vulkan | Vulkan | 32768 | base | 88 | 64.8% | exploratory | ok | False | 23.5s |
| local_tag_04 | qwen35-9b-q6k | local-Vulkan | Vulkan | 32768 | base | 88 | 64.8% | exploratory | ok | False | 2831.8s |
| local_tag_04 | qwen35-9b-q6k | local-Vulkan | Vulkan | 32768 | base | 88 | 64.8% | exploratory | ok | False | 2758.0s |
| local_tag_04 | qwen35-9b-q6k | local-Vulkan | Vulkan | 32768 | base | 88 | 64.8% | exploratory | ok | False | 2791.1s |
| local_tag_04 | qwen35-9b-q6k | local-Vulkan | Vulkan | 32768 | lora | 88 | 67.0% | exploratory | ok | False | 2831.8s |
| local_tag_04 | qwen35-9b-q6k | local-Vulkan | Vulkan | 32768 | lora | 88 | 59.1% | exploratory | ok | False | 2758.0s |
| local_tag_04 | qwen35-9b-q6k | local-Vulkan | Vulkan | 32768 | lora | 88 | 62.5% | exploratory | ok | False | 2791.1s |
| local_tag_04 | qwen35-9b-q8 | local-Vulkan | Vulkan | 32768 | base | 88 | 65.9% | exploratory | ok | False | 1374.4s |
| local_tag_04 | qwen35-9b-q8 | local-Vulkan | Vulkan | 32768 | base | 88 | 65.9% | exploratory | ok | False | 2992.4s |
| local_tag_04 | qwen35-9b-q8 | local-Vulkan | Vulkan | 32768 | base | 88 | 65.9% | exploratory | ok | False | 2854.6s |
| local_tag_04 | qwen35-9b-q8 | local-Vulkan | Vulkan | 32768 | base | 88 | 65.9% | exploratory | ok | False | 2957.1s |
| local_tag_04 | qwen35-9b-q8 | local-Vulkan | Vulkan | 32768 | lora | 88 | 59.1% | exploratory | ok | False | 2992.4s |
| local_tag_04 | qwen35-9b-q8 | local-Vulkan | Vulkan | 32768 | lora | 88 | 55.7% | exploratory | ok | False | 2854.6s |
| local_tag_04 | qwen35-9b-q8 | local-Vulkan | Vulkan | 32768 | lora | 88 | 60.2% | exploratory | ok | False | 2957.1s |
| local_tag_04 | qwen35-9b-q8-hardcases-rep | local-Vulkan | Vulkan | 32768 | base | 88 | 65.9% | exploratory | ok | False | 2890.6s |
| local_tag_04 | qwen35-9b-q8-hardcases-rep | local-Vulkan | Vulkan | 32768 | lora | 88 | 55.7% | exploratory | ok | False | 2890.6s |
| local_tag_04 | qwen38-27b-q4km | local-CUDA | CUDA | 32768 | base | 88 | 77.3% | exploratory | ok | False | 9071.5s |
| local_tag_04 | qwen38-27b-q4km | local-CUDA | CUDA | 32768 | base | 88 | 73.9% | exploratory | ok | False | 7080.7s |
| local_tag_04 | qwen38-27b-q4km | local-CUDA | CUDA | 32768 | lora | 88 | 78.4% | exploratory | ok | False | 9071.5s |
| local_tag_04 | qwen38-27b-q4km | local-CUDA | CUDA | 32768 | lora | 88 | 72.7% | exploratory | ok | False | 7080.7s |
| local_series_0016 | deepseek-v4-pro | local-lmstudio | lmstudio | 131072 | base | 133 | 97.0% | exploratory | ok | True | 13648.7s |
| local_series_0016 | deepseek-v4-pro | local-lmstudio | lmstudio | 131072 | base | 133 | 91.0% | exploratory | ok | True | 1196.6s |
| local_series_0016 | deepseek-v4-pro | local-lmstudio | lmstudio | 131072 | base | 133 | 94.7% | exploratory | ok | True | 1160.4s |
| local_series_0016 | deepseek-v4-pro | local-lmstudio | lmstudio | 131072 | base | 133 | 95.5% | exploratory | ok | True | 1327.3s |
| local_series_0016 | deepseek-v4-pro | local-lmstudio | lmstudio | 131072 | base | 133 | 92.5% | exploratory | ok | True | 1104.2s |
| local_series_0016 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 133 | 39.1% | exploratory | ok | False | 4477.1s |
| local_series_0016 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 133 | 39.1% | exploratory | ok | False | 3830.8s |
| local_series_0016 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 133 | 45.9% | exploratory | ok | False | 7068.1s |
| local_series_0016 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 133 | 44.4% | exploratory | ok | False | 3694.4s |
| local_series_0016 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 133 | 39.1% | exploratory | ok | False | 3952.2s |
| local_series_0016 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 133 | 39.1% | exploratory | ok | False | 3702.3s |
| local_series_0016 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 133 | 39.1% | exploratory | ok | False | 4969.2s |
| local_series_0016 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 133 | 39.1% | exploratory | ok | False | 3704.9s |
| local_series_0016 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 133 | 39.1% | exploratory | ok | False | 3744.4s |
| local_series_0016 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 133 | 39.1% | exploratory | ok | False | 3671.6s |
| local_series_0016 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 133 | 39.1% | exploratory | ok | False | 5767.7s |
| local_series_0016 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 133 | 39.1% | exploratory | ok | False | 3501.2s |
| local_series_0016 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 133 | 39.1% | exploratory | ok | False | 4968.9s |
| local_series_0016 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 133 | 39.1% | exploratory | ok | False | 4924.9s |
| local_series_0016 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 133 | 45.1% | exploratory | ok | False | 4477.1s |
| local_series_0016 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 133 | 45.9% | exploratory | ok | False | 3830.8s |
| local_series_0016 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 133 | 52.6% | exploratory | ok | False | 7068.1s |
| local_series_0016 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 133 | 56.4% | exploratory | ok | False | 3694.4s |
| local_series_0016 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 133 | 50.4% | exploratory | ok | False | 3952.2s |
| local_series_0016 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 133 | 46.6% | exploratory | ok | False | 3702.3s |
| local_series_0016 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 133 | 53.4% | exploratory | ok | False | 4969.2s |
| local_series_0016 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 133 | 50.4% | exploratory | ok | False | 3704.9s |
| local_series_0016 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 133 | 52.6% | exploratory | ok | False | 3744.4s |
| local_series_0016 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 133 | 47.4% | exploratory | ok | False | 3671.6s |
| local_series_0016 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 133 | 54.1% | exploratory | ok | False | 5767.7s |
| local_series_0016 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 133 | 43.6% | exploratory | ok | False | 3501.2s |
| local_series_0016 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 133 | 49.6% | exploratory | ok | False | 4968.9s |
| local_series_0016 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 133 | 54.9% | exploratory | ok | False | 4924.9s |
| local_series_0016 | gemma4-12b-w25 | local-lmstudio | lmstudio | 16384 | base | 40 | 80.0% | exploratory | ok | True | 2343.0s |
| local_series_0016 | gemma4-12b-w25 | local-lmstudio | lmstudio | 16384 | lora | 40 | 82.5% | exploratory | ok | True | 2343.0s |
| local_series_0016 | gemma4-e2b-w25 | local-lmstudio | lmstudio | 16384 | base | 40 | 5.0% | exploratory | ok | True | 1287.6s |
| local_series_0016 | gemma4-e2b-w25 | local-lmstudio | lmstudio | 16384 | lora | 40 | 37.5% | exploratory | ok | True | 1287.6s |
| local_series_0016 | gemma4-e4b-w25 | local-lmstudio | lmstudio | 16384 | base | 40 | 32.5% | exploratory | ok | True | 1388.0s |
| local_series_0016 | gemma4-e4b-w25 | local-lmstudio | lmstudio | 16384 | lora | 40 | 65.0% | exploratory | ok | True | 1388.0s |
| local_series_0016 | llama-3.3-70b | local-lmstudio | lmstudio | 32768 | base | 133 | 73.7% | exploratory | ok | False | 4021.8s |
| local_series_0016 | llama-4-scout | local-lmstudio | lmstudio | 32768 | base | 133 | 45.1% | exploratory | ok | False | 3282.9s |
| local_series_0016 | muse-base | local-lmstudio | lmstudio | 32768 | base | 133 | 81.2% | historical_only | ok | False | 13601.5s |
| local_series_0016 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 133 | 49.6% | exploratory | ok | False | 12824.3s |
| local_series_0016 | muse-glimmer-30b | local-lmstudio | lmstudio | 16384 | base | 133 | 79.7% | supported_measurement | ok | False | 2625.2s |
| local_series_0016 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 133 | 82.0% | historical_only | ok | False | 19563.9s |
| local_series_0016 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 133 | 78.2% | exploratory | ok | True | 13009.6s |
| local_series_0016 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 133 | 54.1% | exploratory | ok | False | 1920.1s |
| local_series_0016 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 133 | 49.6% | exploratory | ok | False | 1195.4s |
| local_series_0016 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 133 | 54.1% | exploratory | ok | False | 1237.3s |
| local_series_0016 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 133 | 49.6% | exploratory | ok | False | 5076.0s |
| local_series_0016 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 133 | 82.0% | exploratory | ok | False | 21870.9s |
| local_series_0016 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 133 | 49.6% | exploratory | ok | False | 1112.6s |
| local_series_0016 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 133 | 54.1% | exploratory | ok | False | 26074.1s |
| local_series_0016 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 133 | 82.0% | exploratory | ok | True | 16857.1s |
| local_series_0016 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 133 | 49.6% | exploratory | ok | False | 1176.3s |
| local_series_0016 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 133 | 82.0% | exploratory | ok | True | 13113.3s |
| local_series_0016 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 133 | 49.6% | exploratory | ok | False | 8360.7s |
| local_series_0016 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 133 | 79.7% | exploratory | ok | True | 16603.3s |
| local_series_0016 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 133 | 71.4% | exploratory | ok | True | 19078.9s |
| local_series_0016 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 133 | 84.2% | exploratory | ok | True | 670.6s |
| local_series_0016 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 133 | 68.4% | exploratory | ok | True | 15289.0s |
| local_series_0016 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 133 | 85.7% | exploratory | ok | True | 13428.7s |
| local_series_0016 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 133 | 92.5% | exploratory | ok | True | 16770.1s |
| local_series_0016 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 133 | 87.2% | exploratory | ok | True | 14716.5s |
| local_series_0016 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 133 | 82.7% | exploratory | ok | True | 17959.2s |
| local_series_0016 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | lora | 133 | 0.0% | exploratory | ok | False | 12824.3s |
| local_series_0016 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | lora | 133 | 0.0% | exploratory | ok | False | 1920.1s |
| local_series_0016 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | lora | 133 | 44.4% | exploratory | ok | False | 1195.4s |
| local_series_0016 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | lora | 133 | 56.4% | exploratory | ok | False | 1237.3s |
| local_series_0016 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | lora | 133 | 30.1% | exploratory | ok | False | 5076.0s |
| local_series_0016 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | lora | 133 | 65.4% | exploratory | ok | False | 21870.9s |
| local_series_0016 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | lora | 133 | 51.9% | exploratory | ok | False | 1112.6s |
| local_series_0016 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | lora | 133 | 0.0% | exploratory | ok | False | 26074.1s |
| local_series_0016 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | lora | 133 | 80.5% | exploratory | ok | True | 16857.1s |
| local_series_0016 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | lora | 133 | 51.1% | exploratory | ok | False | 1176.3s |
| local_series_0016 | muse-w25b-iq2xxs-nani | local-lmstudio | lmstudio | 32768 | base | 40 | 25.0% | exploratory | ok | True | 48745.6s |
| local_series_0016 | muse-w25b-iq2xxs-nani | local-lmstudio | lmstudio | 32768 | lora | 40 | 75.0% | exploratory | ok | True | 48745.6s |
| local_series_0016 | muse-w25b-iq3m | local-lmstudio | lmstudio | 32768 | base | 40 | 75.0% | exploratory | ok | True | 7426.9s |
| local_series_0016 | muse-w25b-iq3m | local-lmstudio | lmstudio | 32768 | lora | 40 | 82.5% | exploratory | ok | True | 7426.9s |
| local_series_0016 | muse-w25b-iq3xxs | local-lmstudio | lmstudio | 32768 | base | 40 | 87.5% | exploratory | ok | False | 6174.6s |
| local_series_0016 | muse-w25b-iq3xxs | local-lmstudio | lmstudio | 32768 | base | 40 | 80.0% | exploratory | ok | True | 12795.6s |
| local_series_0016 | muse-w25b-iq3xxs | local-lmstudio | lmstudio | 32768 | lora | 40 | 87.5% | exploratory | ok | False | 6174.6s |
| local_series_0016 | muse-w25b-iq3xxs | local-lmstudio | lmstudio | 32768 | lora | 40 | 90.0% | exploratory | ok | True | 12795.6s |
| local_series_0016 | muse-w25b-q3kxl | local-lmstudio | lmstudio | 32768 | base | 40 | 87.5% | exploratory | ok | True | 6343.7s |
| local_series_0016 | muse-w25b-q3kxl | local-lmstudio | lmstudio | 32768 | base | 40 | 82.5% | exploratory | ok | True | 4336.0s |
| local_series_0016 | muse-w25b-q3kxl | local-lmstudio | lmstudio | 32768 | lora | 40 | 92.5% | exploratory | ok | True | 6343.7s |
| local_series_0016 | muse-w25b-q3kxl | local-lmstudio | lmstudio | 32768 | lora | 40 | 92.5% | exploratory | ok | True | 4336.0s |
| local_series_0016 | muse-w25b-q4km | local-lmstudio | lmstudio | 32768 | base | 40 | 92.5% | exploratory | ok | True | 8411.5s |
| local_series_0016 | muse-w25b-q4km | local-lmstudio | lmstudio | 32768 | base | 40 | 92.5% | exploratory | ok | True | 4337.0s |
| local_series_0016 | muse-w25b-q4km | local-lmstudio | lmstudio | 32768 | lora | 40 | 90.0% | exploratory | ok | True | 8411.5s |
| local_series_0016 | muse-w25b-q4km | local-lmstudio | lmstudio | 32768 | lora | 40 | 90.0% | exploratory | ok | True | 4337.0s |
| local_series_0016 | qwen3-14b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda | 32768 | base | 133 | 49.6% | exploratory | ok | False | 6206.6s |
| local_series_0016 | qwen3-14b | local-ROCm | ROCm | 32768 | base | 133 | 48.1% | exploratory | ok | False | 4494.5s |
| local_series_0016 | qwen3-14b | local-ROCm | ROCm | 32768 | base | 133 | 48.1% | exploratory | ok | False | 6000.3s |
| local_series_0016 | qwen3-14b | local-ROCm | ROCm | 32768 | base | 133 | 48.1% | exploratory | ok | False | 4544.9s |
| local_series_0016 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | base | 133 | 51.9% | exploratory | ok | False | 19529.9s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 133 | 54.9% | historical_only | ok | False | 3249.8s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 133 | 57.1% | exploratory | ok | True | 2917.6s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 133 | 56.4% | exploratory | ok | True | 2126.7s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 133 | 51.1% | exploratory | ok | False | 2056.0s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 133 | 54.1% | historical_only | ok | False | 4753.2s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 133 | 54.1% | historical_only | ok | False | 5938.9s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 133 | 54.1% | historical_only | ok | False | 4793.0s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 133 | 37.6% | exploratory | ok | False | 1193.2s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 133 | 37.6% | exploratory | ok | False | 1554.1s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 133 | 79.7% | exploratory | ok | True | 7365.8s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 133 | 59.4% | exploratory | ok | True | 2441.2s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 133 | 71.4% | exploratory | ok | True | 7460.2s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 133 | 64.7% | exploratory | ok | True | 1983.1s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 133 | 85.7% | exploratory | ok | True | 7886.9s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 133 | 57.9% | exploratory | ok | True | 8005.9s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 133 | 37.6% | exploratory | ok | False | 1573.5s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 133 | 42.1% | historical_only | ok | True | 806.9s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 133 | 54.9% | historical_only | ok | True | 5951.0s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 133 | 37.6% | exploratory | ok | False | 1361.0s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 133 | 37.6% | exploratory | ok | False | 1301.1s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 133 | 37.6% | exploratory | ok | False | 1320.8s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 133 | 54.1% | historical_only | ok | False | 4835.2s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 133 | 64.7% | supported_measurement | ok | False | 3766.7s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 133 | 63.2% | exploratory | ok | True | 26158.1s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 133 | 67.7% | exploratory | ok | True | 11599.6s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 133 | 54.1% | historical_only | ok | False | 5573.5s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 133 | 54.1% | historical_only | ok | False | 5180.3s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 133 | 54.1% | historical_only | ok | False | 5428.7s |
| local_series_0016 | qwen3-14b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda | 32768 | lora | 133 | 64.7% | exploratory | ok | False | 6206.6s |
| local_series_0016 | qwen3-14b | local-ROCm | ROCm | 32768 | lora | 133 | 59.4% | exploratory | ok | False | 4494.5s |
| local_series_0016 | qwen3-14b | local-ROCm | ROCm | 32768 | lora | 133 | 62.4% | exploratory | ok | False | 6000.3s |
| local_series_0016 | qwen3-14b | local-ROCm | ROCm | 32768 | lora | 133 | 62.4% | exploratory | ok | False | 4544.9s |
| local_series_0016 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | lora | 133 | 60.9% | exploratory | ok | False | 19529.9s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 133 | 59.4% | historical_only | ok | False | 4753.2s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 133 | 68.4% | historical_only | ok | False | 5938.9s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 133 | 63.2% | historical_only | ok | False | 4793.0s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 133 | 43.6% | exploratory | ok | False | 1193.2s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 133 | 49.6% | exploratory | ok | False | 1554.1s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 133 | 48.9% | exploratory | ok | False | 1573.5s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 133 | 51.9% | historical_only | ok | True | 806.9s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 133 | 69.2% | historical_only | ok | True | 5951.0s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 133 | 54.1% | exploratory | ok | False | 1361.0s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 133 | 48.9% | exploratory | ok | False | 1301.1s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 133 | 42.1% | exploratory | ok | False | 1320.8s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 133 | 66.2% | historical_only | ok | False | 4835.2s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 133 | 78.2% | supported_measurement | ok | False | 3766.7s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 133 | 77.4% | exploratory | ok | True | 26158.1s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 133 | 76.7% | exploratory | ok | True | 11599.6s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 133 | 58.6% | historical_only | ok | False | 5573.5s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 133 | 63.2% | historical_only | ok | False | 5180.3s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 133 | 61.7% | historical_only | ok | False | 5428.7s |
| local_series_0016 | qwen3.6-27b | local-CUDA | CUDA | 32768 | base | 133 | 72.9% | exploratory | ok | False | 2690.7s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 133 | 72.9% | exploratory | ok | False | 22071.6s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 133 | 70.7% | exploratory | ok | False | 23705.1s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 133 | 72.2% | exploratory | ok | False | 13622.6s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 133 | 74.4% | exploratory | ok | False | 7329.5s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 133 | 48.1% | exploratory | ok | False | 4352.7s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 133 | 72.2% | exploratory | ok | False | 18441.5s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 133 | 74.4% | exploratory | ok | False | 6147.6s |
| local_series_0016 | qwen3.8-27b | local-CUDA | CUDA | 32768 | base | 133 | 72.9% | exploratory | ok | False | 2684.0s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 133 | 72.9% | exploratory | ok | False | 20538.5s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 133 | 69.2% | exploratory | ok | False | 24066.6s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 133 | 72.2% | exploratory | ok | False | 23059.2s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base-contract | 133 | 0.0% | exploratory | ok | False | 22071.6s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base-contract | 133 | 0.0% | exploratory | ok | False | 23705.1s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base-contract | 133 | 0.0% | exploratory | ok | False | 13622.6s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base-contract | 133 | 0.0% | exploratory | ok | False | 18441.5s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base-contract | 133 | 0.0% | exploratory | ok | False | 20538.5s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base-contract | 133 | 0.0% | exploratory | ok | False | 24066.6s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 133 | 71.4% | exploratory | ok | False | 22071.6s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 133 | 72.2% | exploratory | ok | False | 23705.1s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 133 | 69.2% | exploratory | ok | False | 13622.6s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 133 | 72.2% | exploratory | ok | False | 7329.5s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 133 | 52.6% | exploratory | ok | False | 4352.7s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 133 | 73.7% | exploratory | ok | False | 18441.5s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 133 | 71.4% | exploratory | ok | False | 6147.6s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 133 | 72.9% | exploratory | ok | False | 20538.5s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 133 | 67.7% | exploratory | ok | False | 24066.6s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 133 | 73.7% | exploratory | ok | False | 23059.2s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora-contract | 133 | 0.0% | exploratory | ok | False | 22071.6s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora-contract | 133 | 0.0% | exploratory | ok | False | 23705.1s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora-contract | 133 | 0.0% | exploratory | ok | False | 13622.6s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora-contract | 133 | 0.0% | exploratory | ok | False | 18441.5s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora-contract | 133 | 0.0% | exploratory | ok | False | 20538.5s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora-contract | 133 | 0.0% | exploratory | ok | False | 24066.6s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale025 | 133 | 75.9% | exploratory | ok | False | 22071.6s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale025 | 133 | 76.7% | exploratory | ok | False | 23705.1s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale025 | 133 | 71.4% | exploratory | ok | False | 13622.6s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale025 | 133 | 76.7% | exploratory | ok | False | 18441.5s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale025 | 133 | 75.9% | exploratory | ok | False | 20538.5s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale025 | 133 | 74.4% | exploratory | ok | False | 24066.6s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale050 | 133 | 77.4% | exploratory | ok | False | 22071.6s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale050 | 133 | 76.7% | exploratory | ok | False | 23705.1s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale050 | 133 | 72.2% | exploratory | ok | False | 13622.6s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale050 | 133 | 78.2% | exploratory | ok | False | 18441.5s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale050 | 133 | 77.4% | exploratory | ok | False | 20538.5s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale050 | 133 | 75.9% | exploratory | ok | False | 24066.6s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale075 | 133 | 75.9% | exploratory | ok | False | 22071.6s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale075 | 133 | 76.7% | exploratory | ok | False | 23705.1s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale075 | 133 | 72.2% | exploratory | ok | False | 13622.6s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale075 | 133 | 78.2% | exploratory | ok | False | 18441.5s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale075 | 133 | 78.9% | exploratory | ok | False | 20538.5s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale075 | 133 | 78.9% | exploratory | ok | False | 24066.6s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | tuned-gold-guaranteed | 133 | 74.4% | exploratory | ok | False | 23059.2s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | tuned-open | 133 | 47.4% | exploratory | ok | False | 23059.2s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | tuned-reversed | 133 | 75.2% | exploratory | ok | False | 23059.2s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 8192 | base | 133 | 50.4% | historical_only | ok | False | 3355.9s |
| local_series_0016 | qwen3-30b-a3b | local-lmstudio | lmstudio | 32768 | base | 133 | 52.6% | exploratory | ok | True | 1052.5s |
| local_series_0016 | qwen3-30b-a3b | local-lmstudio | lmstudio | 32768 | base | 133 | 68.4% | exploratory | ok | True | 6665.4s |
| local_series_0016 | qwen3-30b-a3b | local-lmstudio | lmstudio | 32768 | base | 133 | 60.2% | exploratory | ok | True | 7129.7s |
| local_series_0016 | qwen3-8b | local-lmstudio | lmstudio | 32768 | base | 133 | 53.4% | exploratory | ok | True | 5048.9s |
| local_series_0016 | qwen3-8b | local-lmstudio | lmstudio | 32768 | base | 133 | 69.9% | exploratory | ok | False | 6088.0s |
| local_series_0016 | qwen3-8b | local-lmstudio | lmstudio | 32768 | base | 133 | 65.4% | exploratory | ok | True | 4812.8s |
| local_series_0016 | qwen3-8b | local-lmstudio | lmstudio | 32768 | base | 133 | 73.7% | exploratory | ok | False | 5801.0s |
| local_series_0016 | qwen3-8b | local-lmstudio | lmstudio | 32768 | base | 133 | 68.4% | exploratory | ok | False | 6099.8s |
| local_series_0016 | qwen3.5-9b | local-lmstudio | lmstudio | 32768 | base | 133 | 59.4% | exploratory | ok | True | 6823.0s |
| local_series_0016 | qwen3.5-9b | local-lmstudio | lmstudio | 32768 | base | 133 | 74.4% | exploratory | ok | False | 6994.6s |
| local_series_0016 | qwen3.5-9b | local-lmstudio | lmstudio | 32768 | base | 133 | 72.9% | exploratory | ok | True | 6378.9s |
| local_series_0016 | qwen3.5-9b | local-lmstudio | lmstudio | 32768 | base | 133 | 75.9% | exploratory | ok | False | 6555.4s |
| local_series_0016 | qwen3.5-9b | local-lmstudio | lmstudio | 32768 | base | 133 | 69.9% | exploratory | ok | False | 7804.8s |
| local_series_0016 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 133 | 82.0% | exploratory | ok | True | 4316.6s |
| local_series_0016 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 133 | 86.5% | exploratory | ok | True | 14974.4s |
| local_series_0016 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 133 | 83.5% | exploratory | ok | True | 3300.4s |
| local_series_0016 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 133 | 93.2% | exploratory | ok | True | 15040.2s |
| local_series_0016 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 133 | 88.7% | exploratory | ok | True | 7207.3s |
| local_series_0016 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 133 | 91.0% | exploratory | ok | True | 14630.6s |
| local_series_0016 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 133 | 88.7% | exploratory | ok | True | 6489.7s |
| local_series_0016 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 133 | 91.7% | exploratory | ok | True | 15843.8s |
| local_series_0016 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 133 | 88.7% | exploratory | ok | True | 7006.5s |
| local_series_0016 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 133 | 87.2% | exploratory | ok | True | 6296.2s |
| local_series_0016 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 133 | 89.5% | exploratory | ok | True | 590.8s |
| local_series_0016 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 133 | 86.5% | exploratory | ok | True | 6319.6s |
| local_series_0016 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | lora | 133 | 80.5% | exploratory | ok | True | 4316.6s |
| local_series_0016 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | lora | 133 | 78.9% | exploratory | ok | True | 14974.4s |
| local_series_0016 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | lora | 133 | 85.7% | exploratory | ok | True | 15040.2s |
| local_series_0016 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | lora | 133 | 83.5% | exploratory | ok | True | 14630.6s |
| local_series_0016 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | lora | 133 | 83.5% | exploratory | ok | True | 15843.8s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 133 | 84.2% | exploratory | ok | True | 21237.6s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 133 | 84.2% | exploratory | ok | True | 10995.8s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 133 | 91.0% | exploratory | ok | True | 25507.1s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 133 | 91.0% | exploratory | ok | True | 13155.7s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 133 | 88.7% | exploratory | ok | True | 9660.9s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 133 | 91.7% | exploratory | ok | True | 28193.4s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 133 | 82.7% | exploratory | ok | True | 4931.5s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 133 | 88.7% | exploratory | ok | True | 11077.1s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 133 | 91.7% | exploratory | ok | True | 13770.4s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 133 | 86.5% | exploratory | ok | True | 14251.6s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 133 | 85.7% | exploratory | ok | True | 21237.6s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 133 | 86.5% | exploratory | ok | True | 25507.1s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 133 | 86.5% | exploratory | ok | True | 9660.9s |
| local_series_0016 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 133 | 89.5% | exploratory | ok | True | 28193.4s |
| local_series_0016 | qwen35-9b-q4km | local-Vulkan | Vulkan | 32768 | base | 133 | 34.6% | exploratory | ok | False | 1090.3s |
| local_series_0016 | qwen35-9b-q4km+qwen35_9b_b | local-Vulkan | Vulkan | 32768 | base | 133 | 34.6% | exploratory | ok | False | 2352.4s |
| local_series_0016 | qwen35-9b-q4km+qwen35_9b_b | local-Vulkan | Vulkan | 32768 | lora | 133 | 52.6% | exploratory | ok | False | 2352.4s |
| local_series_0016 | qwen35-9b-q4km+qwen35_9b_b | local-Vulkan | Vulkan | 32768 | base | 133 | 34.6% | exploratory | ok | False | 2251.0s |
| local_series_0016 | qwen35-9b-q4km+qwen35_9b_b | local-Vulkan | Vulkan | 32768 | lora | 133 | 49.6% | exploratory | ok | False | 2251.0s |
| local_series_0016 | qwen35-9b-q4km+qwen35_9b_b | local-Vulkan | Vulkan | 32768 | base | 133 | 34.6% | exploratory | ok | False | 2348.9s |
| local_series_0016 | qwen35-9b-q4km+qwen35_9b_b | local-Vulkan | Vulkan | 32768 | lora | 133 | 51.1% | exploratory | ok | False | 2348.9s |
| local_series_0016 | qwen35-9b-q4km-hardcases-r | local-Vulkan | Vulkan | 32768 | base | 133 | 34.6% | exploratory | ok | False | 2306.9s |
| local_series_0016 | qwen35-9b-q4km-hardcases-r | local-Vulkan | Vulkan | 32768 | lora | 133 | 49.6% | exploratory | ok | False | 2306.9s |
| local_series_0016 | qwen35-9b-q6k | local-Vulkan | Vulkan | 32768 | base | 133 | 45.1% | exploratory | ok | False | 23.5s |
| local_series_0016 | qwen35-9b-q6k | local-Vulkan | Vulkan | 32768 | base | 133 | 45.1% | exploratory | ok | False | 2831.8s |
| local_series_0016 | qwen35-9b-q6k | local-Vulkan | Vulkan | 32768 | base | 133 | 45.1% | exploratory | ok | False | 2758.0s |
| local_series_0016 | qwen35-9b-q6k | local-Vulkan | Vulkan | 32768 | base | 133 | 45.1% | exploratory | ok | False | 2791.1s |
| local_series_0016 | qwen35-9b-q6k | local-Vulkan | Vulkan | 32768 | lora | 133 | 48.9% | exploratory | ok | False | 2831.8s |
| local_series_0016 | qwen35-9b-q6k | local-Vulkan | Vulkan | 32768 | lora | 133 | 48.9% | exploratory | ok | False | 2758.0s |
| local_series_0016 | qwen35-9b-q6k | local-Vulkan | Vulkan | 32768 | lora | 133 | 48.9% | exploratory | ok | False | 2791.1s |
| local_series_0016 | qwen35-9b-q8 | local-Vulkan | Vulkan | 32768 | base | 133 | 41.4% | exploratory | ok | False | 1374.4s |
| local_series_0016 | qwen35-9b-q8 | local-Vulkan | Vulkan | 32768 | base | 133 | 41.4% | exploratory | ok | False | 2992.4s |
| local_series_0016 | qwen35-9b-q8 | local-Vulkan | Vulkan | 32768 | base | 133 | 41.4% | exploratory | ok | False | 2854.6s |
| local_series_0016 | qwen35-9b-q8 | local-Vulkan | Vulkan | 32768 | base | 133 | 41.4% | exploratory | ok | False | 2957.1s |
| local_series_0016 | qwen35-9b-q8 | local-Vulkan | Vulkan | 32768 | lora | 133 | 53.4% | exploratory | ok | False | 2992.4s |
| local_series_0016 | qwen35-9b-q8 | local-Vulkan | Vulkan | 32768 | lora | 133 | 47.4% | exploratory | ok | False | 2854.6s |
| local_series_0016 | qwen35-9b-q8 | local-Vulkan | Vulkan | 32768 | lora | 133 | 51.9% | exploratory | ok | False | 2957.1s |
| local_series_0016 | qwen35-9b-q8-hardcases-rep | local-Vulkan | Vulkan | 32768 | base | 133 | 41.4% | exploratory | ok | False | 2890.6s |
| local_series_0016 | qwen35-9b-q8-hardcases-rep | local-Vulkan | Vulkan | 32768 | lora | 133 | 47.4% | exploratory | ok | False | 2890.6s |
| local_series_0016 | qwen38-27b-q4km | local-CUDA | CUDA | 32768 | base | 133 | 77.4% | exploratory | ok | False | 9071.5s |
| local_series_0016 | qwen38-27b-q4km | local-CUDA | CUDA | 32768 | base | 133 | 72.9% | exploratory | ok | False | 7080.7s |
| local_series_0016 | qwen38-27b-q4km | local-CUDA | CUDA | 32768 | lora | 133 | 78.2% | exploratory | ok | False | 9071.5s |
| local_series_0016 | qwen38-27b-q4km | local-CUDA | CUDA | 32768 | lora | 133 | 73.7% | exploratory | ok | False | 7080.7s |
| local_series_053 | deepseek-v4-pro | local-lmstudio | lmstudio | 131072 | base | 162 | 93.8% | exploratory | ok | True | 13648.7s |
| local_series_053 | deepseek-v4-pro | local-lmstudio | lmstudio | 131072 | base | 162 | 94.4% | exploratory | ok | True | 1196.6s |
| local_series_053 | deepseek-v4-pro | local-lmstudio | lmstudio | 131072 | base | 162 | 95.7% | exploratory | ok | True | 1160.4s |
| local_series_053 | deepseek-v4-pro | local-lmstudio | lmstudio | 131072 | base | 162 | 95.7% | exploratory | ok | True | 1327.3s |
| local_series_053 | deepseek-v4-pro | local-lmstudio | lmstudio | 131072 | base | 162 | 96.9% | exploratory | ok | True | 1104.2s |
| local_series_053 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 162 | 25.9% | exploratory | ok | False | 4477.1s |
| local_series_053 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 162 | 25.9% | exploratory | ok | False | 3830.8s |
| local_series_053 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 162 | 36.4% | exploratory | ok | False | 7068.1s |
| local_series_053 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 162 | 32.1% | exploratory | ok | False | 3694.4s |
| local_series_053 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 162 | 25.9% | exploratory | ok | False | 3952.2s |
| local_series_053 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 162 | 25.9% | exploratory | ok | False | 3702.3s |
| local_series_053 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 162 | 25.9% | exploratory | ok | False | 4969.2s |
| local_series_053 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 162 | 25.9% | exploratory | ok | False | 3704.9s |
| local_series_053 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 162 | 27.2% | exploratory | ok | False | 3744.4s |
| local_series_053 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 162 | 25.9% | exploratory | ok | False | 3671.6s |
| local_series_053 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 162 | 25.9% | exploratory | ok | False | 5767.7s |
| local_series_053 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 162 | 25.9% | exploratory | ok | False | 3501.2s |
| local_series_053 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 162 | 25.9% | exploratory | ok | False | 4968.9s |
| local_series_053 | gemma4-12b | local-lmstudio | lmstudio | 32768 | base | 162 | 25.9% | exploratory | ok | False | 4924.9s |
| local_series_053 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 162 | 33.3% | exploratory | ok | False | 4477.1s |
| local_series_053 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 162 | 32.7% | exploratory | ok | False | 3830.8s |
| local_series_053 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 162 | 38.3% | exploratory | ok | False | 7068.1s |
| local_series_053 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 162 | 35.8% | exploratory | ok | False | 3694.4s |
| local_series_053 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 162 | 29.0% | exploratory | ok | False | 3952.2s |
| local_series_053 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 162 | 30.9% | exploratory | ok | False | 3702.3s |
| local_series_053 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 162 | 30.2% | exploratory | ok | False | 4969.2s |
| local_series_053 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 162 | 34.6% | exploratory | ok | False | 3704.9s |
| local_series_053 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 162 | 32.7% | exploratory | ok | False | 3744.4s |
| local_series_053 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 162 | 31.5% | exploratory | ok | False | 3671.6s |
| local_series_053 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 162 | 30.2% | exploratory | ok | False | 5767.7s |
| local_series_053 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 162 | 30.2% | exploratory | ok | False | 3501.2s |
| local_series_053 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 162 | 30.9% | exploratory | ok | False | 4968.9s |
| local_series_053 | gemma4-12b | local-lmstudio | lmstudio | 32768 | lora | 162 | 26.5% | exploratory | ok | False | 4924.9s |
| local_series_053 | gemma4-12b-w25 | local-lmstudio | lmstudio | 16384 | base | 39 | 87.2% | exploratory | ok | True | 2343.0s |
| local_series_053 | gemma4-12b-w25 | local-lmstudio | lmstudio | 16384 | lora | 39 | 74.4% | exploratory | ok | True | 2343.0s |
| local_series_053 | gemma4-e2b-w25 | local-lmstudio | lmstudio | 16384 | base | 39 | 10.3% | exploratory | ok | True | 1287.6s |
| local_series_053 | gemma4-e2b-w25 | local-lmstudio | lmstudio | 16384 | lora | 39 | 35.9% | exploratory | ok | True | 1287.6s |
| local_series_053 | gemma4-e4b-w25 | local-lmstudio | lmstudio | 16384 | base | 39 | 0.0% | exploratory | ok | True | 1388.0s |
| local_series_053 | gemma4-e4b-w25 | local-lmstudio | lmstudio | 16384 | lora | 39 | 61.5% | exploratory | ok | True | 1388.0s |
| local_series_053 | llama-3.3-70b | local-lmstudio | lmstudio | 32768 | base | 162 | 65.4% | exploratory | ok | False | 4021.8s |
| local_series_053 | llama-4-scout | local-lmstudio | lmstudio | 32768 | base | 162 | 45.7% | exploratory | ok | False | 3282.9s |
| local_series_053 | muse-base | local-lmstudio | lmstudio | 32768 | base | 162 | 72.2% | historical_only | ok | False | 13601.5s |
| local_series_053 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 162 | 46.3% | exploratory | ok | False | 12824.3s |
| local_series_053 | muse-glimmer-30b | local-lmstudio | lmstudio | 16384 | base | 162 | 75.3% | supported_measurement | ok | False | 4405.2s |
| local_series_053 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 162 | 74.7% | historical_only | ok | False | 19563.9s |
| local_series_053 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 162 | 66.0% | exploratory | ok | True | 13009.6s |
| local_series_053 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 162 | 47.5% | exploratory | ok | False | 1920.1s |
| local_series_053 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 162 | 46.3% | exploratory | ok | False | 1195.4s |
| local_series_053 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 162 | 47.5% | exploratory | ok | False | 1237.3s |
| local_series_053 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 162 | 46.3% | exploratory | ok | False | 5076.0s |
| local_series_053 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 162 | 77.8% | exploratory | ok | False | 21870.9s |
| local_series_053 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 162 | 46.3% | exploratory | ok | False | 1112.6s |
| local_series_053 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 162 | 47.5% | exploratory | ok | False | 26074.1s |
| local_series_053 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 162 | 74.7% | exploratory | ok | True | 5355.5s |
| local_series_053 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 162 | 74.7% | exploratory | ok | True | 16857.1s |
| local_series_053 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 162 | 46.3% | exploratory | ok | False | 1176.3s |
| local_series_053 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 162 | 74.7% | exploratory | ok | True | 13113.3s |
| local_series_053 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 162 | 46.3% | exploratory | ok | False | 8360.7s |
| local_series_053 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 162 | 72.8% | exploratory | ok | True | 16603.3s |
| local_series_053 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 162 | 62.3% | exploratory | ok | True | 19078.9s |
| local_series_053 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 162 | 82.1% | exploratory | ok | True | 670.6s |
| local_series_053 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 162 | 56.2% | exploratory | ok | True | 15289.0s |
| local_series_053 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 162 | 93.8% | exploratory | ok | True | 13428.7s |
| local_series_053 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 162 | 92.0% | exploratory | ok | True | 16770.1s |
| local_series_053 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 162 | 82.1% | exploratory | ok | True | 14716.5s |
| local_series_053 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | base | 162 | 93.8% | exploratory | ok | True | 17959.2s |
| local_series_053 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | lora | 162 | 0.0% | exploratory | ok | False | 12824.3s |
| local_series_053 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | lora | 162 | 0.0% | exploratory | ok | False | 1920.1s |
| local_series_053 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | lora | 162 | 29.6% | exploratory | ok | False | 1195.4s |
| local_series_053 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | lora | 162 | 44.4% | exploratory | ok | False | 1237.3s |
| local_series_053 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | lora | 162 | 23.5% | exploratory | ok | False | 5076.0s |
| local_series_053 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | lora | 162 | 68.5% | exploratory | ok | False | 21870.9s |
| local_series_053 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | lora | 162 | 43.2% | exploratory | ok | False | 1112.6s |
| local_series_053 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | lora | 162 | 0.0% | exploratory | ok | False | 26074.1s |
| local_series_053 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | lora | 162 | 70.4% | exploratory | ok | True | 5355.5s |
| local_series_053 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | lora | 162 | 70.4% | exploratory | ok | True | 16857.1s |
| local_series_053 | muse-glimmer-30b | local-lmstudio | lmstudio | 32768 | lora | 162 | 40.1% | exploratory | ok | False | 1176.3s |
| local_series_053 | muse-w25b-iq2xxs-nani | local-lmstudio | lmstudio | 32768 | base | 39 | 17.9% | exploratory | ok | True | 48745.6s |
| local_series_053 | muse-w25b-iq2xxs-nani | local-lmstudio | lmstudio | 32768 | lora | 39 | 59.0% | exploratory | ok | True | 48745.6s |
| local_series_053 | muse-w25b-iq3m | local-lmstudio | lmstudio | 32768 | base | 39 | 82.1% | exploratory | ok | True | 7426.9s |
| local_series_053 | muse-w25b-iq3m | local-lmstudio | lmstudio | 32768 | lora | 39 | 82.1% | exploratory | ok | True | 7426.9s |
| local_series_053 | muse-w25b-iq3xxs | local-lmstudio | lmstudio | 32768 | base | 39 | 87.2% | exploratory | ok | False | 6174.6s |
| local_series_053 | muse-w25b-iq3xxs | local-lmstudio | lmstudio | 32768 | base | 39 | 87.2% | exploratory | ok | True | 12795.6s |
| local_series_053 | muse-w25b-iq3xxs | local-lmstudio | lmstudio | 32768 | lora | 39 | 82.1% | exploratory | ok | False | 6174.6s |
| local_series_053 | muse-w25b-iq3xxs | local-lmstudio | lmstudio | 32768 | lora | 39 | 82.1% | exploratory | ok | True | 12795.6s |
| local_series_053 | muse-w25b-q3kxl | local-lmstudio | lmstudio | 32768 | base | 39 | 89.7% | exploratory | ok | True | 6343.7s |
| local_series_053 | muse-w25b-q3kxl | local-lmstudio | lmstudio | 32768 | base | 39 | 84.6% | exploratory | ok | True | 4336.0s |
| local_series_053 | muse-w25b-q3kxl | local-lmstudio | lmstudio | 32768 | lora | 39 | 89.7% | exploratory | ok | True | 6343.7s |
| local_series_053 | muse-w25b-q3kxl | local-lmstudio | lmstudio | 32768 | lora | 39 | 87.2% | exploratory | ok | True | 4336.0s |
| local_series_053 | muse-w25b-q4km | local-lmstudio | lmstudio | 32768 | base | 39 | 84.6% | exploratory | ok | True | 8411.5s |
| local_series_053 | muse-w25b-q4km | local-lmstudio | lmstudio | 32768 | base | 39 | 84.6% | exploratory | ok | True | 4337.0s |
| local_series_053 | muse-w25b-q4km | local-lmstudio | lmstudio | 32768 | lora | 39 | 79.5% | exploratory | ok | True | 8411.5s |
| local_series_053 | muse-w25b-q4km | local-lmstudio | lmstudio | 32768 | lora | 39 | 79.5% | exploratory | ok | True | 4337.0s |
| local_series_053 | qwen3-14b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda | 32768 | base | 162 | 45.7% | exploratory | ok | False | 6206.6s |
| local_series_053 | qwen3-14b | local-ROCm | ROCm | 32768 | base | 162 | 43.8% | exploratory | ok | False | 4494.5s |
| local_series_053 | qwen3-14b | local-ROCm | ROCm | 32768 | base | 162 | 43.8% | exploratory | ok | False | 6000.3s |
| local_series_053 | qwen3-14b | local-ROCm | ROCm | 32768 | base | 162 | 43.8% | exploratory | ok | False | 4544.9s |
| local_series_053 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | base | 162 | 53.7% | exploratory | ok | True | 28194.5s |
| local_series_053 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 162 | 45.7% | exploratory | ok | False | 3920.5s |
| local_series_053 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 162 | 35.2% | historical_only | ok | False | 3249.8s |
| local_series_053 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 162 | 39.5% | exploratory | ok | True | 2917.6s |
| local_series_053 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 162 | 45.1% | exploratory | ok | True | 2126.7s |
| local_series_053 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 162 | 45.7% | exploratory | ok | False | 2056.0s |
| local_series_053 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 162 | 36.4% | historical_only | ok | False | 4753.2s |
| local_series_053 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 162 | 36.4% | historical_only | ok | False | 5938.9s |
| local_series_053 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 162 | 36.4% | historical_only | ok | False | 4793.0s |
| local_series_053 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 162 | 22.2% | exploratory | ok | False | 1193.2s |
| local_series_053 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 162 | 22.2% | exploratory | ok | False | 1554.1s |
| local_series_053 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 162 | 66.7% | exploratory | ok | True | 7365.8s |
| local_series_053 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 162 | 56.8% | exploratory | ok | True | 2441.2s |
| local_series_053 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 162 | 67.9% | exploratory | ok | True | 7460.2s |
| local_series_053 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 162 | 64.8% | exploratory | ok | True | 1983.1s |
| local_series_053 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 162 | 66.7% | exploratory | ok | True | 7886.9s |
| local_series_053 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 162 | 70.4% | exploratory | ok | True | 8005.9s |
| local_series_053 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 162 | 22.2% | exploratory | ok | False | 1573.5s |
| local_series_053 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 162 | 25.3% | historical_only | ok | True | 806.9s |
| local_series_053 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 162 | 35.2% | historical_only | ok | True | 5951.0s |
| local_series_053 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 162 | 22.2% | exploratory | ok | False | 1361.0s |
| local_series_053 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 162 | 22.2% | exploratory | ok | False | 1301.1s |
| local_series_053 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 162 | 22.2% | exploratory | ok | False | 1320.8s |
| local_series_053 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 162 | 36.4% | historical_only | ok | False | 4835.2s |
| local_series_053 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 162 | 48.8% | supported_measurement | ok | False | 7675.4s |
| local_series_053 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 162 | 46.9% | exploratory | ok | True | 26158.1s |
| local_series_053 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 162 | 43.2% | exploratory | ok | True | 11599.6s |
| local_series_053 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 162 | 36.4% | historical_only | ok | False | 5573.5s |
| local_series_053 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 162 | 36.4% | historical_only | ok | False | 5180.3s |
| local_series_053 | qwen3-14b | local-lmstudio | lmstudio | 32768 | base | 162 | 36.4% | historical_only | ok | False | 5428.7s |
| local_series_053 | qwen3-14b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda | 32768 | lora | 162 | 54.9% | exploratory | ok | False | 6206.6s |
| local_series_053 | qwen3-14b | local-ROCm | ROCm | 32768 | lora | 162 | 42.0% | exploratory | ok | False | 4494.5s |
| local_series_053 | qwen3-14b | local-ROCm | ROCm | 32768 | lora | 162 | 43.8% | exploratory | ok | False | 6000.3s |
| local_series_053 | qwen3-14b | local-ROCm | ROCm | 32768 | lora | 162 | 43.8% | exploratory | ok | False | 4544.9s |
| local_series_053 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | lora | 162 | 58.0% | exploratory | ok | True | 28194.5s |
| local_series_053 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 162 | 57.4% | exploratory | ok | False | 3920.5s |
| local_series_053 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 162 | 30.9% | historical_only | ok | False | 4753.2s |
| local_series_053 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 162 | 39.5% | historical_only | ok | False | 5938.9s |
| local_series_053 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 162 | 34.6% | historical_only | ok | False | 4793.0s |
| local_series_053 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 162 | 25.3% | exploratory | ok | False | 1193.2s |
| local_series_053 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 162 | 25.3% | exploratory | ok | False | 1554.1s |
| local_series_053 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 162 | 28.4% | exploratory | ok | False | 1573.5s |
| local_series_053 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 162 | 30.9% | historical_only | ok | True | 806.9s |
| local_series_053 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 162 | 37.0% | historical_only | ok | True | 5951.0s |
| local_series_053 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 162 | 27.8% | exploratory | ok | False | 1361.0s |
| local_series_053 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 162 | 22.8% | exploratory | ok | False | 1301.1s |
| local_series_053 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 162 | 23.5% | exploratory | ok | False | 1320.8s |
| local_series_053 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 162 | 56.2% | historical_only | ok | False | 4835.2s |
| local_series_053 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 162 | 62.3% | supported_measurement | ok | False | 7675.4s |
| local_series_053 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 162 | 61.7% | exploratory | ok | True | 26158.1s |
| local_series_053 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 162 | 61.7% | exploratory | ok | True | 11599.6s |
| local_series_053 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 162 | 45.1% | historical_only | ok | False | 5573.5s |
| local_series_053 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 162 | 50.6% | historical_only | ok | False | 5180.3s |
| local_series_053 | qwen3-14b | local-lmstudio | lmstudio | 32768 | lora | 162 | 53.1% | historical_only | ok | False | 5428.7s |
| local_series_053 | qwen3.6-27b | local-CUDA | CUDA | 32768 | base | 162 | 63.6% | exploratory | ok | False | 2690.7s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 162 | 69.1% | exploratory | ok | False | 22071.6s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 162 | 68.5% | exploratory | ok | False | 23705.1s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 162 | 56.2% | exploratory | ok | False | 13622.6s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 162 | 67.9% | exploratory | ok | False | 7329.5s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 162 | 42.6% | exploratory | ok | False | 4352.7s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 162 | 66.0% | exploratory | ok | False | 18441.5s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 162 | 67.9% | exploratory | ok | False | 6147.6s |
| local_series_053 | qwen3.8-27b | local-CUDA | CUDA | 32768 | base | 162 | 65.4% | exploratory | ok | False | 2684.0s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 162 | 63.0% | exploratory | ok | False | 20538.5s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 162 | 51.2% | exploratory | ok | False | 24066.6s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 162 | 66.0% | exploratory | ok | False | 23059.2s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base-contract | 162 | 0.0% | exploratory | ok | False | 22071.6s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base-contract | 162 | 0.0% | exploratory | ok | False | 23705.1s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base-contract | 162 | 0.0% | exploratory | ok | False | 13622.6s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base-contract | 162 | 0.0% | exploratory | ok | False | 18441.5s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base-contract | 162 | 0.0% | exploratory | ok | False | 20538.5s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base-contract | 162 | 0.0% | exploratory | ok | False | 24066.6s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 162 | 53.7% | exploratory | ok | False | 22071.6s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 162 | 57.4% | exploratory | ok | False | 23705.1s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 162 | 55.6% | exploratory | ok | False | 13622.6s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 162 | 55.6% | exploratory | ok | False | 7329.5s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 162 | 43.8% | exploratory | ok | False | 4352.7s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 162 | 55.6% | exploratory | ok | False | 18441.5s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 162 | 56.2% | exploratory | ok | False | 6147.6s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 162 | 54.3% | exploratory | ok | False | 20538.5s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 162 | 47.5% | exploratory | ok | False | 24066.6s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 162 | 55.6% | exploratory | ok | False | 23059.2s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora-contract | 162 | 0.0% | exploratory | ok | False | 22071.6s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora-contract | 162 | 0.0% | exploratory | ok | False | 23705.1s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora-contract | 162 | 0.0% | exploratory | ok | False | 13622.6s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora-contract | 162 | 0.0% | exploratory | ok | False | 18441.5s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora-contract | 162 | 0.0% | exploratory | ok | False | 20538.5s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora-contract | 162 | 0.0% | exploratory | ok | False | 24066.6s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale025 | 162 | 68.5% | exploratory | ok | False | 22071.6s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale025 | 162 | 66.0% | exploratory | ok | False | 23705.1s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale025 | 162 | 59.3% | exploratory | ok | False | 13622.6s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale025 | 162 | 63.6% | exploratory | ok | False | 18441.5s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale025 | 162 | 59.9% | exploratory | ok | False | 20538.5s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale025 | 162 | 53.1% | exploratory | ok | False | 24066.6s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale050 | 162 | 63.6% | exploratory | ok | False | 22071.6s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale050 | 162 | 62.3% | exploratory | ok | False | 23705.1s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale050 | 162 | 55.6% | exploratory | ok | False | 13622.6s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale050 | 162 | 61.7% | exploratory | ok | False | 18441.5s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale050 | 162 | 53.7% | exploratory | ok | False | 20538.5s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale050 | 162 | 48.1% | exploratory | ok | False | 24066.6s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale075 | 162 | 58.6% | exploratory | ok | False | 22071.6s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale075 | 162 | 56.2% | exploratory | ok | False | 23705.1s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale075 | 162 | 56.8% | exploratory | ok | False | 13622.6s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale075 | 162 | 61.7% | exploratory | ok | False | 18441.5s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale075 | 162 | 55.6% | exploratory | ok | False | 20538.5s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | scale075 | 162 | 47.5% | exploratory | ok | False | 24066.6s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | tuned-gold-guaranteed | 162 | 58.6% | exploratory | ok | False | 23059.2s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | tuned-open | 162 | 41.4% | exploratory | ok | False | 23059.2s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | tuned-reversed | 162 | 51.2% | exploratory | ok | False | 23059.2s |
| local_series_053 | qwen3-14b | local-lmstudio | lmstudio | 8192 | base | 162 | 30.2% | historical_only | ok | False | 3355.9s |
| local_series_053 | qwen3-14b | local-lmstudio | lmstudio | 8192 | base | 162 | 31.5% | historical_only | ok | False | 1919.5s |
| local_series_053 | qwen3-30b-a3b | local-lmstudio | lmstudio | 32768 | base | 162 | 56.8% | exploratory | ok | True | 1052.5s |
| local_series_053 | qwen3-30b-a3b | local-lmstudio | lmstudio | 32768 | base | 162 | 70.4% | exploratory | ok | True | 6665.4s |
| local_series_053 | qwen3-30b-a3b | local-lmstudio | lmstudio | 32768 | base | 162 | 56.8% | exploratory | ok | True | 7129.7s |
| local_series_053 | qwen3-8b | local-lmstudio | lmstudio | 32768 | base | 162 | 40.7% | exploratory | ok | True | 5048.9s |
| local_series_053 | qwen3-8b | local-lmstudio | lmstudio | 32768 | base | 162 | 62.3% | exploratory | ok | False | 6088.0s |
| local_series_053 | qwen3-8b | local-lmstudio | lmstudio | 32768 | base | 162 | 62.3% | exploratory | ok | True | 4812.8s |
| local_series_053 | qwen3-8b | local-lmstudio | lmstudio | 32768 | base | 162 | 71.6% | exploratory | ok | False | 5801.0s |
| local_series_053 | qwen3-8b | local-lmstudio | lmstudio | 32768 | base | 162 | 64.2% | exploratory | ok | False | 6099.8s |
| local_series_053 | qwen3.5-9b | local-lmstudio | lmstudio | 32768 | base | 162 | 36.4% | exploratory | ok | True | 6823.0s |
| local_series_053 | qwen3.5-9b | local-lmstudio | lmstudio | 32768 | base | 162 | 48.1% | exploratory | ok | False | 6994.6s |
| local_series_053 | qwen3.5-9b | local-lmstudio | lmstudio | 32768 | base | 162 | 46.9% | exploratory | ok | True | 6378.9s |
| local_series_053 | qwen3.5-9b | local-lmstudio | lmstudio | 32768 | base | 162 | 52.5% | exploratory | ok | False | 6555.4s |
| local_series_053 | qwen3.5-9b | local-lmstudio | lmstudio | 32768 | base | 162 | 45.1% | exploratory | ok | False | 7804.8s |
| local_series_053 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 162 | 78.4% | exploratory | ok | True | 4316.6s |
| local_series_053 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 162 | 92.0% | exploratory | ok | True | 14974.4s |
| local_series_053 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 162 | 81.5% | exploratory | ok | True | 3300.4s |
| local_series_053 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 162 | 81.5% | exploratory | ok | True | 15040.2s |
| local_series_053 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 162 | 80.9% | exploratory | ok | True | 7207.3s |
| local_series_053 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 162 | 80.2% | exploratory | ok | True | 14630.6s |
| local_series_053 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 162 | 82.1% | exploratory | ok | True | 6489.7s |
| local_series_053 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 162 | 96.3% | exploratory | ok | True | 15843.8s |
| local_series_053 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 162 | 82.7% | exploratory | ok | True | 7006.5s |
| local_series_053 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 162 | 83.3% | exploratory | ok | True | 6296.2s |
| local_series_053 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 162 | 88.9% | exploratory | ok | True | 590.8s |
| local_series_053 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | base | 162 | 85.8% | exploratory | ok | True | 6319.6s |
| local_series_053 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | lora | 162 | 80.9% | exploratory | ok | True | 4316.6s |
| local_series_053 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | lora | 162 | 79.6% | exploratory | ok | True | 14974.4s |
| local_series_053 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | lora | 162 | 89.5% | exploratory | ok | True | 15040.2s |
| local_series_053 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | lora | 162 | 79.6% | exploratory | ok | True | 14630.6s |
| local_series_053 | qwen3.6-35b-a3b | local-lmstudio | lmstudio | 32768 | lora | 162 | 87.7% | exploratory | ok | True | 15843.8s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 162 | 79.0% | exploratory | ok | True | 21237.6s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 162 | 79.0% | exploratory | ok | True | 10995.8s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 162 | 81.5% | exploratory | ok | True | 25507.1s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 162 | 81.5% | exploratory | ok | True | 13155.7s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 162 | 82.1% | exploratory | ok | True | 9660.9s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 162 | 84.0% | exploratory | ok | True | 28193.4s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 162 | 80.9% | exploratory | ok | True | 4931.5s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 162 | 85.8% | exploratory | ok | True | 11077.1s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 162 | 84.0% | exploratory | ok | True | 13770.4s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 162 | 94.4% | exploratory | ok | True | 14251.6s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 162 | 78.4% | exploratory | ok | True | 21237.6s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 162 | 82.1% | exploratory | ok | True | 25507.1s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 162 | 81.5% | exploratory | ok | True | 9660.9s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | lora | 162 | 82.7% | exploratory | ok | True | 28193.4s |
| local_series_053 | qwen35-9b-q4km | local-Vulkan | Vulkan | 32768 | base | 162 | 37.0% | exploratory | ok | False | 1090.3s |
| local_series_053 | qwen35-9b-q4km+qwen35_9b_b | local-Vulkan | Vulkan | 32768 | base | 162 | 37.0% | exploratory | ok | False | 2352.4s |
| local_series_053 | qwen35-9b-q4km+qwen35_9b_b | local-Vulkan | Vulkan | 32768 | lora | 162 | 34.0% | exploratory | ok | False | 2352.4s |
| local_series_053 | qwen35-9b-q4km+qwen35_9b_b | local-Vulkan | Vulkan | 32768 | base | 162 | 37.0% | exploratory | ok | False | 2251.0s |
| local_series_053 | qwen35-9b-q4km+qwen35_9b_b | local-Vulkan | Vulkan | 32768 | lora | 162 | 34.0% | exploratory | ok | False | 2251.0s |
| local_series_053 | qwen35-9b-q4km+qwen35_9b_b | local-Vulkan | Vulkan | 32768 | base | 162 | 37.0% | exploratory | ok | False | 2348.9s |
| local_series_053 | qwen35-9b-q4km+qwen35_9b_b | local-Vulkan | Vulkan | 32768 | lora | 162 | 35.2% | exploratory | ok | False | 2348.9s |
| local_series_053 | qwen35-9b-q4km-hardcases-r | local-Vulkan | Vulkan | 32768 | base | 162 | 37.0% | exploratory | ok | False | 2306.9s |
| local_series_053 | qwen35-9b-q4km-hardcases-r | local-Vulkan | Vulkan | 32768 | lora | 162 | 34.0% | exploratory | ok | False | 2306.9s |
| local_series_053 | qwen35-9b-q6k | local-Vulkan | Vulkan | 32768 | base | 162 | 30.9% | exploratory | ok | False | 23.5s |
| local_series_053 | qwen35-9b-q6k | local-Vulkan | Vulkan | 32768 | base | 162 | 30.9% | exploratory | ok | False | 2831.8s |
| local_series_053 | qwen35-9b-q6k | local-Vulkan | Vulkan | 32768 | base | 162 | 30.9% | exploratory | ok | False | 2758.0s |
| local_series_053 | qwen35-9b-q6k | local-Vulkan | Vulkan | 32768 | base | 162 | 30.9% | exploratory | ok | False | 2791.1s |
| local_series_053 | qwen35-9b-q6k | local-Vulkan | Vulkan | 32768 | lora | 162 | 34.0% | exploratory | ok | False | 2831.8s |
| local_series_053 | qwen35-9b-q6k | local-Vulkan | Vulkan | 32768 | lora | 162 | 32.7% | exploratory | ok | False | 2758.0s |
| local_series_053 | qwen35-9b-q6k | local-Vulkan | Vulkan | 32768 | lora | 162 | 34.6% | exploratory | ok | False | 2791.1s |
| local_series_053 | qwen35-9b-q8 | local-Vulkan | Vulkan | 32768 | base | 162 | 35.2% | exploratory | ok | False | 1374.4s |
| local_series_053 | qwen35-9b-q8 | local-Vulkan | Vulkan | 32768 | base | 162 | 35.2% | exploratory | ok | False | 2992.4s |
| local_series_053 | qwen35-9b-q8 | local-Vulkan | Vulkan | 32768 | base | 162 | 35.2% | exploratory | ok | False | 2854.6s |
| local_series_053 | qwen35-9b-q8 | local-Vulkan | Vulkan | 32768 | base | 162 | 35.2% | exploratory | ok | False | 2957.1s |
| local_series_053 | qwen35-9b-q8 | local-Vulkan | Vulkan | 32768 | lora | 162 | 34.0% | exploratory | ok | False | 2992.4s |
| local_series_053 | qwen35-9b-q8 | local-Vulkan | Vulkan | 32768 | lora | 162 | 32.7% | exploratory | ok | False | 2854.6s |
| local_series_053 | qwen35-9b-q8 | local-Vulkan | Vulkan | 32768 | lora | 162 | 33.3% | exploratory | ok | False | 2957.1s |
| local_series_053 | qwen35-9b-q8-hardcases-rep | local-Vulkan | Vulkan | 32768 | base | 162 | 35.2% | exploratory | ok | False | 2890.6s |
| local_series_053 | qwen35-9b-q8-hardcases-rep | local-Vulkan | Vulkan | 32768 | lora | 162 | 32.7% | exploratory | ok | False | 2890.6s |
| local_series_053 | qwen38-27b-q4km | local-CUDA | CUDA | 32768 | base | 162 | 70.4% | exploratory | ok | False | 9071.5s |
| local_series_053 | qwen38-27b-q4km | local-CUDA | CUDA | 32768 | base | 162 | 65.4% | exploratory | ok | False | 7080.7s |
| local_series_053 | qwen38-27b-q4km | local-CUDA | CUDA | 32768 | lora | 162 | 71.0% | exploratory | ok | False | 9071.5s |
| local_series_053 | qwen38-27b-q4km | local-CUDA | CUDA | 32768 | lora | 162 | 56.8% | exploratory | ok | False | 7080.7s |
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

## narrator_prior

| book | model | env | backend | ctx | arm | n | acc | evidence | valid | dirty | elapsed |
|---|---|---|---|---:|---|---:|---:|---|---|---|---:|
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | baseline | 400 | 57.2% | exploratory | ok | False | 2180.7s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | narrator | 400 | 60.2% | exploratory | ok | False | 2180.7s |
| local_tag_04 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | baseline | 99 | 64.6% | exploratory | ok | False | 1021.5s |
| local_tag_04 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | narrator | 99 | 65.7% | exploratory | ok | False | 1021.5s |
| local_series_0016 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | baseline | 139 | 51.8% | exploratory | ok | False | 842.4s |
| local_series_0016 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | narrator | 139 | 56.1% | exploratory | ok | False | 842.4s |
| local_series_053 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | baseline | 162 | 38.3% | exploratory | ok | False | 1783.8s |
| local_series_053 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | narrator | 162 | 38.9% | exploratory | ok | False | 1783.8s |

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
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 16384 | run1 | 396 | 56.1% | not_audited | n/a (pipeline output, not an ExperimentRecord) |  | s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 16384 | run2 | 396 | 56.1% | not_audited | n/a (pipeline output, not an ExperimentRecord) |  | s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 16384 | run3 | 396 | 56.1% | not_audited | n/a (pipeline output, not an ExperimentRecord) |  | s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 16384 | run4 | 396 | 56.1% | not_audited | n/a (pipeline output, not an ExperimentRecord) |  | s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 16384 | run5 | 396 | 56.1% | not_audited | n/a (pipeline output, not an ExperimentRecord) |  | s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 16384 | run6 | 396 | 56.1% | not_audited | n/a (pipeline output, not an ExperimentRecord) |  | s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 16384 | run7 | 396 | 56.1% | not_audited | n/a (pipeline output, not an ExperimentRecord) |  | s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 16384 | run8 | 396 | 56.1% | not_audited | n/a (pipeline output, not an ExperimentRecord) |  | s |

## qwen38_forced_choice

| book | model | env | backend | ctx | arm | n | acc | evidence | valid | dirty | elapsed |
|---|---|---|---|---:|---|---:|---:|---|---|---|---:|
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | base | 8 | 12.5% | exploratory | ok | False | 19.4s |
| local_series_053 | qwen3.8-27b | local-lmstudio | lmstudio | 32768 | tuned | 8 | 12.5% | exploratory | ok | False | 19.4s |

## reasoning_arms

| book | model | env | backend | ctx | arm | n | acc | evidence | valid | dirty | elapsed |
|---|---|---|---|---:|---|---:|---:|---|---|---|---:|
| local_series_0103 | gemma-3-27b | cloud-a6000-lmstudio | lmstudio | 16384 | baseline | 400 | 71.5% | exploratory | ok | False | 9454.9s |
| local_series_0103 | gemma-3-27b | cloud-a6000-lmstudio | lmstudio | 16384 | because | 400 | 72.2% | exploratory | ok | False | 9454.9s |
| local_series_0103 | gemma-3-27b | cloud-a6000-lmstudio | lmstudio | 16384 | scaffold | 400 | 68.2% | exploratory | ok | False | 9454.9s |
| local_series_0103 | gemma-3-27b | cloud-a6000-lmstudio | lmstudio | 16384 | scaffold_thinking | 400 | 68.2% | exploratory | ok | False | 9454.9s |
| local_series_0103 | gemma-3-27b | cloud-a6000-lmstudio | lmstudio | 16384 | thinking | 400 | 71.2% | exploratory | ok | False | 9454.9s |
| local_series_0103 | magistral-small | cloud-a6000-lmstudio | lmstudio | 16384 | baseline | 400 | 64.0% | exploratory | ok | False | 8256.2s |
| local_series_0103 | magistral-small | cloud-a6000-lmstudio | lmstudio | 16384 | because | 400 | 61.8% | exploratory | ok | False | 8256.2s |
| local_series_0103 | magistral-small | cloud-a6000-lmstudio | lmstudio | 16384 | scaffold | 400 | 52.0% | exploratory | ok | False | 8256.2s |
| local_series_0103 | magistral-small | cloud-a6000-lmstudio | lmstudio | 16384 | scaffold_thinking | 400 | 52.0% | exploratory | ok | False | 8256.2s |
| local_series_0103 | magistral-small | cloud-a6000-lmstudio | lmstudio | 16384 | thinking | 400 | 63.0% | exploratory | ok | False | 8256.2s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 16384 | baseline | 400 | 56.5% | exploratory | ok | True | 8588.7s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 16384 | because | 400 | 54.8% | exploratory | ok | True | 8588.7s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 16384 | scaffold | 400 | 52.5% | exploratory | ok | True | 8588.7s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 16384 | scaffold_thinking | 400 | 56.5% | exploratory | ok | True | 8588.7s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 16384 | thinking | 400 | 66.2% | exploratory | ok | True | 8588.7s |
| local_series_0103 | qwen3-32b | cloud-a6000-lmstudio | lmstudio | 16384 | baseline | 400 | 67.2% | exploratory | ok | False | 21565.9s |
| local_series_0103 | qwen3-32b | cloud-a6000-lmstudio | lmstudio | 16384 | because | 400 | 67.5% | exploratory | ok | False | 21565.9s |
| local_series_0103 | qwen3-32b | cloud-a6000-lmstudio | lmstudio | 16384 | scaffold | 400 | 57.8% | exploratory | ok | False | 21565.9s |
| local_series_0103 | qwen3-32b | cloud-a6000-lmstudio | lmstudio | 16384 | scaffold_thinking | 400 | 68.5% | exploratory | ok | False | 21565.9s |
| local_series_0103 | qwen3-32b | cloud-a6000-lmstudio | lmstudio | 16384 | thinking | 400 | 72.2% | exploratory | ok | False | 21565.9s |
| local_tag_04 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | baseline | 99 | 61.6% | exploratory | ok | False | 8280.2s |
| local_tag_04 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | because | 99 | 62.6% | exploratory | ok | False | 8280.2s |
| local_tag_04 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | scaffold | 99 | 56.6% | exploratory | ok | False | 8280.2s |
| local_tag_04 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | scaffold_thinking | 99 | 68.7% | exploratory | ok | False | 8280.2s |
| local_tag_04 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | thinking | 99 | 68.7% | exploratory | ok | False | 8280.2s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 16384 | baseline | 139 | 39.6% | exploratory | ok | True | 5021.5s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 16384 | because | 139 | 50.4% | exploratory | ok | True | 5021.5s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 16384 | scaffold | 139 | 41.0% | exploratory | ok | True | 5021.5s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 16384 | scaffold_thinking | 139 | 48.2% | exploratory | ok | True | 5021.5s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 16384 | thinking | 139 | 41.7% | exploratory | ok | True | 5021.5s |
| local_series_053 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | baseline | 162 | 43.2% | exploratory | ok | False | 12654.2s |
| local_series_053 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | because | 162 | 47.5% | exploratory | ok | False | 12654.2s |
| local_series_053 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | scaffold | 162 | 38.9% | exploratory | ok | False | 12654.2s |
| local_series_053 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | scaffold_thinking | 162 | 43.2% | exploratory | ok | False | 12654.2s |
| local_series_053 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | thinking | 162 | 38.9% | exploratory | ok | False | 12654.2s |

## reasoning_check

| book | model | env | backend | ctx | arm | n | acc | evidence | valid | dirty | elapsed |
|---|---|---|---|---:|---|---:|---:|---|---|---|---:|
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | plain | 396 | 58.1% | exploratory | ok | False | 3748.4s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | reasoned | 396 | 59.3% | exploratory | ok | False | 3748.4s |
| local_tag_04 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | plain | 99 | 62.6% | exploratory | ok | False | 1966.4s |
| local_tag_04 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | reasoned | 99 | 58.6% | exploratory | ok | False | 1966.4s |
| local_series_0016 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | plain | 139 | 51.1% | exploratory | ok | False | 1970.5s |
| local_series_0016 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | reasoned | 139 | 48.2% | exploratory | ok | False | 1970.5s |
| local_series_053 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | plain | 162 | 40.7% | exploratory | ok | False | 2902.2s |
| local_series_053 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | reasoned | 162 | 41.4% | exploratory | ok | False | 2902.2s |

## reexamine

| book | model | env | backend | ctx | arm | n | acc | evidence | valid | dirty | elapsed |
|---|---|---|---|---:|---|---:|---:|---|---|---|---:|
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 16384 | baseline | 139 | 49.6% | exploratory | ok | True | 2737.5s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 16384 | narration | 139 | 34.5% | exploratory | ok | True | 2737.5s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 16384 | narrator | 139 | 51.8% | exploratory | ok | True | 2737.5s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 16384 | prose | 139 | 47.5% | exploratory | ok | True | 2737.5s |
| local_series_0016 | qwen3-14b | local-lmstudio | lmstudio | 16384 | voting | 139 | 49.6% | exploratory | ok | True | 2737.5s |

## roster_quality

| book | model | env | backend | ctx | arm | n | acc | evidence | valid | dirty | elapsed |
|---|---|---|---|---:|---|---:|---:|---|---|---|---:|
| local_series_0103 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | augmented | 385 | 85.7% | exploratory | ok | False | 8051.1s |
| local_series_0103 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | generated | 385 | 84.9% | exploratory | ok | False | 8051.1s |
| local_series_0103 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | gold | 385 | 83.9% | exploratory | ok | False | 8051.1s |
| local_series_0103 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | inflated | 385 | 83.6% | exploratory | ok | False | 8051.1s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | augmented | 385 | 63.6% | provisional | ok | True | 4837.9s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | generated | 385 | 59.7% | provisional | ok | True | 4837.9s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | gold | 385 | 61.6% | provisional | ok | True | 4837.9s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | inflated | 385 | 61.0% | provisional | ok | True | 4837.9s |
| local_tag_04 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | augmented | 92 | 79.3% | exploratory | ok | False | 7535.3s |
| local_tag_04 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | generated | 92 | 80.4% | exploratory | ok | False | 7535.3s |
| local_tag_04 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | gold | 92 | 82.6% | exploratory | ok | False | 7535.3s |
| local_tag_04 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | inflated | 92 | 79.3% | exploratory | ok | False | 7535.3s |
| local_tag_04 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | augmented | 92 | 71.7% | provisional | ok | True | 2056.7s |
| local_tag_04 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | generated | 92 | 67.4% | provisional | ok | True | 2056.7s |
| local_tag_04 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | gold | 92 | 69.6% | provisional | ok | True | 2056.7s |
| local_tag_04 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | inflated | 92 | 66.3% | provisional | ok | True | 2056.7s |
| local_series_0016 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | augmented | 133 | 69.2% | exploratory | ok | False | 4930.5s |
| local_series_0016 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | generated | 133 | 69.2% | exploratory | ok | False | 4930.5s |
| local_series_0016 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | gold | 133 | 69.9% | exploratory | ok | False | 4930.5s |
| local_series_0016 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | inflated | 133 | 68.4% | exploratory | ok | False | 4930.5s |
| local_series_0016 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | augmented | 133 | 51.9% | provisional | ok | True | 2800.3s |
| local_series_0016 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | generated | 133 | 48.9% | provisional | ok | True | 2800.3s |
| local_series_0016 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | gold | 133 | 48.9% | provisional | ok | True | 2800.3s |
| local_series_0016 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | inflated | 133 | 48.1% | provisional | ok | True | 2800.3s |
| local_series_053 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | augmented | 162 | 62.3% | exploratory | ok | False | 10475.7s |
| local_series_053 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | generated | 162 | 59.9% | exploratory | ok | False | 10475.7s |
| local_series_053 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | gold | 162 | 66.7% | exploratory | ok | False | 10475.7s |
| local_series_053 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | inflated | 162 | 62.3% | exploratory | ok | False | 10475.7s |
| local_series_053 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | augmented | 162 | 45.1% | historical_only | ok | True | 7321.2s |
| local_series_053 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | generated | 162 | 40.7% | historical_only | ok | True | 7321.2s |
| local_series_053 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | gold | 162 | 42.6% | historical_only | ok | True | 7321.2s |
| local_series_053 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | inflated | 162 | 30.9% | historical_only | ok | True | 7321.2s |

## roster_warmup

| book | model | env | backend | ctx | arm | n | acc | evidence | valid | dirty | elapsed |
|---|---|---|---|---:|---|---:|---:|---|---|---|---:|
| local_series_0016 | ministral-3-14b-instruct-2 | local-lmstudio | lmstudio | 16384 | incremental | 139 | 41.0% | supported_measurement | ok | False | 8408.8s |
| local_series_0016 | ministral-3-14b-instruct-2 | local-lmstudio | lmstudio | 16384 | oracle | 139 | 46.8% | supported_measurement | ok | False | 8408.8s |
| local_series_0016 | ministral-3-14b-instruct-2 | local-lmstudio | lmstudio | 16384 | warm | 139 | 44.6% | supported_measurement | ok | False | 8408.8s |
| local_series_0016 | qwen3.5-9b-uncensored-hauh | local-lmstudio | lmstudio | 32768 | incremental | 139 | 27.3% | exploratory | ok | False | 1039.6s |
| local_series_0016 | qwen3.5-9b-uncensored-hauh | local-lmstudio | lmstudio | 32768 | oracle | 139 | 35.3% | exploratory | ok | False | 1039.6s |
| local_series_0016 | qwen3.5-9b-uncensored-hauh | local-lmstudio | lmstudio | 32768 | warm | 139 | 32.4% | exploratory | ok | False | 1039.6s |

## scene_cast

| book | model | env | backend | ctx | arm | n | acc | evidence | valid | dirty | elapsed |
|---|---|---|---|---:|---|---:|---:|---|---|---|---:|
| local_series_0103 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | full | 385 | 85.7% | exploratory | ok | False | 6197.0s |
| local_series_0103 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | scene | 385 | 84.9% | exploratory | ok | False | 6197.0s |
| local_series_0103 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | scene+2 | 385 | 86.8% | exploratory | ok | False | 6197.0s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | full | 385 | 63.6% | provisional | ok | True | 2178.2s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | full | 385 | 63.6% | provisional | ok | True | 2284.5s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | full | 385 | 66.0% | provisional | ok | True | 2094.8s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | scene | 385 | 66.0% | provisional | ok | True | 2178.2s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | scene | 385 | 62.3% | provisional | ok | True | 2284.5s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | scene | 385 | 63.1% | provisional | ok | True | 2094.8s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | scene+2 | 385 | 65.5% | provisional | ok | True | 2178.2s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | scene+2 | 385 | 63.1% | provisional | ok | True | 2284.5s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | scene+2 | 385 | 63.6% | provisional | ok | True | 2094.8s |
| local_tag_04 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | full | 92 | 81.5% | exploratory | ok | False | 5653.6s |
| local_tag_04 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | scene | 92 | 80.4% | exploratory | ok | False | 5653.6s |
| local_tag_04 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | scene+2 | 92 | 80.4% | exploratory | ok | False | 5653.6s |
| local_tag_04 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | full | 92 | 71.7% | provisional | ok | True | 1518.9s |
| local_tag_04 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | scene | 92 | 68.5% | provisional | ok | True | 1518.9s |
| local_tag_04 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | scene+2 | 92 | 68.5% | provisional | ok | True | 1518.9s |
| local_series_0016 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | full | 133 | 69.2% | exploratory | ok | False | 4011.9s |
| local_series_0016 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | scene | 133 | 62.4% | exploratory | ok | False | 4011.9s |
| local_series_0016 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | scene+2 | 133 | 70.7% | exploratory | ok | False | 4011.9s |
| local_series_0016 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | full | 133 | 51.9% | provisional | ok | True | 1690.7s |
| local_series_0016 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | full | 133 | 51.9% | provisional | ok | True | 1714.3s |
| local_series_0016 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | scene | 133 | 51.9% | provisional | ok | True | 1690.7s |
| local_series_0016 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | scene | 133 | 52.6% | provisional | ok | True | 1714.3s |
| local_series_0016 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | scene+2 | 133 | 52.6% | provisional | ok | True | 1690.7s |
| local_series_0016 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | scene+2 | 133 | 51.9% | provisional | ok | True | 1714.3s |
| local_series_053 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | full | 162 | 64.2% | exploratory | ok | False | 7587.4s |
| local_series_053 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | scene | 162 | 54.9% | exploratory | ok | False | 7587.4s |
| local_series_053 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | scene+2 | 162 | 62.3% | exploratory | ok | False | 7587.4s |
| local_series_053 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | full | 162 | 45.1% | historical_only | ok | True | 3728.1s |
| local_series_053 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | scene | 162 | 38.9% | historical_only | ok | True | 3728.1s |
| local_series_053 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | scene+2 | 162 | 40.7% | historical_only | ok | True | 3728.1s |

## segmentation_crossover

| book | model | env | backend | ctx | arm | n | acc | evidence | valid | dirty | elapsed |
|---|---|---|---|---:|---|---:|---:|---|---|---|---:|
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 16384 | seg=gemma,attr=gemma,t=0.0,rep=1 | 399 | 58.6% | historical_only | ok | False | 1832.5s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 16384 | seg=gemma,attr=gemma,t=0.0,rep=2 | 399 | 58.6% | historical_only | ok | False | 1832.5s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 16384 | seg=gemma,attr=gemma,t=0.6,rep=1 | 399 | 57.1% | historical_only | ok | False | 1832.5s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 16384 | seg=gemma,attr=gemma,t=0.6,rep=2 | 399 | 57.9% | historical_only | ok | False | 1832.5s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 16384 | seg=gemma,attr=gemma,t=0.6,rep=3 | 399 | 59.4% | historical_only | ok | False | 1832.5s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 16384 | seg=gemma,attr=qwen,t=0.0,rep=1 | 399 | 60.9% | historical_only | ok | False | 1832.5s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 16384 | seg=gemma,attr=qwen,t=0.0,rep=2 | 399 | 60.9% | historical_only | ok | False | 1832.5s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 16384 | seg=gemma,attr=qwen,t=0.6,rep=1 | 399 | 60.7% | historical_only | ok | False | 1832.5s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 16384 | seg=gemma,attr=qwen,t=0.6,rep=2 | 399 | 60.7% | historical_only | ok | False | 1832.5s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 16384 | seg=gemma,attr=qwen,t=0.6,rep=3 | 399 | 59.9% | historical_only | ok | False | 1832.5s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 16384 | seg=qwen,attr=gemma,t=0.0,rep=1 | 399 | 56.6% | historical_only | ok | False | 1832.5s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 16384 | seg=qwen,attr=gemma,t=0.0,rep=2 | 399 | 56.6% | historical_only | ok | False | 1832.5s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 16384 | seg=qwen,attr=gemma,t=0.6,rep=1 | 399 | 55.9% | historical_only | ok | False | 1832.5s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 16384 | seg=qwen,attr=gemma,t=0.6,rep=2 | 399 | 56.6% | historical_only | ok | False | 1832.5s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 16384 | seg=qwen,attr=gemma,t=0.6,rep=3 | 399 | 57.4% | historical_only | ok | False | 1832.5s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 16384 | seg=qwen,attr=qwen,t=0.0,rep=1 | 399 | 58.4% | historical_only | ok | False | 1832.5s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 16384 | seg=qwen,attr=qwen,t=0.0,rep=2 | 399 | 58.4% | historical_only | ok | False | 1832.5s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 16384 | seg=qwen,attr=qwen,t=0.6,rep=1 | 399 | 58.6% | historical_only | ok | False | 1832.5s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 16384 | seg=qwen,attr=qwen,t=0.6,rep=2 | 399 | 57.9% | historical_only | ok | False | 1832.5s |
| local_series_0103 | qwen3-14b | local-lmstudio | lmstudio | 16384 | seg=qwen,attr=qwen,t=0.6,rep=3 | 399 | 58.1% | historical_only | ok | False | 1832.5s |

## tag_priority

| book | model | env | backend | ctx | arm | n | acc | evidence | valid | dirty | elapsed |
|---|---|---|---|---:|---|---:|---:|---|---|---|---:|
| local_series_0103 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | baseline | 396 | 82.6% | exploratory | ok | False | 4007.5s |
| local_series_0103 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | tagfirst | 396 | 82.8% | exploratory | ok | False | 4007.5s |
| local_series_0103 | magistral-small | local-llamacpp-hip | llama.cpp-hip | 16384 | baseline | 396 | 70.7% | exploratory | ok | True | 2667.2s |
| local_series_0103 | magistral-small | local-llamacpp-hip | llama.cpp-hip | 16384 | tagfirst | 396 | 68.9% | exploratory | ok | True | 2667.2s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | baseline | 396 | 63.4% | exploratory | ok | False | 1803.9s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | baseline | 396 | 62.4% | exploratory | ok | False | 1782.1s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | baseline | 396 | 62.4% | exploratory | ok | False | 1781.9s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | baseline | 400 | 56.5% | exploratory | ok | True | 1887.0s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | tagfirst | 396 | 62.4% | exploratory | ok | False | 1803.9s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | tagfirst | 396 | 62.4% | exploratory | ok | False | 1782.1s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | tagfirst | 396 | 62.4% | exploratory | ok | False | 1781.9s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | tagfirst | 400 | 63.0% | exploratory | ok | True | 1887.0s |
| local_tag_04 | magistral-small | local-llamacpp-hip | llama.cpp-hip | 16384 | baseline | 99 | 68.7% | exploratory | ok | True | 1642.5s |
| local_tag_04 | magistral-small | local-llamacpp-hip | llama.cpp-hip | 16384 | tagfirst | 99 | 64.6% | exploratory | ok | True | 1642.5s |
| local_tag_04 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | baseline | 99 | 64.6% | exploratory | ok | False | 913.0s |
| local_tag_04 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | tagfirst | 99 | 65.7% | exploratory | ok | False | 913.0s |
| local_series_0016 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | baseline | 136 | 67.6% | exploratory | ok | False | 2362.9s |
| local_series_0016 | llama-3.3-70b | cloud-a6000-llamacpp-cuda | llama.cpp-cuda on- | 16384 | tagfirst | 136 | 66.2% | exploratory | ok | False | 2362.9s |
| local_series_0016 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | baseline | 139 | 51.1% | exploratory | ok | True | 1073.2s |
| local_series_0016 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | tagfirst | 139 | 45.3% | exploratory | ok | True | 1073.2s |
| local_series_053 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | baseline | 162 | 40.7% | exploratory | ok | False | 1891.9s |
| local_series_053 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 32768 | tagfirst | 162 | 43.2% | exploratory | ok | False | 1891.9s |

## two_by_two

| book | model | env | backend | ctx | arm | n | acc | evidence | valid | dirty | elapsed |
|---|---|---|---|---:|---|---:|---:|---|---|---|---:|
| local_series_0016 | qwen3.5-9b-uncensored-hauh | local-lmstudio | lmstudio |  | A | 139 | 19.4% | exploratory | ['no LM Studio load state recorded', 'en | True | 698.2s |
| local_series_0016 | qwen3.5-9b-uncensored-hauh | local-lmstudio | lmstudio |  | B | 139 | 2.2% | exploratory | ['no LM Studio load state recorded', 'en | True | 698.2s |
| local_series_0016 | qwen3.5-9b-uncensored-hauh | local-lmstudio | lmstudio |  | C | 139 | 34.5% | exploratory | ['no LM Studio load state recorded', 'en | True | 698.2s |
| local_series_0016 | qwen3.5-9b-uncensored-hauh | local-lmstudio | lmstudio |  | D | 139 | 18.7% | exploratory | ['no LM Studio load state recorded', 'en | True | 698.2s |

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

## voting

| book | model | env | backend | ctx | arm | n | acc | evidence | valid | dirty | elapsed |
|---|---|---|---|---:|---|---:|---:|---|---|---|---:|
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | greedy | 400 | 55.8% | exploratory | ok | False | 6517.4s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | vote3 | 400 | 58.0% | exploratory | ok | False | 6517.4s |
| local_series_0103 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | vote5 | 400 | 57.8% | exploratory | ok | False | 6517.4s |
| local_tag_04 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | greedy | 99 | 64.6% | exploratory | ok | False | 1607.3s |
| local_tag_04 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | vote3 | 99 | 63.6% | exploratory | ok | False | 1607.3s |
| local_series_0016 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | greedy | 139 | 47.5% | exploratory | ok | False | 3221.3s |
| local_series_0016 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | vote3 | 139 | 48.9% | exploratory | ok | False | 3221.3s |
| local_series_0016 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | vote5 | 139 | 48.9% | exploratory | ok | False | 3221.3s |
| local_series_053 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | greedy | 162 | 40.7% | exploratory | ok | False | 2872.6s |
| local_series_053 | qwen3-14b | local-llamacpp-hip | llama.cpp-hip | 16384 | vote3 | 162 | 38.3% | exploratory | ok | False | 2872.6s |

## Not indexed

These artifacts exist and hold real results; this table only represents per-arm attribution accuracy, so they cannot be rendered as rows. Read them directly.

| artifact | why |
|---|---|
| `adapter_listening.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `adapter_listening_ratings.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `adapter_listening_v2.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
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
| `background_speakers_eval.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `background_speakers_threepass.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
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
| `cascade_state__local_series_0103__a6000-batchtrig.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `cascade_state__local_series_0103__a6000-contig.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `cascade_state__local_series_0103__local-batchtrig.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `cascade_state__local_series_0103__local-bt-rep1.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `cascade_state__local_series_0103__local-bt-rep2.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `cascade_state__local_series_0103__thunder-a6000.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `cascade_state__local_series_0103__tuned-cheap-arm.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `cascade_state__local_tag_04__a6000-batchtrig.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `cascade_state__local_tag_04__a6000-newbook.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `cascade_state__local_tag_04__local-batchtrig.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `cascade_state__local_tag_04__tuned-cheap-arm.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `cascade_state__local_series_0016__a6000-batchtrig.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `cascade_state__local_series_0016__a6000-contig.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `cascade_state__local_series_0016__local-batchtrig.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `cascade_state__local_series_0016__thunder-a6000.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `cascade_state__local_series_0016__tuned-cheap-arm.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `cascade_state__local_series_053__a6000-batchtrig.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `cascade_state__local_series_053__a6000-newbook.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `cascade_state__local_series_053__local-batchtrig.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `cascade_state__local_series_053__tuned-cheap-arm.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `chapter_cuts_20260914.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `chapter_cuts_cleangold_20260914.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `chapter_manifest.json` | SKIPPED: not a result object (list) |
| `chapter_validation.json` | SKIPPED: 'rows' is not a list of scored arms |
| `character_distinctiveness.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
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
| `dialogue_attribution.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `dialogue_attribution_library.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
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
| `earcheck_separator_key.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `earcheck_separator_package.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `earcheck_separator_results.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `ecapa_duration_confound.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `elson_trigram__local_series_0103.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `elson_trigram__local_tag_04.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `elson_trigram__local_series_0016.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `elson_trigram__local_series_053.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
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
| `honest_retrains_listening_20260912.json` | SKIPPED: 'rows' is not a list of scored arms |
| `identity_recheck__breathy_alto_50s_f_fantasy__seed20260902.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `identity_recheck__husky_baritone_20s_m_supernatural__seed20260902.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `identity_recheck__husky_tenor_30s_m__seed20260902.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `identity_recheck__silky_baritone_45s_m__seed20260902.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `identity_recheck__velvety_mezzo_30s_f_gothic__seed20260902.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `identity_recheck__warm_baritone_30s_m_3__seed20260902.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `identity_recheck__warm_baritone_40s_m_1__seed20260902.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `identity_recheck__warm_baritone_50s_m_gothic__seed20260902.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `instruct_audit_20260918.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `instruct_listening.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `instruct_listening_fixed.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `instruct_value.json` | SKIPPED: 'rows' is not a list of scored arms |
| `instruct_value_seeded.json` | SKIPPED: 'rows' is not a list of scored arms |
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
| `lexicon_candidates.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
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
| `longref__en_generate.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `longref__en_score.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `longref__ja_generate.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `longref__ja_score.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `longref__zh_generate.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `longref__zh_score.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `lora_merge_speed_probe__9070xt-20260912-fixed.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `lora_merge_speed_probe__9070xt-20260912.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `lora_scale_sweep__r32_seed20260904__local_series_0103__20260908.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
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
| `name_variant_triage.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `nonprose_category_expansion.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `nonprose_category_expansion_pilot.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `nonprose_gate.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `nonprose_mechanism.json` | SKIPPED: 'rows' is not a list of scored arms |
| `nonprose_replication.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `nonprose_replication_pilot.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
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
| `pitch_profile_matrix.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `pitch_profile_matrix_pilot.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `pitch_quality_SSB0748.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pitch_quality_longref.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pitch_quality_probe.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pitch_quality_probe_n200.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pitch_separation.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pitch_stability.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `pr308_narration_context__local_series_0016_local_tag_04__current.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `production_trigram_audit.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `proper_noun_pronunciation.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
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
| `ref_clip_edges.json` | SKIPPED: 'rows' is not a list of scored arms |
| `ref_clip_match.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_audit.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_intervention__husky_baritone_20s_m_anime.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_intervention_sharp.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_rank1_all21.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_rank1_pilot.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `reference_rank2_failed.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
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
| `respelling_dot_allrows_n1600.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `respelling_e_row__ay.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `respelling_e_row__ay_n1200.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `respelling_e_row__ay_n1600.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `respelling_e_row__ay_n800.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `respelling_e_row__ay_sample2.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `respelling_e_row__e.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `respelling_e_row__ei.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `respelling_earcheck.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `respelling_five_terms_ja.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `respelling_five_terms_unattributed.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `respelling_hyphen_allrows_n1600.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `respelling_measure.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `respelling_measure_rescored.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `respelling_measure_shipped_neither_20260913.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `respelling_none_allrows.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `respelling_none_allrows_n1600.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `respelling_none_allrows_n3200.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `respelling_pauses.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `respelling_pauses_allrows.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `respelling_pauses_allrows_4arm.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `respelling_pauses_separators.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `respelling_pauses_separators_3arm.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `respelling_rule_b.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `respelling_rule_b_rescored.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `respelling_selectivity.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `respelling_separator__dot.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `respelling_separator__none.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `respelling_separator__none_n400.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `respelling_separator__space.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `respelling_space_allrows_n1600.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `retrain_bad_refs.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `retrain_honest.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `retrain_rebuild_group.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `retrofit_dialogue_map.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `riqua_coverage.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `robotic_proxy_clips.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `roster_order_bias.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `run_lengths.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `satella_quality_probe.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `satella_quality_probe_n10.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `satella_quality_ratings.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `satella_quality_ratings_n10.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `scale_vs_register.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `scene_aware_casting.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `scene_narrowing_w3200.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `script_text_fidelity.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `script_text_fidelity_fresh.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `second_english__husky_baritone_50s_m_military_generate.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `second_english__husky_soprano_20s_f_generate.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `second_english__silky_alto_40s_f_generate.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `second_english__silky_baritone_30s_m_generate.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `second_english__silky_baritone_40s_m_scifi_generate.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `second_english__warm_baritone_30s_m_1_generate.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `second_english__warm_baritone_30s_m_scifi_generate.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `second_english__warm_baritone_50s_m_generate.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `second_rater_listening.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `second_rater_ratings.json` | SKIPPED: 'rows' is not a list of scored arms |
| `seed_instruction_controls.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `segmentation_classifier.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `selection_gap_recheck.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `shipped_book_lexicon_coverage.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `shipped_term_triage.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `shipping_readiness.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `shipping_voices_listening_20260912.json` | SKIPPED: 'rows' is not a list of scored arms |
| `simd_benchmark.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `source_coverage_single.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `source_encoding_audit.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `split_quote_evidence.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `stack_overlap.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `stage6_instruction_source.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `stage6_scene_aware_casting.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `statistic_discriminability.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `symbolization.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `symbolization_owari.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `text_audio_alignment_pilot.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `three_pass_vs_single.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `three_pass_vs_single_fallback.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `three_pass_vs_single_local_tag_04.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `three_pass_vs_single_mapped.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `three_pass_vs_single_pdnc.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `three_pass_vs_single_pdnc_resumed.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `three_pass_vs_single_qwen3.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `thunder_attribution_verification__20260930.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `thunder_audio_verification__20260930.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `thunder_completed_followups_verification__20260930.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `thunder_completed_quality_verification__20260930.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `thunder_cpu_followups_verification__20260930.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `thunder_fullchapter_speed_verification__20260930.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `thunder_identity_verification__20260930.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `thunder_japanese_development_verification__20260930.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `thunder_listening_followup_verification__20260930.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `tight_gate__local_dataset_036_poon_local_source_032_rise_of_the_weakest_sum_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_036_poon_local_source_032_rise_of_the_weakest_sum_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_036_poon_local_source_032_rise_of_the_weakest_sum_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_036_poon_local_source_032_rise_of_the_weakest_sum_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_amy_landon_a_local_source_011_local_source_011_book__s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_amy_landon_a_local_source_011_local_source_011_book__s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_amy_landon_a_local_source_011_local_source_011_book__s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_amy_landon_a_local_source_011_local_source_011_book__s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_030_nishii_local_source_026_angel__the_official_movi_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_030_nishii_local_source_026_angel__the_official_movi_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_030_nishii_local_source_026_angel__the_official_movi_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_030_nishii_local_source_026_angel__the_official_movi_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_031_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_031_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_031_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_031_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_local_source_034__char1_vol0_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_local_source_034__char1_vol0_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_local_source_034__char1_vol0_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_local_source_034__char1_vol0_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_017_leigh_local_book_c_char1_vol01_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_017_leigh_local_book_c_char1_vol01_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_017_leigh_local_book_c_char1_vol01_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_017_leigh_local_book_c_char1_vol01_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_033_j__local_source_029_local_source_029_summon_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_033_j__local_source_029_local_source_029_summon_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_033_j__local_source_029_local_source_029_summon_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_033_j__local_source_029_local_source_029_summon_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_local_source_025__char1_vo_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_local_source_025__char1_vo_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_local_source_025__char1_vo_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_local_source_025__char1_vo_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_039_kurt_local_book_b_char1_vol01_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_039_kurt_local_book_b_char1_vol01_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_039_kurt_local_book_b_char1_vol01_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_039_kurt_local_book_b_char1_vol01_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_040_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_040_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_040_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_040_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_057_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_057_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_057_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_058_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_058_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_058_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_047_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_047_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_047_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_047_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_053_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_053_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_053_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_048_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_048_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_048_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_048_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_002_woo_zeller_red_winter__the_local_source_002___s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_002_woo_zeller_red_winter__the_local_source_002___s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_002_woo_zeller_red_winter__the_local_source_002___s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_002_woo_zeller_red_winter__the_local_source_002___s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_010_local_source_009_the_day__a_local_source_009_isek_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_010_local_source_009_the_day__a_local_source_009_isek_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_010_local_source_009_the_day__a_local_source_009_isek_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_010_local_source_009_the_day__a_local_source_009_isek_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_j_local_book_a_pair_local_book_a_vol__10_char1_vol01_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_j_local_book_a_pair_local_book_a_vol__10_char1_vol01_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_j_local_book_a_pair_local_book_a_vol__10_char1_vol01_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_j_local_book_a_pair_local_book_a_vol__10_char1_vol01_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_j_local_book_a_pair_local_book_a_vol__10_char2_vol01_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_j_local_book_a_pair_local_book_a_vol__10_char2_vol01_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_j_local_book_a_pair_local_book_a_vol__10_char2_vol01_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_j_local_book_a_pair_local_book_a_vol__10_char2_vol01_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_043_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_043_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_043_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_043_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_049_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_049_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_049_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_049_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_john_lee_local_source_014_book_1__b01n264ee_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_john_lee_local_source_014_book_1__b01n264ee_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_john_lee_local_source_014_book_1__b01n264ee_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_john_lee_local_source_014_book_1__b01n264ee_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_jon_local_source_012_and_other_stories__05934163_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_jon_local_source_012_and_other_stories__05934163_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_jon_local_source_012_and_other_stories__05934163_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_jon_local_source_012_and_other_stories__05934163_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_021_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_021_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_021_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_021_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_027_reading_local_book_g_pair_char1_vol_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_027_reading_local_book_g_pair_char1_vol_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_027_reading_local_book_g_pair_char1_vol_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_027_reading_local_book_g_pair_char1_vol_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_046_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_046_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_046_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_046_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_041_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_041_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_041_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_041_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_local_source_023_out_of_house_and_local_source_023_the_vamp_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_local_source_023_out_of_house_and_local_source_023_the_vamp_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_local_source_023_out_of_house_and_local_source_023_the_vamp_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_local_source_023_out_of_house_and_local_source_023_the_vamp_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_037_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_037_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_037_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_037_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_050_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_050_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_050_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_050_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_051_local_source_043__local_source_043_s_end__prelu_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_051_local_source_043__local_source_043_s_end__prelu_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_051_local_source_043__local_source_043_s_end__prelu_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_014_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_014_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_014_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_014_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_004_kramer_the_local_book_d_char1_vol01_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_004_kramer_the_local_book_d_char1_vol01_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_004_kramer_the_local_book_d_char1_vol01_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_004_kramer_the_local_book_d_char1_vol01_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_006_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_006_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_006_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_006_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_052_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_052_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_052_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_023_local_source_021_sales_on_super_local_source_021_2__sup_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_023_local_source_021_sales_on_super_local_source_021_2__sup_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_023_local_source_021_sales_on_super_local_source_021_2__sup_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_023_local_source_021_sales_on_super_local_source_021_2__sup_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_024_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_024_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_024_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_024_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_local_source_028_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_local_source_028_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_local_source_028_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_local_source_028_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_001_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_001_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_001_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_001_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_016_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_016_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_016_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_016_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_035_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_035_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_035_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_035_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_034_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_034_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_034_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_034_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_local_source_020__char1_vo_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_local_source_020__char1_vo_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_local_source_020__char1_vo_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_local_source_020__char1_vo_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_local_source_020__char2_vo_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_local_source_020__char2_vo_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_local_source_020__char2_vo_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_local_source_020__char2_vo_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_local_source_007__cha_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_local_source_007__cha_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_local_source_007__cha_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_local_source_007__cha_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_local_source_003__char1_v_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_local_source_003__char1_v_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_local_source_003__char1_v_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_local_source_003__char1_v_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_005_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_005_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_005_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_005_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_local_audio_018_c_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_local_audio_018_c_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_local_audio_018_c_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_local_audio_018_c_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_054_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_054_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_054_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_055_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_055_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_055_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_026_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_026_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_026_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_026_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_018_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_018_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_018_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_018_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_local_source_008__char1_vo_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_local_source_008__char1_vo_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_local_source_008__char1_vo_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_local_source_008__char1_vo_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_011_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_011_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_011_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_011_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_local_source_018__char1_vol0_s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_local_source_018__char1_vol0_s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_local_source_018__char1_vol0_s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__narrator_local_source_018__char1_vol0_s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_044_local_source_040_the_local_source_040_at_the_edge_of__s20260905__control.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_044_local_source_040_the_local_source_040_at_the_edge_of__s20260905__half.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_044_local_source_040_the_local_source_040_at_the_edge_of__s20260905__middle.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tight_gate__local_dataset_044_local_source_040_the_local_source_040_at_the_edge_of__s20260905__tight.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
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
| `time_skip_traits.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `time_skip_traits_v2.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `time_skip_traits_v3.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `time_split__warm_baritone_30s_m_1_generate.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tone_spread_sensitivity.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `training_composition.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `training_determinism.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `trivial_baselines.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `tts_batch_quality__tnr0-a6000-20260929.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `tts_batch_quality_control__tnr0-a6000-20260929.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `tts_boundary_audit.json` | NOT INDEXED: no 'rows' list - this table only represents per-arm attribution results |
| `tts_output_validation_adapter_seed20260925.json` | SKIPPED: 'rows' is not a list of scored arms |
| `tts_output_validation_control_seed20260925.json` | SKIPPED: 'rows' is not a list of scored arms |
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
| `validation_baseline.json` | SKIPPED: 'rows' is not a list of scored arms |
| `validation_manifest.json` | SKIPPED: not a result object (list) |
| `validation_smoke.json` | SKIPPED: 'rows' is not a list of scored arms |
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
| `weak_supervision.json` | SKIPPED: 'rows' is not a list of scored arms |
| `wider_tts_NARRATOR.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `wider_tts__test_voice.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `wider_tts_pilot_lora.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
| `wp2021_coverage.json` | NOT INDEXED: TTS provenance artifact; read its per-book/category summary directly |
