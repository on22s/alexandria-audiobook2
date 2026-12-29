# Results

Use the [model guide](Which-Model-For-Your-Card.md) to pick a model by GPU
memory. Use these results to compare prompts, adapters, voice quality and
run times. Each result applies to the named test set. For details, see the
[results index](../../RESULTS_INDEX.md), [recipes](../../RECIPES.md)
and [earlier attribution tables](../results/attribution-history.md).

[Prompt comparisons](#prompt-comparisons) · [Adapter tests](#paired-adapter-results-on-nine-pdnc-novels) · [Hosted models](#hosted-api-baselines) · [Speech quality](#speech-quality) · [Run times](#run-times)

## How to read these tables

- **Accuracy** counts unanswered or invalid lines as wrong.
- **Base** and **adapter** use the same served model and test set. The base
  run disables the adapter by setting its scale to 0.
- **Two results are comparable only if** the test set, prompt variant, decoding settings and
  output format all match. The prompt is always shown, because adapters are prompt-specific.
- **Default settings**, unless a row says otherwise:
  - temperature 0;
  - batch size 25 and at most 4,096 output tokens;
  - a JSON schema on every request;
  - 40 evenly spaced windows per book.
- **Reasoning:** "off" means no reasoning; "low" means the provider's low setting, with the
  server budget at 1,024 tokens where recorded. No high-reasoning results are included.

On September 28, 2026, the project rescored five pairs of names.
For example, PDNC lists "Small" separately from the speaking character
Jonathan Small. The scorer now accepts that short name. This changed ten
adapter verdicts. The paired table uses the revised scores.

## Prompt comparisons

The [September 18 prompt tests](../../RECIPES.md#prompt-variants--bases-complete-cells-2026-09-18)
used 768 labeled lines across four books, 25 lines per request, a JSON
schema and no adapter. These exploratory results used low reasoning with
a 1,024-token server budget unless noted. The last two rows include the
later prompt change in #616. The figures show speaker accuracy.

| Model | File size | `default` | `michel2_full` | Other measurements |
|---|---:|---:|---:|---|
| DeepSeek v4-pro | Hosted | 91.1% | 94.9% | Both with thinking off. Low thinking with an 8k budget scored 95.4%. Each run cost about $0.50 to $0.75 at the time. |
| Qwen3.8-27B UD-Q4_K_M | 16.5 GB | 82.9% | 89.8% | `michel2` scored 90.9%. The worked example in `michel2_shot` scored 94.4% on one book. |
| Qwen3.6-35B-A3B UD-Q4_K_XL | 22.4 GB | No result | 89.6% | All results in this row used temperature 0.6. `michel2` scored 87.5% and `michel2_shot` scored 86.6%. |
| Muse-Glimmer-30B UD-Q3_K_XL | 13.4 GB | 81.5% | 90.5% | `michel2` scored 86.6% with reasoning and 72.1% without it. See [Muse settings](Setup-and-Serving.md#serving-muse-glimmer-30b). |
| Qwen3-14B Q4_K_M | 9.0 GB | 66.1% | 82.0% | The larger prompt added about 16 percentage points. |
| Qwen3.5-9B Q4_K_M | 5.7 GB | 62.6% | 74.9% | Before #616 the full prompt scored 71.9% overall and 46.9% on the hardest book. |
| Qwen3-8B Q4_K_M | 5.0 GB | 60.8% | 77.0% | Before #616 the full prompt scored 71.7% overall and 62.3% on the hardest book. |

The default in Setup since September 19 is `michel2_full`. It adds about
2,000 characters of surrounding text. Qwen3.8 scored higher with `michel2`.
A worked example helped on some passages but reduced accuracy on other models.

At temperature 0, two A6000 cards running the same build of Muse Q4_K_M
returned identical predictions on all 352 lines in the
[repeat test](../../RECIPES.md#temperature-0-is-exactly-deterministic-within-one-architecture).
Changing the GPU architecture can change the answers.

Match adapters to their training prompt. In the four-book test, the Qwen3-14B
`attrv1` adapter with `default` gained 8.1, 8.6 and 8.8 points at reasoning
budgets of 512, 1,024 and 2,048 tokens. It showed no gain with `michel2_full`.
Qwen3-8B Q4_K_M gained 5.3 points with its window25 adapter.
The Muse IQ2_XXS adapter gained 61.9 points when the base frequently
failed to return valid answers. Compare [prompt and adapter effects](Prompts-and-Adapters.md)
and [Muse quantization results](../results/muse-quant-baselines.md)
before applying a result to another test set.

### Local and hosted models

[Goal 4.2](../../GOALS.md) compares the best local accuracy with the best
hosted accuracy for each book. On September 18 the ratios were 97.3%, 97.5%,
94.5% and 92.9% on the four books. Two fell below the 95% target.

The September 28 comparison used 12 windows from each of 28 PDNC novels.
Qwen3.8-27B UD-Q3_K_XL reached at least 95% of DeepSeek v4-pro's accuracy
on 19 books. The nine-novel panel below uses 40 windows per book.

## Paired adapter results on nine PDNC novels

All rows: nine PDNC novels, 2,655 lines, the `michel2_full` prompt, same server for both arms.
The p-value is an exact sign test on the lines where the two arms disagree (fixed / broken).
Adapter names follow the training-prompt labels in
[Hugging Face releases](Hugging-Face-Releases.md).

| model | quant | adapter | reasoning | lines | base | adapter | change | fixed / broken, p | artifact |
|---|---|---|---|---:|---:|---:|---:|---|---|
| Qwen3-8B | Q8_0 | window25 `michel2v2` | low | 2,655 | 77.2% | 83.9% | **+6.7** | +378/−201, p=2e-13 | `qwen3-8b-window25-michel2v2-q8_0-paired-michel2_full-tnr-0-pdnc9-20260928` |
| Qwen3-8B | Q4_K_M | window25 `michel2v2` | low | 2,655 | 76.6% | 82.8% | **+6.2** | +372/−207, p=7e-12 | `qwen3-8b-q4km-window25-paired-michel2_full-post616-pdnc9-local9070xt-20260926` |
| Qwen3-8B | UD-Q3_K_XL | window25 `michel2v2` | low | 2,655 | 71.8% | 80.8% | **+9.0** | +456/−218, p=3e-20 | `qwen3-8b-ud-q3kxl-window25-michel2v2-paired-michel2_full-pdnc9-local9070xt-20260928` |
| Qwen3-8B | Q3_K_M | window25 `michel2v2` | low | 2,655 | 72.3% | 83.4% | **+11.0** | +476/−183, p=6e-31 | `qwen3-8b-window25-michel2v2-q3km-paired-michel2_full-tnr-0-pdnc9-20260928` |
| Qwen3-8B | UD-IQ3_XXS | window25 `michel2v2` | low | 2,655 | 66.7% | 79.9% | **+13.2** | +539/−189, p=8e-40 | `qwen3-8b-window25-michel2v2-ud-iq3xxs-paired-michel2_full-tnr-4-pdnc9-20260928` |
| Qwen3-8B | Q2_K | window25 `michel2v2` | low | 2,655 | 62.5% | 73.0% | **+10.5** | +575/−296, p=2e-21 | `qwen3-8b-window25-michel2v2-q2k-paired-michel2_full-tnr-2-pdnc9-20260928` |
| Qwen3-8B | UD-Q2_K_XL (seed 1) | window25 `michel2v2` | low | 2,655 | 62.3% | 74.5% | **+12.2** | +597/−274, p=2e-28 | `qwen3-8b-window25-michel2v2-ud-q2kxl-paired-michel2_full-tnr-2-pdnc9-20260928` |
| Qwen3-8B | UD-Q2_K_XL (seed 2, A100) | window25 `michel2v2` | low | 2,655 | 65.0% | 77.0% | **+11.9** | +530/−213, p=5e-32 | `qwen3-8b-window25-michel2v2-seed2-ud-q2kxl-paired-michel2_full-tnr-1-a100-pdnc9-20260928` |
| Qwen3-8B | UD-IQ2_M | window25 `michel2v2` | low | 2,655 | 60.0% | 75.9% | **+15.9** | +644/−223, p=4e-48 | `qwen3-8b-window25-michel2v2-ud-iq2m-paired-michel2_full-tnr-2-pdnc9-20260928` |
| Qwen3.8-27B | Q4_K_M | `michel2v1` | off | 2,655 | 94.4% | 95.9% | **+1.5** | +68/−29, p=9e-5 | `qwen38-q4km-off-michel2_full-pdnc9-tnr4-20260922` |
| Qwen3.8-27B | Q4_K_M | `michel2v1` | low | 2,655 | 95.8% | 96.4% | **+0.6** | +59/−44, p=0.17 | `qwen38-q4km-on-michel2_full-pdnc9-tnr4-20260922` |
| Qwen3.8-27B | UD-Q3_K_XL | `michel2v1` | low | 2,655 | 95.3% | 96.1% | **+0.8** | +66/−45, p=0.057 | `qwen38-q3kxl-on-michel2_full-pdnc9-tnr2-20260922` |
| Qwen3.8-27B | Q2_K_XL | `michel2v1` | low | 2,655 | 93.8% | 93.9% | **+0.1** | +91/−88, p=0.88 | `qwen38-rightsclean-michel2-q2kxl-paired-michel2_full-tnr-0q-pdnc9-20260924` |
| Qwen3.8-27B | UD-IQ2_XXS | `michel2v1` | low | 2,655 | 89.0% | 90.1% | **+1.0** | +126/−99, p=0.083 | `qwen38-rightsclean-michel2-iq2xxs-paired-michel2_full-tnr-0-pdnc9-20260924` |
| Qwen3.6-35B-A3B | UD-IQ1_M | window25 `michel2v2` | low | 2,655 | 90.7% | 92.1% | **+1.5** | +138/−99, p=0.013 | `a3b-window25-rightsclean-michel2-iq1m-paired-michel2_full-tnr-1-pdnc9-20260926` |
| Qwen3.6-35B-A3B | UD-IQ2_XXS | window25 `michel2v2` | low | 2,655 | 90.9% | 91.6% | **+0.7** | +135/−117, p=0.28 | `a3b-window25-rightsclean-michel2-iq2xxs-paired-michel2_full-tnr-1-pdnc9-20260927` |
| Qwen3.6-35B-A3B | UD-IQ3_XXS | window25 `michel2v2` | low | 2,655 | 92.5% | 92.8% | **+0.4** | +96/−86, p=0.5 | `a3b-window25-rightsclean-michel2-iq3xxs-paired-michel2_full-tnr-2-pdnc9-20260927` |
| Qwen3.6-35B-A3B | UD-Q4_K_XL | window25 `michel2v2` | low | 2,655 | 93.2% | 91.1% | **−2.1** | +78/−134, p=1e-4 | [`a3b-window25-rightsclean-michel2-q4kxl-paired-michel2_full-tnr-1-pdnc9-20260927`](../../ab_test_runtime/cloud_pull_20260928/lora_serving_eval__a3b-window25-rightsclean-michel2-q4kxl-paired-michel2_full-tnr-1-pdnc9-20260927.json) |
| Gemma 4 12B | Q4_K_M | window25 | low | 2,655 | 84.4% | 87.0% | **+2.6** | +174/−104, p=3e-5 | [`gemma4-12b-w25-q4km-paired-michel2_full-tnr-0-pdnc9-20260927`](../../ab_test_runtime/cloud_pull_20260928/lora_serving_eval__gemma4-12b-w25-q4km-paired-michel2_full-tnr-0-pdnc9-20260927.json) |
| Gemma 4 E4B | Q4_K_M | window25 (on its training prompt) | low | 2,655 | 63.5% | 66.5% | **+3.0** | +267/−188, p=2e-4 | `gemma4-e4b-w25-newprompt-q4km-paired-michel2_full-tnr-4-pdnc9-20260927` |
| Gemma 4 E2B | Q4_K_M | window25 (on its training prompt) | low | 2,655 | 42.3% | 53.1% | **+10.8** | +460/−174, p=1e-30 | `gemma4-e2b-w25-newprompt-q4km-paired-michel2_full-tnr-0-pdnc9-20260927` |
| Muse-Glimmer-30B | IQ3_XXS | window25b | low | 2,655 | 93.6% | 93.5% | **−0.1** | +87/−89, p=0.94 | `muse-window25b-iq3xxs-paired-michel2_full-tnr-2-post616-pdnc9-20260926` |
| Muse-Glimmer-30B | Q3_K_XL | window25b | low | 2,655 | 94.1% | 94.2% | **+0.1** | +81/−79, p=0.94 | [`muse-window25b-q3kxl-paired-michel2_full-tnr-4-pdnc9-20260926`](../../ab_test_runtime/cloud_pull_20260927/lora_serving_eval__muse-window25b-q3kxl-paired-michel2_full-tnr-4-pdnc9-20260926.json) |
| Muse-Glimmer-30B | Q4_K_M | window25b | low | 2,655 | 94.7% | 93.6% | **−1.1** | +58/−86, p=0.024 | `muse-window25b-q4km-paired-michel2_full-tnr-0-pdnc9-20260924` |
| Muse-Glimmer-30B | Q3_K_XL | KL seed 1 / seed 2 (see RECIPES) | low | 2,655 | 94.6% | 95.1% | **+0.6** | +61/−46, p=0.18 | `muse-kl-window25-q3kxl-paired-michel2_full-tnr-2-pdnc9-20260926` |
| Muse-Glimmer-30B | IQ3_XXS | KL seed 2 | low | 2,655 | 93.1% | 94.6% | **+1.5** | +103/−63, p=0.0024 | `muse-kl-seed2-window25-iq3xxs-paired-michel2_full-tnr-1-pdnc9-20260927` |
| Qwen3-14B | Q4_K_M | rights-clean `attrv1`, `default` prompt | low | 2,655 | 68.4% | 73.2% | **+4.8** | +433/−306, p=3e-6 | `qwen3-14b-rightsclean-default-tnr2-pdnc9lite-low-schema-20260917` |
| Qwen3-14B | Q4_K_M | rights-clean `attrv1`, `michel2_full` prompt | low | 2,655 | 85.3% | 84.4% | **−1.0** | +193/−219, p=0.22 | `qwen3-14b-rightsclean-michel2_full-tnr2-pdnc9lite-low-schema-20260917` |

Notes:

- **The Sun Also Rises** is one of the training novels for the rights-clean `michel2v1`
  adapters (the Qwen3.8 rows). Their honest held-out figure is the other eight novels:
  +1.0 to +1.3 at Q4_K_M, UD-Q3_K_XL and UD-IQ2_XXS. The window25 and KL adapters never
  trained on any of the nine.
- **Muse KL seed 1 at IQ3_XXS** scored −1.5 (p=0.003) on an A6000, while seed 2 above scored
  +1.5 on an A100. A test of seed 2 on the A6000, to tell seed from GPU, is queued.
- Several artifacts live only in the experiment folders and are not committed; the name is
  given so they can be found in [RESULTS_INDEX.md](../../RESULTS_INDEX.md).

## Base-only results

These rows measure a model and quant without an adapter. Use them to choose a base, not to
judge an adapter.

| Model | Quant | Adapter | Prompt | Settings | Fixture | Rows | Accuracy | Conditional accuracy | Artifact / notes |
|---|---|---|---|---|---|---:|---:|---:|---|
| Muse-Glimmer-30B | UD-Q3_K_XL | none | `michel2_full` | temp 0; low / 1,024; batch 25; schema | 9 PDNC novels | 2,655 | **93.33%** | 95.21% (1,869/1,963) | [raw result](../../ab_test_runtime/experiments/lora_serving_eval__muse-q3-michel2_full-tnr1-pdnc9lite-low-schema-20260917.json) |
| Muse-Glimmer-30B | Q4 K-quant | none | `michel2_full` | temp 0; low / 1,024; batch 25; schema | 9 PDNC novels | 2,655 | **94.61%** | 95.42% (1,873/1,963) | [raw result](../../ab_test_runtime/experiments/lora_serving_eval__muse-q4-kquant17-michel2_full-tnr4-pdnc9lite-low-schema-20260921.json) |
| Qwen3.8-27B | Q4_K_M | none | `michel2_full` | temp 0; reasoning off; batch 25; schema | 9 PDNC novels | 2,655 | 93.5% | — | See the paired row above |
| Qwen3.6-35B-A3B | UD-Q4_K_XL | none | `michel2_full` | temp 0.6; low / 1,024; batch 25; schema | 4-book product fixture | 768 | **89.6%** | 89.6% | Quant ladder in [RECIPES.md](../../RECIPES.md) |
| Qwen3.6-35B-A3B | UD-IQ3_XXS | none | `michel2_full` | temp 0; low / 1,024; batch 25; schema | 4-book product fixture | 768 | 88.0% | 88.0% | Quant ladder in [RECIPES.md](../../RECIPES.md) |
| Qwen3.8-27B | UD-Q4_K_M | none | `michel2_full` | temp 0; low / 1,024; batch 25; schema | 4-book product fixture | 768 | 89.8% | 89.8% | Quant ladder in [RECIPES.md](../../RECIPES.md) |

More base-only ladders, including the 28-novel comparison and model speeds, are in
[Which model for your card](Which-Model-For-Your-Card.md).

## Hosted API baselines

API results are base-only. Do not compare them with adapter changes as if they were the same
experiment.

- **DeepSeek v4-pro** (thinking off), nine novels: **98.0%** after the rescore (96.7% before),
  answering every line.
- **Nemotron 3 Ultra 550B A55B** through paid OpenRouter, per book. These are independent
  single-book baselines: do not pool them into one score. OpenRouter reported the requested
  model, but the provider and hardware were not observed.

| Book | Rows | Correct | Accuracy | Raw artifact |
|---|---:|---:|---:|---|
| Mansfield Park | 734 | 710 | **96.7%** | [raw result](../../ab_test_runtime/experiments/lora_serving_eval__nemotron3-ultra-paid-clean-mansfieldpark-michel2full-b8-low-20260922.json) |
| Northanger Abbey | 672 | 656 | **97.6%** | [raw result](../../ab_test_runtime/experiments/lora_serving_eval__nemotron3-ultra-paid-clean-northangerabbey-michel2full-b8-low-20260922.json) |
| Persuasion | 309 | 300 | **97.1%** | [raw result](../../ab_test_runtime/experiments/lora_serving_eval__nemotron3-ultra-paid-clean-persuasion-michel2full-b8-low-20260922.json) |
| The Sign of the Four | 353 | 301 | **85.3%** | [raw result](../../ab_test_runtime/experiments/lora_serving_eval__nemotron3-ultra-paid-clean-thesignofthefour-michel2full-b8-low-20260922.json) |
| The Sun Also Rises | 1,759 | 1,536 | **87.3%** | [raw result](../../ab_test_runtime/experiments/lora_serving_eval__nemotron3-ultra-paid-clean-thesunalsorises-michel2full-b8-low-20260922.json) |

Nemotron settings: temperature 0, low reasoning with a 1,024-token budget, batch size 8, at
most 4,096 output tokens, `michel2_full`, structured output off. These scores predate the
rescore; The Sign of the Four rises from 85.3% to 96.6% once SMALL counts. See
[Evaluation recipes](Evaluation-Recipes.md).

## Speech quality

[Goals 2.1, 2.8 and 2.9](../../GOALS.md) track different parts of a reading.
None of these measurements alone establishes that a listener prefers a voice.

| Test | Result |
|---|---|
| Speaker similarity | The ECAPA score for a clone as a share of the reader's own consistency was 93% for LJSpeech, 86% for a second English reader and 98% for Japanese. The target was 95%. The Chinese comparison had an invalid reference. |
| Voice consistency | Across 120 CustomVoice narrator lines, a fixed identity description reduced pitch spread from 3.49 to 2.53 semitones. Mean ECAPA similarity to the opening rose from 0.737 to 0.771. |
| Japanese pitch accent | With CTC alignment, the measured high-to-low pitch drop occurred in 72.6% of human examples, 74.4% of clone examples and 71.2% of LoRA examples. |
| Silence at joins | LoRA lines had a median 310 to 340 ms of leading silence, about 4 to 5% of a book. The join step trims at −45 dBFS and keeps 40 ms before and 80 ms after speech. |

The [voice experiments](../../RECIPES.md#voice-dead-air-per-line-instructs-identity-anchor-2026-09-18)
also found words describing vocal timbre in 1 to 4% of instructions.
[Voice types](Voice-Types.md#how-consistent-is-each-type) explains which voices
stay consistent. A Voice Design description can produce a new voice on each
line. Seed tests cover the Designer preview's handling of seeds. They do
not establish byte-for-byte identity, and the preview form has no seed control.

The [quote splitter measurement](../../ab_test_runtime/experiments/quote_segmenter_pdnc_20260918.json)
covers 28 PDNC novels. The splitter found 99.84% of labeled spans with
94.89% precision without calling a model. This measures quote location,
separately from identifying the speaker. See Part II of [the goals](../../GOALS.md)
for checks on audio validity, voice selection, reproducibility, speech
preparation, foreign words and measurement integrity.

## Run times

These estimates come from one job at a time on a 16 GB RX 9070 XT with ROCm.
Use the activity line for an estimate on your own book.

| Task | Measured rate or time |
|---|---|
| CustomVoice batch rendering | 3 to 6 seconds of audio per second of work |
| Train one LoRA voice on 200 clips | About 5.4 minutes |
| Check one adapter's voice identity | 2 to 2.7 minutes |
| Run three passes over 40 windows of a novel with local A3B IQ2 or IQ3 at low reasoning | About 30 to 50 minutes |
| Serve Qwen3-14B Q4_K_M with llama.cpp entirely on the card | About 32 tokens per second |

To fit Qwen3.6-35B-A3B on a smaller card, use `--n-cpu-moe` in llama.cpp
to keep some experts in system memory. In the [September 17 tests](../../RECIPES.md#small-quants-of-the-two-best-local-bases-2026-09-17-in-flight),
the 13.2 GB IQ3_XXS file ran at 17 tokens per second and the 10.8 GB
IQ2_XXS file ran at 20 tokens per second with this setting.

See [batch tuning](Batch-Generation.md#tuning) for speed and peak memory
at each worker count. For model speed and accuracy, compare the
[local model files](Which-Model-For-Your-Card.md).

## Provenance

To compare runs, check the prompt variant, model, quantization, runtime,
adapter path and hash, reference data hashes, decoding settings, validation
state and line outcomes. Keep each repeat alongside the earlier measurement.
