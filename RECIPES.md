# Recipes that worked, and the ones that looked like they did

Every row here is a setting that produced a result the evidence tree still
stands on, next to the setting that produced a failure and *looked the same
from the training report*. The point of the file is the second column: a
`training_meta.json` records what a run used, not whether the run was any
good, and on 2026-09-13 a chain copied its recipe from the metadata of the one
LJSpeech adapter that never learned to stop, because that file looks
identical to the working one's. Nothing in the tree said which was which.

Rules for this file:

- A row goes in only with an evidence artifact that shows the result, not
  because the setting is the default.
- A failed recipe stays in, marked `runs away` / `collapses` / `memorises`,
  with the artifact that showed it. Deleting it is how it gets tried again.
- `app/tests/test_recipes.py` reads the **works** rows: a chain under
  `run_chains/` that trains a voice adapter with an explicit `--lr` must use
  a rate this file lists as working. Add the row before the chain.

## Muse-Glimmer disclosure (2026-09-16)

Today's Muse work does **not** support a single-cause story. We found three
separate layers that must be kept distinct when interpreting a score:

1. **The shipped base configuration is strong.** Muse base with low reasoning,
   the shipped attribution prompt, and request-level JSON schema scored 81.5%
   (626/768, zero blank rows) on the four-book product fixture. This is the
   current measured control; it is not evidence that every adapter or every
   prompt works with Muse.
2. **Reasoning changes the serving contract.** `--skip-chat-parsing` makes the
   non-reasoning JSON path reliable, but it also prevents separation of Muse's
   reasoning channel from its answer. Reasoning-on runs therefore require the
   parser and the correct Muse chat-template headers. The old multi-entry
   diagnostic failed 20/20 with `assistant=user`-style framing and one-object
   responses, while a 20-line smoke on the rebuilt A100 binary returned
   parser-valid output. The failure is consequently workload/build/configuration
   sensitive, not proof that Muse or llama.cpp categorically cannot parse the
   model.
3. **The template-fixed trainer had an independent loss-window bug.** The
   2026-09-11 trainer dropped the first supervised answer token (the leading
   JSON/header token in the reproduced tokenisation). The loss-fixed trainer
   corrects the slice; all adapters trained by the old trainer remain suspect
   until retrained and evaluated under the corrected serving recipe. Qwen and
   Gemma HF `labels=` trainers are not affected by this specific bug.
4. **Michel is not a Muse repair.** Michel and Michel-low both remained around
   35--37% on Muse in matched low/none runs, with no useful adapter separation.
   *(2026-09-17: those runs were setup failures; replicated on one harness Muse
   base + michel + reasoning low is 78.6 vs 81.5 on the default prompt. Michel
   still does not help Muse, but by 3 points, not 45.)*
5. **A smoke test is necessary but insufficient.** A passing 20-line parser
   smoke only establishes that the binary can frame a small response. It does
   not validate multi-entry batching, long outputs, adapter headers, or the
   four-book product score. Promotion requires the full frozen fixture, zero
   contract failures, and a matched base/adapter comparison on the same build.

Until the paused cloud rebuilds complete, the old full-run failures remain
evidence, while the small rebuilt-binary smoke remains a counterexample to an
absolute parser claim. Do not overwrite either artifact or merge them into a
single promotion score.

## Voice adapters (Qwen3-TTS LoRA, `app/train_lora.py`)

| use | recipe | status | evidence | the failure that taught it |
|---|---|---|---|---|
| library voice (one narrator, shipped) | `batch_train_lora.py` defaults: 6 epochs, lr 1e-6, r 64, alpha 128, 180–200 clips | works | 67 of the shipped `lora_models/*/training_meta.json` carry exactly this; goal 2.3 gate passes at 1.01x / 0.87x / 0.94x | see next row |
| eval-set adapter (LJSpeech, Hi-Fi TTS) | `train_lora.py --epochs 6 --lr 1e-6 --lora_r 32 --lora_alpha 128`, 200 clips, seed 1234 | works | `ab_test_runtime/ljspeech_eval/adapter_lr1e6/`, the adapter behind `ljspeech_generate.json` and every 2.9 English number | `ljspeech_eval/adapter/` (lr 5e-6): 163.8 s of audio for every held-out line, loss 2.95 looked normal. Reproduced 2026-09-13 on Hi-Fi 9017 (`hifitts_9017_eval/adapter_lr5e6_runaway/`, loss 3.12, also normal). |
| any voice adapter | lr 5e-6 | **runs away** | `app/tests/test_training_defaults.py`: 2 of 2 at 5e-6 never emitted end-of-speech; 3 of 3 at 1e-6 stopped | training loss cannot see it; only generated audio can, which is why the 2.3 stop gate (`verify_adapter_stops.py`, refuse above 3.0x) belongs in every chain before a generate stage |

## Attribution adapters (LLM LoRA, `app/experiments/distill_train.py` and the per-model cloud trainers)

**Every adapter row below was trained on the DEFAULT prompt shape** unless its
recipe says otherwise: `build_examples()` renders each training row through
`load_attribute_prompts()`, which returns the shipped system prompt and a user
template with `{roster}` and `{batch}` placeholders: an
`ESTABLISHED ROSTER: {roster}` line, an instruction line asking for
`{"n","speaker"}` per entry without repeating the text (escaped as
`{{"n","speaker"}}` in `app/default_prompts_attribute.txt` for `str.format`),
and `{batch}` (there is no `ENTRIES:` heading). The JSON input shape `[{"n", "type", "text", ...}]`
with optional `previous_context` and `next_context` objects is rendered by
`build_examples()` in `app/experiments/distill_train.py`, which formats
`{roster}` from `r["roster"]` (or `"(none yet)"`) and `{batch}` as
`json.dumps([entry], ensure_ascii=False)`. The adapter learns that input shape along
with the task. Serve it under a different prompt and the gain does not carry:
the rights-clean adapter (+11.7 on its own prompt) under `--prompt-variant
michel` with reasoning low: **75.8 to 72.9, −2.9** (+73/−95, p=0.10, four books;
tnr-4 `stack_michel`, 2026-09-17) while the same adapter under its own prompt
on the same box, same day, is **66.1 to 74.7, +8.6** (+127/−61, p=2e-6;
`stack_default`, replicating the cloud +8.6 exactly). Read
every adapter score as "trained on prompt X, served on prompt X"; a
Michel-shape retrain of the same rows is queued on tnr-2
(`michelfmt_rightsclean_tnr2_20260917.sh`), and the michel2-shape adapters for
Qwen3.8-27B (tnr-4) and Qwen3.6-35B-A3B (A100) render their rows through the
product's own `build_variant_request`. Every one of those chains now runs a
**served-contract preflight** before the full training (40 steps, convert,
serve on the target quant, then one michel2_full window must parse at adapter
scale 1.0 and 0.0; `adapter_preflight_20260917.py`), the check that would have
caught the Muse gen-1 and gen-2 defects in ten minutes instead of a night.
The Qwen3.8 preflight **passed** on tnr-4 at 06:32Z 2026-09-18 (a 40-step
adapter served on the Q4_K_M base answered one michel2_full window in contract
at scale 1.0 and at scale 0.0; `qwen38_adapter_tnr4_20260917.log`), and the
full 2,540-step training started on that verdict.
The app's startup adapter check does not enforce this pairing: it confirms only
that the configured adapter path is served at a valid, positive scale (the
configured scale is checked for finite and positive too, but the two numbers
are never compared) and records no prompt identity, so the operator must pair
each adapter with the exact prompt it was trained on. No
training change or extra metadata is required
(`docs/guides/ATTRIBUTION_ADAPTER_SETUP.md`).
The A3B adapter trains on the A100, not an A6000: Qwen3.6's routed experts are
fused `nn.Parameter`s that bitsandbytes cannot quantise, so a "4-bit" load
still holds ~62 GB of bf16 experts.

| model | recipe | status (product-window verdict where available) | evidence | notes |
|---|---|---|---|---|
| Qwen3-14B | "mixed": 2026-08-03 light-novel + PDNC set, 29 files, 2 epochs, 2048 ctx | works: 60.9 to 68.8, +7.8 (+126/−66, p=1.8e-5) | `lora_serving_eval__qwen3-14b-mixed-local-9070xt-inrepo-batch25-20260912.json` | the only adapter measured at the product window that helps there |
| Qwen3-14B | DraCor plays, English (`lacy`+`am`, 4,000 rows), same mixed recipe (2026-09-13) | **hurts at the product window**: 61.7 to 57.8, −3.9 (+79/−109, p=0.034) | `lora_serving_eval__qwen3-14b-dracor-en-a6000-product-batch25-20260913.json` | gains only on seriesa16 (+7); plays carry no narrative frame, see GOALS 1.2 |
| Qwen3-14B | DraCor plays, mixed 6 languages (4,000 rows), same recipe (2026-09-13) | null: 61.7 to 62.2, +0.5 (+91/−87, p=0.82) | `lora_serving_eval__qwen3-14b-dracor-mixed-a6000-product-batch25-20260913.json` | beats the English arm by 4.4 on the same rows; seriesa16 +12, the other three books down |
| Qwen3-14B | DraCor English plays rendered as prose frames (`dracor_prose.py`, 4,000 rows), same mixed recipe (2026-09-14) | works, small: +2.9 at the product window | `lora_serving_eval__qwen3-14b-dracor-en-prose-a6000-product-batch25-20260914.json` | the frame, not the play, was what the −3.9 English arm lacked |
| Qwen3-14B | RiQuA (`riqua_trainset.py`, 2,180 rows whose annotated speaker is a named span; public-domain novels, annotations published for "use, modification, and experimentation", no licence file), 2 epochs, 2048 ctx, seed 20260914 | works: 61.7 to 67.7, **+6.0** (+110/−64, p=0.0006), up on all four books | `lora_serving_eval__qwen3-14b-riqua-a6000-product-batch25-20260914.json` | best gain per row of any source; the 1,857 pronoun-speaker quotes it rejects cannot be recovered by a dialogue-turn rule (hand-checked 10/30 correct, 2026-09-14); do not add them. Rights-clean stack (20 PDNC + RiQuA + prose plays): 61.7 to 73.4, **+11.7** (+142/−52, p=8e-11; `lora_serving_eval__qwen3-14b-rightsclean-a6000-product-batch25-20260914.json`), the best Qwen adapter measured, from publishable sources only. RiQuA 3 epochs +8.0 and the stack with RiQuA ×2 +8.9 are both below it (2026-09-17 section) |
| Gemma4-12B | Sep-10 recipe: max_len 4096, no warmup, single-entry task4k | **batch-1 indication only**: 55.9 vs 50.8 for the Sep-9 recipe on identical data | `lora_serving_eval__gemma4-12b-task4k-*-schema-checked-20260911.json` | product-window result unverified; do not treat this as a release recipe |
| Gemma4-12B | "mixed" (single-entry): `task4k_20260902` + longcontext + hardcases + 20 author-balanced PDNC files, 1 epoch, r 16, 4096 ctx, seed 20260912 (adapter `mixed-r16-seed2`, served 2026-09-12) | **fails the product output contract**: 70.6 to 4.2, with 712 of 768 LoRA rows unanswered | `lora_serving_eval__gemma4-mixed-r16-seed2-a6000-product-batch25-mt4096-20260912.json` | emits one entry for a 12–25-entry window ("expected 13 entries, got 1"); its +10 batch-1 result does not reveal this. **This row was labelled "mixed-multin" until 2026-09-27**; the served adapter is byte-identical (sha256 `def1d3fa9776…`) to `mixed-r16-seed2`, whose data has no multi-entry file |
| Gemma4-12B | "mixed-multin": the same 23-file set and seed with `task4k_multin_20260910` in place of the single-entry `task4k_20260902` (adapter `mixed-multin-r16-seed2`) | **keeps the contract, does not help**: 68.7 to 65.0, −3.6 (+88/−116, p=0.058), 14 LoRA rows blank | `lora_serving_eval__gemma4-12b-mixed-multin-r16-seed2-tnr4-product-batch25-mt4096-20260914.json` | with the row above, a one-file A/B: multi-entry training data is what keeps a 25-entry reply (4.2 to 65.0 answered-and-scored). Different box and run (772 vs 768 rows, base 68.7 vs 70.6), so compare the collapse, not the deltas |
| Muse-Glimmer-30B | task4k-multin template-fixed, seed 2 (2026-09-11): 1 epoch, max_len 4096, lr 2e-4, r16 α16, bf16 LoRA on the HF model (A100 80 GB; the 30B in bf16 does not fit a 48 GB card), `muse_tplfix_queue_20260911b.sh`; served on llama.cpp `b6b003d2c` with the row below | works at the product window: 72.4 to 76.8, **+4.4** (+112/−78, p=0.016), LoRA arm 768/768 answered | `lora_serving_eval__muse-glimmer-30b-task4k-multin-tplfix-seed2-tnr0-product-batch25-q3-jsonschema-reasoningnone-20260913.json` | first Muse adapter measurable at batch 25; the base arm still leaves 89 windows unanswered (46 PassExhausted), which is Muse reasoning past the schema, not the adapter. Earlier batch-1 numbers (54.2 to 61.6 task4k, to 59.9 mixed) are batch-1 signal only |
| Qwen3-14B | hardcases only: 1,271 curated rows (`train_hardcases_split_nonmajor.jsonl`), 2026-09-11 adapter | works at the product window: 61.7 to 66.4, **+4.7** (+104/−68, p=0.007) | `lora_serving_eval__qwen3-14b-hardcases-a6000-product-batch25-20260913.json` | 7% of the "mixed" set's rows for 60% of its +7.8; a small curated set carries most of the skill (Maekawa et al., LREC 2026), not all of it |
| Qwen3.8-27B | author-held-out balanced PDNC adapter, served on llama.cpp `b6b003d2c`, free-form JSON | **superseded: an instrument result** (54 blank LoRA rows were the deficit; see "Negatives that were setup defects"): read as 79.8 to 77.0, −2.9 (+33/−55, p=0.025), 54 LoRA rows blank | `lora_serving_eval__qwen38-author-heldout-balanced-tnr0-product-latest-20260913.json` | the loss is the output contract, not the adapter; see the next row. Do not ship on batch-1 evidence |
| Qwen3.8-27B | same adapter, same server, **request-level JSON schema** (2026-09-14) | null: 81.4 to 82.6, +1.2 (+37/−28, p=0.32), **0 blank rows** in either arm (was 14 base / 54 LoRA) | `lora_serving_eval__qwen38-author-heldout-balanced-tnr0-product-batch25-jsonschema-latest-20260914.json` | the schema recovers every blank window and moves the base arm +12 too; the "hurts" verdict above was an output-contract failure read as an adapter failure |
| Qwen3-14B | "mixed" adapter (the works row above) + JSON schema + minor-speaker rule, tnr-1 A100, clean gold (2026-09-14) | works, replicated: 63.5 to 72.0, **+8.5** (+122/−57, p=1.3e-6); per book seriesb 287 to 318, setcx18 61 to 65, seriesa16 75 to 95, owari 65 to 75 | `lora_serving_eval__qwen3-14b-mixed-tnr1-cleangold-hint-schema-reasoning-none-20260914.json` (checkpoint; the artifact write refused a partial EXPERIMENT_ENV and is being finalised) | second measurement of the only works row, on a different box and the corrected gold; reasoning-on arm pending |
| Muse-Glimmer-30B base, reasoning low | no adapter, UD-Q3_K_XL, `--reasoning on --reasoning-format deepseek --chat-template-kwargs '{"reasoning_strength":"low"}'` + request-level JSON schema + the shipped minor-speaker rule, llama.cpp `b6b003d2c`, max_tokens 4096 | **works, four books: 81.5%** (626/768, 0 blank rows): seriesb03 86.0, setcx18 73.9, seriesa16 82.0, seriesd3 74.7; Qwen3-14B base on the same rows 63.0 (71.9/67.0/56.4/45.1), its best adapter 68.8 | `lora_serving_eval__muse-glimmer-30b-task4k-multin-tplfix-seed2-tnr0-product-batch25-q3-jsonschema-reasoninglow-baseonly-hint-20260914.json` (`--base-only`; the tag names the adapter the server was launched for, which the base arm never touches) | the highest attribution number in the tree, from the base model alone; one seed, temperature 0, the four light novels only. ~44 s per 25-line window on an A6000. Serving on the product's own RX 9070 XT (16 GB): the same file offloads fully at 16k context with q8 KV, 28 tok/s (smoke 2026-09-14; the four-book local run is `run_chains/muse_local_reasoninglow_20260914.sh`). Replicated: 81.1 locally (623/768, per-book artifacts 2026-09-14), 81.4 locally on llama.cpp-hip 0.4.1-dev (`local-12h-muse-base-20260916`). Reasoning **medium** 80.6 (+31/−38, p=0.47 vs low): no gain, slower. Out of genre: 86.9% on the 1,213 PDNC minor-speaker rows (`two_stage_attribution__usual_suspects_muse_reasoninglow_mt4096_20260914.json`; Qwen 57.2 on the same rows) |
| Qwen3-14B | same mixed-multin recipe (2026-09-12) | **PDNC generalisation concern**: held-out Austen −8.8…+1.0, development Gambler +33.6; product-window result unverified | `pdnc_eval__goal13mm_*.json` (#550) | do not infer Gemma's output-contract failure or Muse's serving failure from this model's held-out result |
| Qwen3-14B | same mixed-multin seed 2, product batch 25 | **quality retries exhausted** on some windows | tnr-2 `qwen14b_mixed_multin_seed2_20260912/eval/eval.log` | server stayed healthy, but some spoken lines returned no valid source-attested speaker; four retries then recorded `PassExhausted`. A batch-10 rerun is queued before changing the adapter. |

## Prompt (the product's own attribution prompt)

| setting | value | status | evidence | notes |
|---|---|---|---|---|
| **roster-line echo undone at the read point (2026-09-20)** | a reply speaker of the form `EMMA (also: EMMA WOODHOUSE, MISS WOODHOUSE)`, the roster entry copied whole instead of its main form (rule 6), is read as `EMMA` by `pass_quality.strip_roster_alias_echo`, in both the pass-2 gate and the binding in `attribute_batch`; the reply itself is not rewritten and the harness keeps scoring the raw string | measured on the PDNC two-book fixture (663 rows, adapter arm, reasoning on): **A3B IQ3_XXS adapter 77.5 raw to 88.7 with the tail stripped** (79 rows echoed; base 87.9), **IQ1_M reasoning-off 81.0 to 87.5** (52 rows; base 84.2); on IQ2_XXS 1 row, on the four-book fixture 0–2 rows, on the Qwen3.8 adapter 0. Before this the string failed `is_attested_name`, the batch burned its retries and the lines shipped UNKNOWN | `cloud_pull_20260920/lora_serving_eval__qwen36-35b-a3b-iq3xxs-rightsclean-michel2-adapter-tnr0-pdnc2lite-michel2_full-reasoningon-schema-20260917.json`, `…iq1m…pdnc2lite…reasoningoff…`; `app/tests/test_roster_alias_echo.py` | the raw number is what the adapter does and goes on its card; the stripped number is what the product now ships. Only fixtures whose rosters carry aliases can show it (the four-book rosters have few) |
| **pass-2 `michel2` opening reworded (2026-09-19, issues #616)** | `MICHEL2_SYSTEM` now opens "You label EVERY marked entry … narration entries, marked [n], are always NARRATOR; spoken lines … get the roster name", and the RULES line says "narration entries included"; the seven decision rules and the passage format are unchanged. **2026-09-20 (#623):** the output-contract sentence now says `n` is a JSON integer and shows `{"n": 0, "speaker": "NARRATOR"}` because a schema-less transport returned `"n":"8"`; the gate also reads a digit string as its integer | **re-measured 2026-09-20 on the shipped base: 90.5 to 90.5** (695/768 both times, Muse Q3, reasoning low, same box/binary/fixture; harness 95dd670 + one commit carrying only the prompt text, `5e905c0` on tnr-1). Per book the two texts differ: setcx18 87.5 to 80.7, seriesa16 85.7 to 92.5, owari 93.8 to 92.0, seriesb 91.4 to 91.4. So the total is a coincidence of offsetting moves, not a null on every book; the 90.5 stands for both texts. Every michel2/michel2_full/michel2_shot score elsewhere in this file was taken with the previous opening ("You assign speaker names to the spoken lines…"), which made models drop the [n] entries (caught by `index_head_check`, retried locally, redone by hand in manual transport); `michel2_shot` re-measured the same way on 2026-09-20: **86.5 to 88.0** (664 to 676 of 768, 0 blank in both, paired +36/−24 across all 768 shared rows, two-sided sign test p=0.16). It is offsetting per book like `michel2_full`, but it moves *different* books: owari 82.1 to 93.8, seriesa16 87.2 to 82.7, seriesb 89.9 to 89.6, setcx18 78.4 to 78.4. Neither re-measure changes what ships: `michel2_full` stays the product default at 90.5, above `michel2_shot`'s 88.0 under the same text | `app/attribution_prompt_variants.py`, `test_prompts_match_the_gate.py`; `lora_serving_eval__muse-michel2full-low-tnr1-cleangold-reworded-20260920.json` vs `…-replication-20260917.json`; `lora_serving_eval__muse-michel2shot-low-tnr1-cleangold-reworded-20260920.json` vs `…-replication-20260917.json` | the probe-branch harness carries its own prompt copy, so the artifacts remain valid for the text they measured |
| **pass-1 quoted thought and mimicry treated as speech (2026-12-18, #3331, PR #3465)** | rule 7 in `app/default_prompts_segment.txt` states that thought and mimicry inside quote marks are that character's `SPOKEN` entry, matching quoted dialogue; rule 7 names no tags and gives no example tags | measured in PR #3465 on public PDNC chunks with Qwen4 (blind GPU study): among chunks both versions accepted, 7 quoted-thought and mimicry cases fixed and none broken (`p = 0.016`); overall, Step 1 accepted 114 of 133 chunks versus 111 on main | PR #3465 (commit `95c83131f`, merged in `8f35488c7`); `app/default_prompts_segment.txt`; `app/tests/test_prompts_match_the_gate.py`. The study artifact is not tracked in this repository; these overall numbers come from PR #3465. | no per-book breakdown is recorded here; adding example tags caused the model to drop the comma before the closing quote, which the gate rejects |
| **pass-1 formatting-only units dropped at the read point (2026-09-20, #628)** | a unit whose text is only whitespace (`{"type":"NARRATOR","text":"\n"}`, the line break between two quotations) is dropped by `three_pass_generate.drop_whitespace_entries` before the gate, **only when the source between its neighbours is itself just whitespace and quote marks**; any other empty unit still reaches the gate's `empty_text` finding (finding #7 stands: an empty unit may be a lost line). Rule 4 of the pass-1 prompt now says never to emit one | works by construction; `test_issue_628_whitespace_entries.py` runs the issue's reply through the drop and the gate, and keeps a lost-line case that must still fail | `app/three_pass_generate.py`, `app/default_prompts_segment.txt` | recorded as `dropped_whitespace_entry` in the repair changes; no attribution number moves |
| **pass-1 prompt matched to its gate (2026-09-19, issues #609/#610)** | rule 5 no longer asks for TTS normalisation ("3rd" to "third" etc.), which `validate_segment_quality` rejects on token/trigram recall; rule 2 now says the SPOKEN/NARRATOR split is checked mechanically against the quote marks (a quoted term is a SPOKEN entry; an unquoted shout is NARRATOR) | works by construction: the prompt now describes the gate's accept set; `test_prompts_match_the_gate.py` runs the gate on the issue's replies | `app/default_prompts_segment.txt` | pass-1 scores are segmentation-gate rows, not the four-book attribution numbers; the quotes-mode segmenter never read this prompt |
| minor-speaker rule (rule 4 in `default_prompts_attribute.txt`) | "Do not default to the story's main characters…" | works, small: never negative on seven books; PDNC minor rows 57.2 to 59.1 pooled (p=0.035, one book carries it); product window 477 to 488 of 768 (p=0.26), blank windows 13 to 3 | `two_stage_attribution__usual_suspects_hint_20260914.json`, `two_stage_attribution__all_rows_hint_20260914.json`, `lora_serving_eval__qwen3-14b-base-tnr1-cleangold-minorhint-20260914.json` (GOALS 1.2) | |
| reasoning on the base model | `reasoning_effort: medium`, **budget 1024** | works but under-read: minor rows 57.2 to 62.9 pooled; **21% of rows (252) spent the whole budget thinking and never answered**; on the rows that answered, 752/961 = 78.3% | `two_stage_attribution__usual_suspects_reasoning_20260914.json`, `reasoning_trace_probe__usual_suspects_20260914.json` (GOALS 1.2) | trace length predicts the failure: deciles 9–10 (traces at the cap) score 3–5%, the rest 76–88%. 4096-budget reruns in progress; `--max-tokens 1024` is the failure that looked like a model limit |
| Michel et al. prompt shape | `prompt_variant: michel`, product batch 25, max tokens 4096. **Adapters trained on the default shape lose under it** (rights-clean +29/−43 at 427 rows, tnr-4 2026-09-17), so a prompt-variant score with an adapter is only meaningful when the adapter was trained on that variant | **the "reasoning-sensitive" verdict is withdrawn (2026-09-17):** the reasoning-low readings of 25.3% (Qwen) and 34–37% (Muse) were broken runs; replicated on one harness on the A100 the same cells read Qwen 78.0 and Muse 78.6 (next row). Clean reasoning-off Qwen run: 68.6% (527/768), replicated 69.3. The matched Muse + mixed-lossfix run is even lower: base **34.4%** (264/768), LoRA **35.3%** (271/768), 0 blank rows; this is a valid four-book artifact but a negative result, not a promotion score. These low-reasoning results are retained as evidence of a prompt/reasoning interaction, not as a general prompt verdict. | `cloud_pull_20260915/lora_serving_eval__qwen3-14b-base-tnr4-cleangold-prompt-michel-ctxfix-20260914.json`; `cloud_pull_20260916/tnr0/lora_serving_eval__muse-glimmer-30b-mixed-lossfix-michel-tnr0-low-20260915b.json`; prior cloud reruns `qwen3-14b-production-michel-tnr2-20260915.json` and `muse-glimmer-30b-production-michel-tnr0-20260915.json` | use Michel only with reasoning disabled until a matched reasoning-on study is completed; do not attribute the Muse low result to the adapter because both base and LoRA are poor |
| Michel-low prompt | `prompt_variant: michel_low`: Michel aliases + marked-passage format + prior-window speakers, followed by a five-step compact decision order (cue, then address, then roster match, then plausibility check, then emit); no explanations; current-passage evidence overrides continuity | **fails to repair Muse low-reasoning collapse**: reasoning none = 35.8% base / 37.1% LoRA; reasoning low = 36.5% base / 36.7% LoRA. The low arm changes only +5/−0 base and −3/+0 LoRA correct rows versus none; both arms remain far below Muse's shipped prompt result. | `cloud_pull_20260916/tnr4/lora_serving_eval__muse-glimmer-30b-mixed-lossfix-michel-low-tnr4-none-20260915.json`; `cloud_pull_20260916/tnr4/lora_serving_eval__muse-glimmer-30b-mixed-lossfix-michel-low-tnr4-low-20260915.json` | do not promote Michel or Michel-low for Muse; the rewrite did not recover low-reasoning accuracy, so isolate aliases/passage/incremental components before further prompt work |
| **Prompt variants, base models, one harness (2026-09-17):** `default` / `michel` / `michel2` / `michel2_full` / `michel2_shot` (`app/attribution_prompt_variants.py`, selectable in Setup since #581) | same 768 rows, batch 25, JSON schema, temperature 0, base only | **DeepSeek v4-pro, thinking off:** default 91.1, michel 91.8, michel2 93.2, **michel2_full 94.9**, michel2_shot 93.8 (each ~$0.50–0.75). **Qwen3-14B, reasoning low (server budget 1024):** default 65.9/66.1 (two runs) to **michel 78.0** (599/768, 4 blank; seriesb 82.3, setcx18 77.3, seriesa 79.7, owari 66.7; every book up, the hard books most). The 2026-09-15 "Qwen michel + low = 25.3" and "Muse michel + low = 34–37" readings were broken runs (see the row above), not the prompt. **Qwen3-14B, reasoning off:** default 63.0 to michel 69.3 (532/768, 21 blank). **Muse-30B, reasoning low:** default 81.5 to michel **78.6** (604/768, 0 blank; seriesb 81.8, setcx18 73.9, seriesa 79.7, owari 72.8), the one base Michel does not help; its michel2 / full cells follow. **Qwen3.8-27B Q4_K_M, reasoning low:** default 82.9 to **michel2_full 89.8** (690/768, 0 blank; seriesb 92.2, setcx18 87.5, seriesa 91.7, owari 84.0). **Qwen3.6-35B-A3B Q4_K_XL, reasoning low, temperature 0.6:** michel2_full **89.6** (688/768, 0 blank; 91.7 / 81.8 / 89.5 / **88.9**, the best owari of any local model); its default-prompt control is queued. **Qwen3.5-9B Q4_K_M on the RX 9070 XT, reasoning low:** michel2_full 71.9 (552/768, 10 blank; 82.6 / 69.3 / 72.9 / 46.9), a 5.7 GB file at the level of Qwen3-14B's default-prompt base, collapsing only on owari; its default control landed the same day at **62.6** (481/768). The complete cells as of 2026-09-18 are in the "Prompt variants × bases" table below; Muse michel2 / full / shot and the michel2_shot rounds for Qwen3-14B, Qwen3.8 and A3B are still in flight | `cloud_pull_20260917/deepseek/lora_serving_eval__deepseek-v4-pro-api-cleangold-batch25-thinking-off-{michel,michel2,michel2_full,michel2_shot}-20260917.json`; `cloud_pull_20260917/tnr1/lora_serving_eval__qwen3-14b-michel-low-tnr1-cleangold-replication-20260917.json`; tnr-1 `*-michel-none-*` and `muse-michel-low-*`; tnr-0 `lora_serving_eval__qwen38-27b-q4km-michel2_full-*` and `qwen36-35b-a3b-thinking-michel2_full-*`; local `qwen35-9b-q4km-michel2_full-*` (dev11) | on Qwen3-14B the prompt alone (+12) equals the best adapter (mixed + reasoning, 78.0) with no adapter; on DeepSeek the surrounding text is the biggest single step (+1.7 over michel2) and the worked example adds nothing over it. On every reasoning model but Muse the prompt is worth +7 to +12; on Muse `michel` costs 3. Product default stays `default` until Muse's michel2 / michel2_full cells land (tnr-1, tonight) |

## Pass 1: dialogue detection (`generation.three_pass_segmentation`, 2026-09-18)

| mode (stored value) | name users see | what pass 1 does | evidence |
|---|---|---|---|
| `auto` (default; every three-pass result above was measured with it) | Quote marks first, model for the rest (recommended) | quote marks where they split the chunk into more than one region and the segment gate passes; the model for the rest. The historical counts record 90/99 and 79/90 chunks under `quote_presegmented`, but the repeat manifests are not tracked in this repo and those counts do not say whether `quote_presegmented_repaired` and `quote_presegmented_continuation` were counted separately or pooled. Exact model-fallback rates and narration-only composition cannot be derived from those two observations alone. | historical docs cite `pipeline_repeats/run*.json.threepass_manifest.json` (not tracked in this repo) with 90/99 and 79/90 chunks recorded under `quote_presegmented`; counting method for `quote_presegmented_repaired` and `quote_presegmented_continuation` is not recorded |
| `quotes` (issue #588) | Quote marks only (no Step 1 model calls) | never the model: quoted text is dialogue, everything else narration, `quote_forced` in the manifest for chunks the gate did not vouch for; a targeted single-quoted chunk it cannot certify (sibling speeches the analyzer did not adopt, or an unresolved single-quote range that nests a paired quote) is returned `quote_forced`, not `quote_presegmented`; a speech that lost its closing mark ends with its paragraph, unless a later mark closes it (#3244); a run on a book with no quote marks in more than half its chunks is refused before it starts | a plain quote segmenter finds **99.84%** of PDNC's 44,812 hand-labelled quotation spans across all 28 novels (`quote_segmenter_pdnc_20260918.json`); 12k chars of Emma through DeepSeek: pass 1 in 0.06 s, four model calls total (`--segmentation quotes`) |
| `lexical` | Quote-aware (quoted terms as narration) | the same deterministic quote split as `quotes`, but strongly signalled quoted terms (for example "known as X") are narration; in a chunk where a paired quote is nested inside single-quoted speech, or an unresolved single-quote range nests one, it abstains to the model like `auto` instead of pre-segmenting inside out; it also asks the model where `auto` would ask about a quoted term or a lost closing mark (#3244), except in a chunk with dash dialogue | no measurement recorded in this table |
| `llm` | Model only | always the model | the old `three_pass_presegment_quotes: false` |

**Naming rule.** The stored value (`auto`, `quotes`, `lexical`, `llm`) is what `config.json`, model profiles, the
`--segmentation` flag and old results contain, so it never changes without a migration. The "name users see" column is for everything a person reads: the
Setup dropdown, help text, reports, and issues. `auto` in particular is never shown
as "Auto": it mostly does not use the model (the historical docs record 90/99 and 79/90 chunks under `quote_presegmented`, without a tracked manifest breakdown of `quote_presegmented_repaired`, `quote_presegmented_continuation`, or model fallbacks), and "Auto" hides that. Where code uses a stored value, a comment names the user-facing text; `app/tests/test_segmentation_mode_names.py`
fails if this table and the Setup dropdown disagree.

Not yet measured: pass-2 accuracy under `quotes` against `auto` on the same
rows. The two historical `quote_presegmented` observations above (90/99 and
79/90) do not establish an exact model-fallback rate or pass-2 parity without
the missing manifests. A book with em-dash or unmarked dialogue must stay on `auto`.

## Voice: dead air, per-line instructs, identity anchor (2026-09-18)

Three measurements behind PR #603, all on this machine's card (RX 9070 XT).

**Dead air at the joins** (`dead_air_scan_20260918.json`, 6,593 generated
lines, −45 dBFS over 20 ms frames): the LoRA path emits a median **310–340 ms
of leading silence** per line (p90 540–600 ms) and 80 ms trailing on top of the configured pause. That is 4–5% of a
book, ~2.5–2.9 min per hour, so a 250 ms
same-speaker gap was really ~670 ms. The CustomVoice path emits ~80 ms. Fix:
trim at join time to 40 ms head / 80 ms tail (`tts.trim_edge_silence`);
on the 150 real chapter lines 991.8 s to 948.6 s, 40 ms lead left, no onset
level jump.

**Per-line instructs and the identity anchor on the CustomVoice path**
(`custom_voice_instruct_drift__ryan_arc1_20260918.json`, 120 real narrator
lines with the instructs pass 3 actually wrote, same text, same seed, Ryan):

| arm | ECAPA to own opening (mean / p10) | pitch spread | VTL spread | s/line |
|---|---|---|---|---|
| as_written | 0.737 / 0.604 | 3.49 st | 0.738 | 10.26 |
| no_timbre (lexicon rule) | 0.737 / 0.604 | 3.48 st | 0.744 | 10.25 |
| anchored (constant identity + line) | 0.771 / 0.643 | **2.53 st** | 0.712 | 10.25 |
| anchor_only | **0.825 / 0.740** | **2.42 st** | 0.741 | 9.90 |

The buddies fork's strip-timbre-words rule does nothing (only 1–4% of our
instructs carry such words: `instruct_audit_20260918.json`, 129,560
instructs). A constant identity in front of each line's emotion cuts the
run's pitch wander from 3.5 to 2.5 semitones and raises self-similarity;
the anchor alone is the ceiling but loses the emotion. Shipped as the
anchor-first CustomVoice instruct (`tts.anchored_instruct`) with
change points (`style_timeline`) so an aged character or a time skip is a
point, not a second speaker. Not yet listened to (6.5).

## Serving and measuring (the instrument, not the model)

### Qwen reasoning and output references

- [Qwen3 English concepts and thinking format](https://qwen.readthedocs.io/en/latest/getting_started/concepts.html): thinking is separated from final content with `<think>` blocks.
- [Qwen3 Chinese quickstart](https://qwen.readthedocs.io/zh-cn/stable/getting_started/quickstart.html): documents `/think` and `/no_think`, recommends non-greedy thinking-mode sampling, and notes that open-source frameworks do not directly provide the hosted thinking-budget control.
- [QwenCloud structured-output FAQ](https://docs.qwencloud.com/resources/faq-text-generation): warns that truncating a JSON response makes it invalid and recommends retaining full thinking output before parsing.
- [Japanese NLP proceedings: Qwen3 structured-output evaluation](https://www.anlp.jp/proceedings/annual_meeting/2026/pdf_dir/B2-3.pdf): a Japanese-language evaluation that disables thinking for its strict JSON output setting.

| setting | value | status | evidence | notes |
|---|---|---|---|---|
| product harness completion budget | `lora_serving_eval.py --max-tokens` = the product's `LLMGenParams.max_tokens` (4096) | works | #549. The harness pinned 2000, half the product's, and Muse overflowed 70% of windows | |
| temperature-0 retry guard | keyed on (prompt, budget), not prompt alone | works | #549: keyed on the prompt, it cancelled every budget escalation, so a truncated window at temp 0 could never recover | |
| Muse-Glimmer on llama-server | `--reasoning off --skip-chat-parsing --chat-template-kwargs '{"reasoning_strength":"none"}'` + request-level JSON schema, llama.cpp **`b6b003d2c`** (built 2026-09-13; CTest 59/60, the one failure a missing LFS vocab fixture) | works: full batch-25 run, LoRA arm 768/768 answered, zero PEG-native 500s | `muse_task4k_tnr0_product_20260913/server.log` (0 "output does not match"), the Muse row above | on the 2026-08-23 build the same flags passed a 12-entry smoke and then failed every LoRA request in a full run; the build is part of the recipe. The base arm still emits raw non-JSON on ~12% of windows; that is Muse, not serving |
| ↳ **caveat found 2026-09-28** | the row above renders `Reasoning strength: none.` Muse's template prints any non-empty value, and the server kwarg overrides the request's effort | **not the trained strength** (adapters train at `low`); results served this way describe that condition | `ab_test_runtime/analysis/muse_reasoning_strength_audit_20260928.md` | |
| Muse-Glimmer on llama-server | `--reasoning off` alone | **leaks reasoning** | same logs, the earlier runs | |
| Muse-Glimmer adapter + reasoning on | `--reasoning on --reasoning-format deepseek --chat-template-kwargs '{"reasoning_strength":"low"}' --lora <any 2026-09-11 tplfix adapter>` (no `--skip-chat-parsing`, which reasoning separation cannot use) | **failed all 20/20 multi-entry windows in the 2026-09-14 diagnostic**; resolved by the loss-window fix; the 2026-09-14 `task4k-multin-lossfix` adapter served 768/768 windows with reasoning low and 0 parser failures (row in the 2026-09-17 section) | tnr-0 `diag_muse_server.log` (`--verbose`): `full peg-native output triggering error: <\|start\|>assistant=user<\|message\|>[{"n": 0, …}]<\|eot\|>`; tnr-1 `muse_parser_20line_smoke_tnr1_20260916c/adapter_parser.response.json` is the successful small-output counterexample | The failure is **configuration- and workload-sensitive**. The adapter/header diagnosis remains the leading explanation for the old multi-entry run, but the new build's small smoke means parser support is not categorically absent. Compare the same adapter, prompt, and batch size across builds before calling it a trainer-only bug. `--skip-chat-parsing` bypasses the parser but then reasoning cannot be split from content. Reported upstream on ggml-org/llama.cpp#27025 (closed; different trigger) |
| Muse-Glimmer trainer loss window | `distill_train_muse_multin_templatefix_20260911.py` compute_loss: `keep = (labels != -100).sum().max()`, then `shifted[:, -keep:]` with `logits_to_keep=keep` | **off by one: the first answer token is never supervised** (batch 1, so exactly one token per example). Tokenised check on tnr-1: answer `[' to','=user','<\|message\|>','[{"',…,'<\|eot\|>']`, old window supervises from `'=user'` on. Same bug dropped the leading `[` in the pre-templatefix adapters (the memory's "missing leading `[`"), the first answer token then | the reproduction is the 12-line snippet in the 2026-09-14 session (tokenizer only, no GPU); fixed copy `distill_train_muse_multin_lossfix_20260914.py` keeps every position from the earliest supervised one (`keep = L − first_supervised_index`) and slices `outputs.logits[:, -keep:]` | every `*-tplfix` Muse adapter (task4k-multin, longcontext, hardcases, author-balanced, mixed, both seed-2s) has this defect; they still score +4.4 with `--skip-chat-parsing` because the header is never parsed there. Do not copy the 09-11 trainer's loss into another trainer; the Qwen/Gemma trainers use the HF `labels=` path and are not affected; verify by the same tokenised check before assuming |
| structured attribution responses | request-level `response_format` JSON schema requiring `n` and `speaker` | **works, on two models**: Muse LoRA arm 768/768 answered; Qwen3.8 blank rows 14/54 to 0/0 and the adapter verdict from −2.9 to +1.2 | tnr-1 `muse_product_mixed-tplfix-seed2_jsonschema_20260913/eval.log`; the Qwen3.8 JSON-schema row above | the product default since 2026-09-14 (`structured_output: auto` per LLM profile, issue #522 §9.1; a server that rejects `response_format` is remembered for the run); schema validity still does not guarantee source-attested speakers, so the semantic gates stay |
| Muse JSON contract and serving path | newer llama.cpp build with Muse parsing/schema path versus the older A100 build using `--skip-chat-parsing` | **configuration implicated; adapter contribution unisolated**: tnr-1 still emits `expected N entries, got 1`/malformed JSON under the older path, while the known-good newer-build Muse evaluation answered 768/768; the rightsclean-lossfix adapter also showed the failure on tnr-0 | tnr-1 `muse_release_longcontext_recovery_20260916b/eval.log`; tnr-0 `muse_rightsclean_partial_20260916.md`; known-good `muse_product_mixed-tplfix-seed2_jsonschema_20260913/eval.log` | do not blame the model or llama.cpp alone until the same base/adapter, prompt, and book are compared across builds and batch sizes (including batch 1) |
| Qwen3-14B four-arm serving smoke | A100 llama.cpp `b6b003d2c`, 20-line request, base/adapter × parser/skip-parser, reasoning on | **mixed framing, all arms completed**: adapter+parser returned a JSON list of 20; base+parser returned 20 newline-delimited objects; both skip-parser arms returned `<think>` text plus content rather than a JSON list | `cloud_pull_20260916/tnr1/qwen_parser_20line_smoke_tnr1_20260916/` | confirms the rebuilt binary serves Qwen and loads the adapter; it is not a product accuracy result. Parser and response-shape handling must accept the base newline-object form or enforce the schema before promotion |
| product-window repair checklist (Gemma, Muse, Qwen) | preserve four-book gold evaluation; use 4096 completion budget; enforce JSON structure where the server supports it; use batch 10 for Qwen speaker attribution; wait for every same-GPU predecessor to exit | **queued for confirmation** | tnr-1 Muse JSON-schema rerun; tnr-2 Qwen batch-10 rerun; Gemma contract/canary queue on tnr-4 | Gemma needs one response object per frozen entry, Muse needs parser/reasoning containment, and Qwen needs smaller attribution batches when source-attestation retries exhaust |
| Qwen reasoning-control diagnostic | single-book `seriesd3` (the hardest measured Qwen book), base-only; explicit `/think` and `/no_think`, recommended thinking sampling (`temperature 0.6`, `top_p 0.95`, `top_k 20`), batch sizes 10/25/5, and 4k/8k/16k completion ceilings | **queued; no result yet** | tnr-2 `/home/ubuntu/qwen_reasoning_matrix_tnr2_owari_20260916b.sh` and its four versioned tags | replaces the six queued four-book arms; the active four-book Michel-low run is unchanged. This isolates budget exhaustion from prompt, sampler, and batch-size effects. A true two-generation thinking-budget implementation remains untested |
| Qwen reasoning four-arm smoke | A100 llama.cpp `b6b003d2c`, 20-line fixture, Qwen sampling (`temperature 0.6`, `top_p 0.95`, `top_k 20`), `/no_think` plus `/think` budgets 4096/8192/16384 | **all four completed with `finish_reason=stop` and 20 objects**; reasoning traces were 0, 4,807, 2,703, and 2,533 characters respectively. This smoke did not truncate at any tested ceiling, so it does not reproduce the long-book budget failure | `cloud_pull_20260916/tnr1/qwen_reasoning_research_4arm_tnr1_20260916/` | confirms the Qwen-specific control path and sampler. It is not an accuracy result; the 4k/8k/16k arms need a hard multi-entry/book fixture to test budget exhaustion |
| Qwen reasoning four-arm schema smoke | Same A100/Qwen fixture and research controls, with strict array JSON schema in `response_format` | **all four completed with `finish_reason=stop`, valid JSON arrays, and exactly 20 objects**; reasoning chars were 0, 2,047, 2,947, and 1,307 for no-think/4k/8k/16k. The schema removed the newline-delimited shape seen in the unconstrained run | `cloud_pull_20260916/tnr1/qwen_reasoning_schema_4arm_tnr1_20260916/` | this is the preferred Qwen request recipe, but it is still a smoke result; validate the schema path on a hard multi-entry book before promotion |
| Qwen reasoning production recipe | First pass: Qwen `/think` with `--reasoning-format deepseek`, a measured budget (start at 4096), `temperature 0.6`, `top_p 0.95`, `top_k 20`; second pass: a separate `/no_think` request containing the original lines, roster, and draft, with `temperature 0` and strict array `response_format` schema | **JSON contract works with the adapter and reasoning**: the real-fixture adapter+think arm returned 20/20 schema-valid objects and stopped normally | `cloud_pull_20260916/tnr1/qwen_real_fixture_two_stage_4arm_tnr1_20260916/` | do not rely on schema enforcement during a thinking generation (llama.cpp #20345 reports grammar can be inactive then); keep reasoning and formatting separate. Before scoring, canonicalize aliases, require exact contiguous indices, roster membership or `UNKNOWN`, unchanged source text, and reject leftovers. The real 20-row diagnostic scored only 0--5/20 because it omitted surrounding passage context; that is a context/attribution failure, not a JSON failure |
| Qwen Michel-low small-context | single-book `seriesd3`, base-only, `prompt_variant: michel_low_smallctx`, reasoning low, batch 25, max_tokens 4096 | **stopped; invalid as a promotion measurement** | tnr-2 artifact `qwen3-14b-michel-low-smallctx-tnr2-base-20260916.json` | repeated missing-speaker/JSON failures and PassExhausted windows; stop released the GPU for the controlled sampler/budget matrix. Preserve the artifact as failure evidence, not a score |
| Muse rightsclean-lossfix partial diagnostic | Muse base/LoRA, reasoning low, product batch 25; stopped after three books when the LoRA repeatedly returned one object for multi-entry windows | **partial negative; not promotion-grade**: base 505/606 (83.3%), LoRA 28/606 (4.6%), LoRA unanswered 555; `seriesd3` not run | `ab_test_runtime/muse_rightsclean_partial_20260916.md` plus retained tnr-0 checkpoint/log | the base was healthy; the loss-fixed adapter still has a severe output-contract failure, so the GPU was released rather than spending another book on the same failure |
| LoRA voice serving | bf16: unmerged PEFT with fp32 adapters; fp32: `merge_and_unload()` (#1710) | Bounded native-Windows ROCm evidence; CUDA/Linux ROCm untested | [Results](fork-adoption-evidence/1710/rocm-20261105/README.md): dtype-wide switch, no serving opt-out; lower logit error, +64.3% median line time / +78.9% median generation/audio time versus merged. Goal 4.1 is not met. Recovery certificates/window reuse and guarded Restore are unavailable for new bf16 LoRA takes (audition-only). Old v3 evaluations require re-evaluation; integrity-valid unbound v4 evaluations are historical. New v4 evidence binds the observed device, dtype and merge mode; cold or mismatched engines cannot reuse it as current. Historical matched probes remain auditionable; promotion rechecks full evidence against the observed mode. #1710 remains open. | |

## Runtime update and queue recovery (2026-09-16)

| item | recipe/result | status | evidence and guard |
|---|---|---|---|
| local llama.cpp-hip | upstream `0.4.1-dev`, commit `4bc272f`; `GGML_HIP=ON`, graphs and no-VMM enabled; RX 9070 XT | **works** | plain generation and strict JSON-schema smoke both returned HTTP 200; schema output contained required `speaker` and `why` fields. The previous `0.4.0-dev` binary is backed up outside the tree. |
| local 12-hour validation batch | one model at a time: Muse base four-book low-reasoning control, Muse task4k adapter comparison, then Qwen3-14B hard-book control | **running** | `ab_test_runtime/local_12h_20260916/`; first six Muse windows all stopped normally at 25–38 s/window. Do not run a second local llama server concurrently. |
| same-GPU evaluator dispatch | never run two evaluators against one llama-server; adapter scale toggles are shared server state | **required safety rule** | duplicate older PIDs on tnr-0, tnr-1, and tnr-4 were stopped on 2026-09-16. Any artifacts produced while two evaluators overlapped are diagnostic only and must not be used for promotion. |
| Muse Michel-low adapter arm | Muse `pdnc_verified_additions` adapter, reasoning low, multi-entry product batch | **collapses** | tnr-4 `muse_michel_low_low_20260916_working/eval.log`: repeated two-token responses, missing JSON, and `PassExhausted` from window 42 onward. The adapter was stopped, not scored. |
| Muse task4k-multin-lossfix recovery | same Muse base with `task4k-multin-lossfix`, one-book `seriesd3`, reasoning low, schema auto | **serves correctly; the completed book and the four-book run are nulls** (2026-09-17 section) | tnr-4 `/home/ubuntu/muse_failed_onebook_task4k-multin-lossfix_20260916/eval.log`: server healthy and first window returned a valid 1,071-token response. Complete the book before interpreting accuracy. |
| tnr-2 / tnr-1 Qwen overnight queues (`/tmp/qwen14_overnight_*`) | restart the server before the evaluator and use the four-book checkpointed queue | **repaired, then found to be the wrong instrument** (see the 2026-09-17 section: the schema evaluator pins reasoning to none while the server reasons with a 1024 budget) | `/tmp/qwen14_overnight_queue_20260916f_rerun.log`; the prior attempt died with connection-refused/503 because its server exited. The restarted run reached the final `seriesb03` window; one row used the documented last-attempt fallback. |
| DeepSeek local_title_001 judges | judges A–E, three books, retain agreement plus each judge's `why` | **complete, not live** | The local run logs and review files are complete. No active process is expected; current API balance measured at $16.07. |

These recovery results separate serving failures from model/prompt failures. A two-token response or a concurrent evaluator is an instrument failure, not an adapter score. Re-run the affected arm with one evaluator, one server, a fresh tag, and the updated binary before promotion.

## Negatives that were setup defects, not results (2026-09-17)

Three adapter verdicts in this file and in GOALS were written as "the adapter
does not help" when what had been measured was a broken instrument. They are
listed here so the pattern is visible: in every case the score was real, the
sentence around it was wrong, and the defect was found by reading the raw
artifact (server output, tokenised label window, trace file) rather than the
loss curve or the accuracy number. Rule 19, again.

| verdict as first written | what was actually wrong | how it was found | status | notes |
|---|---|---|---|---|
| Muse gen 1 (09-09) adapters "0/768, unusable" | trainer built the assistant turn without the template's ` to=user<\|message\|>` header and ended it with the wrong token; the adapter dropped the leading `[` of every answer | reading the raw completions against the official template render | the zero was real, the adapter was never measurable; "tplfix" retrain | |
| Muse gen 2 (09-11, tplfix) "adapter + reasoning fails every window; harmony parser / channel envelope" | the loss window sliced one token short, so the first answer token (` to`) was never supervised and the adapter emitted `assistant=user`; the parser was right to reject it | `--verbose` server log + a 12-line tokenisation check of the label window | "lossfix" retrain; the tplfix +4.4/+8.5 stand only for the reasoning-off path | |
| Muse gen 3 (09-14/15, lossfix) "adapters do not help Muse: null / negative with reasoning on" | training turns carried no reasoning channel, so the adapter taught the model to answer without thinking and was served in a mode where thinking is the accuracy (reasoning-trace collapse, arXiv 2605.21127; Unsloth's Muse guide: "mix reasoning-style examples with direct answers"). 98-100% of Muse's own correct traces are grounded in the row's context, so the reasoning itself was never the problem | the trace-quality filter (`filter_traces.py`) and the literature | gen-3 RFT retrain in flight (k=4 at T=0.7, own traces as `reasoning_content`); the first Muse adapter measured with its training shaped like inference | |
| Qwen3.8-27B "hurts at the product window, −2.9" | free-form JSON with no schema: 54 LoRA rows blank; the blanks were the whole deficit | the schema rerun, 0 blank rows, +1.2 | null, not negative; and the base with reasoning is 82.9, the second-strongest local-class base measured | |
| Qwen3-14B reasoning-on chains "wrong instrument (reasoning pinned to none against a 1024 server budget)" | my inference from the code; the checkpoints showed 76% bases with no blanks; the runs were fine | reading the artifact instead of the mechanism | withdrawn the same day; those chains produced the best Qwen3-14B number (mixed + reasoning, 78.0) | |
| Muse 2026-09-11 artifacts at "0%" (`author-balanced-tplfix`, `hardcases`, `task4k`, `longcontext-tplfix`, and the lossfix pair) | a bad CUDA library path: the server never answered, the harness scored 768 blanks | the one-book Owari reruns with the corrected path and a fail-loud health check (tnr-0, 2026-09-17, reasoning low, schema): base **121/162 = 74.7%**, 0 blanks; mixed-lossfix 69.1% (+19/−28), task4k-multin-lossfix 70.4% (+15/−22), both 0 blanks: **served correctly, mildly negative on the hardest book**, in line with their four-book −7.7 / −0.8. longcontext-tplfix 45.1% with 56 blanks: a gen-2 (loss-window bug) adapter, still broken as expected | the zeros were the instrument; the adapters' real verdicts are the lossfix rows above. author-balanced-tplfix's rerun was stopped at window 87 for the prompt grid and resumes after it | `cloud_pull_20260917/tnr0/lora_serving_eval__muse-glimmer-30b-*-onebook-owari-workingrecipe-20260917.json` |
| Muse gen 3 `michel2_full` RFT set (09-20/24), queued as "prompt-matched michel2_full" | `gen3_traces_michel2_full_20260920.py` line 25 calls the real production builder with **one** entry (`build_variant_request("michel2_full", [entry], …)`), while production `michel2_full` sends 25 segmented entries with 2,000 characters of surround. The variant name matched, so the chain's `grep -q michel2_full` preflight passed. All 40,616 trace rows are single-quote prompts (median user prompt 1,023 chars against 7,389 for a real window), all 40,616 carry the pre-#616 system prompt ("You assign speaker names to the spoken lines…") that the 2026-09-19 rewording replaced, and 800 rows are The Sun Also Rises, an evaluation book | reading the trace rows after the training step died on a renamed trainer; the name checked out and the shape did not | blocked 2026-09-23 before it trained. The 61 h of A100 sampling is unusable and **cannot be filtered into shape**; dropping the 800 contaminated rows still leaves a teacher that answered a different question. Rebuilt as the window25 set below | |

**Rule for this file:** a negative adapter row needs the sentence "served correctly: N/N windows answered, 0 parser failures, base arm matches the standalone base" before it can say the adapter is the cause. None of the rows above had it.

### The window25 rebuild (2026-09-24)

The replacement training set is built from PDNC source text, `quotation_info.csv`
and `character_info.csv` at `michel2_full_window25_surround2000`: 25 entries per
window, 2,000 characters of evidence on each side, gold multi-entry completions.
1,993 windows, and **all nine evaluation books are excluded** (checked against the
data, not only the manifest: the book pattern returns 125 on a book that is present
and 0 on each of the nine holdouts).

**Correction (2026-09-24, same day).** The first version of this section, and the
pull request that added it, said this set was "the contract production actually
serves". On the window shape and the holdouts that was true. On the PROMPT it was
not, and the mistake was the same one this file criticises two rows above: the
manifest said `prompt_contract: michel2_full_window25_surround2000` and that label
was taken for the thing. The builder wrote its own strings. Measured against the
served prompt:

| | first window25 build | shipped `michel2_full` |
|---|---|---|
| system prompt | 234 chars | **2,071 chars** (`MICHEL2_SYSTEM`) |
| narration entries | unmarked running text | **`[n] text`** |
| expected answer | the spoken lines only (~7 objects) | **every entry (25), `NARRATOR` for narration** |

So it was not a shorter preamble. It was a different task. The first build asked
the model to name the speakers of the quoted lines. The shipped prompt asks it to
label all 25 marked entries. The missing clause is
exactly the one #616 added because models were dropping narration. `build_window25
_michel2_full_20260924.py` now **imports** `MICHEL2_SYSTEM`, `MICHEL2_INSTRUCTION`
and `surround_passage` from `attribution_prompt_variants` instead of carrying
copies, so the training prompt is rendered by the code that serves it. Verified on
the output: system 2,071 chars, 25 completion objects with `NARRATOR` on narration,
`[n]` markers present, and 0 rows for each of the nine evaluation books. Re-measured
tokens after the rebuild: p50 3,345, max 5,965, so `max_len 8192` still truncates
nothing. The first adapter (`muse_adapters_20260924_window25`) is kept but is not a
product adapter: it is matched to a prompt the product does not send.

**Correction for the released adapters, 2026-12-13.** The Muse window25b
v1.0.1, Qwen3.6-35B-A3B window25 v1.6.0 and Qwen3-8B window25 v1.6.7
training manifests all record the same 1,993-window file. A rebuild with the
archived builder and the prompt at `37b012bb` matched its SHA-256
`484752e19b123e090325d93081ce157f854501cbf76207c14705c0696c9f57b1`.
The builder put earlier entries in reading order but reversed the characters
within each entry in BEFORE. Unlike current serving, the builder omitted
speech quotes in the surrounding context. The prompt template matched
current serving. The evidence format differed. A separate 975-window fold-swap rebuild matched its own
manifest and showed the same reversal. These checks establish the contents
of the recorded inputs. They cannot establish which rows each trainer kept.

The trainer did not change: `distill_train_muse_window25_20260924.py` is a byte copy
of the blocked `distill_train_muse_gen3_20260917.py`, whose `build_examples` already
takes `{system, user, completion}` rows verbatim. Only the data was wrong. The recipe
is the one Muse row in this file that actually won (task4k-multin template-fixed,
+4.4): 1 epoch, lr 2e-4, r16 α16, bf16, with `max_len` 4096 to **8192**, because
these windows measure p50 2,624 and max 5,166 tokens under the Muse tokenizer and
the trainer's 2048 default would truncate 96.4% of them, taking the completion (the
label) with it. Smoke step peak VRAM 63,873 MiB of 81,920.

No result yet. The corrected adapter (`muse-window25b`) trained on tnr-1 and
converted at 2026-09-24 12:51Z; it is being swept across four Muse quants
(Q4_K_M, Q3_K_XL, IQ3_M, IQ3_XXS) on tnr-2 and tnr-4. Per the rule above it gets a
verdict only after those paired runs, with the answered-window count stated. Its
final training loss was 0.0042, which is not evidence of anything: most of the 25
targets in a window are `NARRATOR`, so a model can score well on loss by learning
the shape.

## Adapter and roster results checked against the artifacts (2026-09-17)

Every completed artifact on the four boxes was pulled and rescored with the
paired row-level scorer (`cloud_pull_20260917/`, `cloud_pull_20260916/`).
Accuracy counts unanswered rows in the denominator; `+/-` is the paired
transition count against the arm's own base on the same server.

| model/adapter | fixture | base | adapter | delta | paired | verdict |
|---|---|---:|---:|---:|---|---|
| Muse task4k-multin-lossfix, reasoning low, schema | four books, 768 | 81.5 | 80.7 | −0.8 | +53/−59, p=0.64 | **null**, and the first Muse adapter that served with reasoning on: 0 blank rows, 0 parser failures, so the loss-window fix holds |
| Muse mixed-lossfix, reasoning low, schema, shipped prompt | four books, 768 | 84.0 | 76.3 | −7.7 | +51/−110, p=4e-6 | **negative** (the tag says "michel"; the run used `--prompt-variant default`) |
| Muse task4k-multin-lossfix, one book | seriesd3, 162 | 74.7 | 70.4 | −4.3 | +15/−22, p=0.32 | null on a slice of the row above |
| Muse base, reasoning low, roster-by-mention | four books, 768 | 81.5 (full roster) | 78.3 | −3.2 | - | **negative**: the serial-novel roster rule (names attested in the window + the previous window's cast) loses on Muse as it did on Qwen (63.4 vs 63.0, null) |
| Qwen RiQuA adapter, reasoning low (budget 1024), schema, default prompt (Codex tag "michel-hardness" = default prompt; its base per book equals the rights-clean run's base exactly) | four books, 768 | 66.1 | 71.4 | +5.3 | +100/−60 | works; below rights-clean + reasoning (74.7) and mixed + reasoning (78.0) |
| Qwen rights-clean adapter on the product's own RX 9070 XT, reasoning low (budget 1024), schema, default prompt (`run_chains/qwen_local_rightsclean_budget_20260917.sh`) | seriesb03 385 / setcx18 88 / seriesa16 133 / seriesd3 162 | 70.4 / 68.2 / 64.7 / 48.8 (pooled 64.6) | 83.1 / 71.6 / 78.2 / 62.3 (pooled **76.6**) | **+12.7** / +3.4 / **+13.5** / **+13.6** (pooled **+11.9**) | +63/−14 / +8/−5 / +33/−15 / +33/−11 | works locally as it did on the A6000 (+11.7); **the local default for Qwen3-14B**. Artifacts `lora_serving_eval__qwen3-14b-rightsclean-local-9070xt-product-batch25-budget1024-schema-{seriesb03,setcx18,seriesa16,seriesd3}-20260917.json` |
| Qwen RiQuA, 3 epochs | four books, 768 | 61.7 | 69.7 | +8.0 | +112/−51, p=2e-6 | works; below the rights-clean stack |
| Qwen rights-clean stack with RiQuA ×2 | four books, 768 | 61.7 | 70.6 | +8.9 | +131/−63, p=1e-6 | works; below the plain stack's **+11.7** (73.4, the best Qwen adapter measured); more RiQuA does not help |
| Qwen rights-clean, **reasoning budget 512 / 1024 / 2048** (tnr-2, 2026-09-17/18) | four books, 768 | 66.7 / 66.1 / 67.1 | 74.7 / 74.7 / 75.9 | **+8.1 / +8.6 / +8.8** | +119/−57 / +127/−61 / +124/−56 | the budget dial is flat: thinking longer buys the adapter nothing, and 512 is the cheap setting. `lora_serving_eval__qwen3-14b-rightsclean-tnr2-cleangold-budget{512,2048}-schema-20260917.json` |

**On Muse the base with reasoning low is the recipe.** Three loss-fixed
adapters have now been served correctly with reasoning on: task4k-multin is a
null, mixed is negative, rightsclean returned one object per multi-entry
window (partial diagnostic above). None beats 81.5.

**Numbers withdrawn from the first draft of this section, and why.** The tnr-1
`/tmp/qwen14_overnight_*` chains (2026-09-16) drive `lora_serving_eval_muse_jsonschema_20260913.py`,
which pins `reasoning_strength: none` in the request body, against a server
started with `--reasoning on --reasoning-budget 1024`. Qwen thinks, the
1024-token budget cuts it off, and the score is the instrument, not the
adapter: the DraCor-English arm read "27.9 to 64.5" (its checkpoint shows the
base collapsing to 47.5% before the run died) and the RiQuA arm read "72.4 to
72.8" with a base far above the shipped prompt's 63.0. The committed results
stand: DraCor-English −3.9, RiQuA +6.0. Any run of that evaluator with
`--reasoning on` on the server is diagnostic only. The 2026-09-11 Muse
artifacts at 0% (`author-balanced-tplfix`, `hardcases`, `task4k`) are invalid
parser/instrument runs, not quality measurements. They are queued for a
one-book Owari rerun with the corrected CUDA library path and fail-loud server
health check; do not interpret the old zero as an adapter verdict.

## Downloaded scores and Muse one-book reruns (2026-09-17)

Completed cloud artifacts were pulled to `cloud_pull_20260917/` and rescored
locally with the paired row-level scorer. Accuracy includes unanswered rows.

| model/adapter | fixture | base | adapter | delta | paired p | verdict |
|---|---|---:|---:|---:|---:|---|
| Muse mixed-lossfix + Michel-low | four books, 768 rows | 645/768 (84.0%) | 586/768 (76.3%) | −7.7 pp | 3.83e-6 (`+51/-110`) | negative; do not promote |
| Qwen RiQuA | four books, 768 rows | 556/768 (72.4%) | 559/768 (72.8%) | +0.4 pp | 0.864 (`+70/-67`) | null |
| Qwen DraCor-English | four books, 768 rows | 214/768 (27.9%) | 495/768 (64.5%) | +36.6 pp | 1.87e-54 (`+324/-43`) | audit first: anomalous seriesb base collapse |
| Muse task4k-multin-lossfix | Owari, 162 rows | 121/162 (74.7%) | 114/162 (70.4%) | −4.3 pp | 0.324 (`+15/-22`) | negative; do not promote |

The valid under-base Muse adapters (`longcontext-tplfix`, `mixed-lossfix`, and
`task4k-multin-lossfix`) run first on tnr-0. The three historical 0% cases
(`author-balanced-tplfix`, `hardcases`, and `task4k`) run afterward. The new
launcher is `ab_test_runtime/muse_failed_onebook_queue_20260917b.sh`; it
exports the CUDA library directories, checks that `llama-server` remains alive
during health polling, and runs one evaluator per server. The first attempt
failed before evaluation because `libcudart.so.13` was not discoverable; no
score was taken from that attempt.

## Small quants of the two best local bases (2026-09-17, in flight)

All cells: michel2_full, reasoning low (server `--reasoning-budget 1024`), JSON
schema, base only, the same 768 rows. The question is how small a file still
holds the score for a 16 GB card, and for the 6 GB / 8 GB cards users write
in with. The MoE runs with experts in system RAM (`--n-cpu-moe`), so its file
size is a RAM requirement, not a VRAM one.

| model | quant | file | score | evidence |
|---|---|---|---:|---|
| Qwen3.6-35B-A3B (temp 0.6) | UD-Q4_K_XL | 22.4 GB | **89.6** (0 blank) | tnr-0 `qwen36-35b-a3b-thinking-michel2_full-*` |
| Qwen3.6-35B-A3B | UD-IQ3_XXS | 13.2 GB | **88.0** (0 blank; 91.4 / 83.0 / 88.7 / 82.1) | tnr-2 `*-iq3xxs-*` |
| Qwen3.6-35B-A3B | UD-IQ2_XXS | 10.8 GB | **87.8** (0 blank; 91.7 / 81.8 / 88.7 / 80.9) | tnr-0 `*-iq2xxs-*` |
| Qwen3.6-35B-A3B | UD-IQ1_M | 10.0 GB | **85.0** (0 blank; 87.8 / 81.8 / 83.5 / 81.5) | tnr-0 `*-iq1m-*` |
| Qwen3.8-27B (dense) | UD-Q4_K_M | 16.5 GB | **89.8** (0 blank) | tnr-0 |
| Qwen3.8-27B | UD-Q3_K_XL | 13.1 GB | **87.5** (0 blank; 88.8 / 87.5 / 91.0 / 81.5) | tnr-2 `*-q3kxl-*` |
| Qwen3.8-27B | UD-IQ2_XXS | 7.3 GB | **83.1** (5 blank; 85.5 / 78.4 / 84.2 / 79.0) | tnr-2 `*-iq2xxs-*` |
| Qwen3-30B-A3B-Thinking-2507 | UD-Q4_K_XL | 17.7 GB | 78.5 (**41 blank**; 86.2 / 75.0 / 68.4 / 70.4) | tnr-4: the older MoE; blanks are windows that spent the budget thinking |
| Qwen3.5-9B (dense) | Q4_K_M | 5.7 GB | 71.9 (10 blank; default prompt 62.6) | local |
| Qwen3-8B (dense) | Q4_K_M | 5.0 GB | 71.7 (4 blank; default prompt 60.8) | local |

Read across: the A3B loses 1.6 points from 22.4 GB to 13.2 GB, 1.8 to 10.8 GB
and 4.6 to 10.0 GB; the dense Qwen3.8 loses 2.3 to 13.1 GB and 6.7 to 7.3 GB.
Every A3B rung beats every Qwen3.8 rung of similar file size, and the 10 GB
IQ1_M (85.0) beats Muse's 13.4 GB Q3 (81.5) and Qwen3-14B's best prompt
(82.0). Speed on the RX 9070 XT, measured 2026-09-17: IQ1_M fully on the card
82 tok/s; with experts in system RAM (`--n-cpu-moe`) IQ1_M 22, IQ2_XXS 20,
IQ3_XXS 17 tok/s, so a 6–8 GB card runs the 88-point model at 17 tok/s
provided it has ~16 GB of RAM for the experts.

### The same ladder with the michel2-shape rights-clean adapters (2026-09-20)

Paired base to adapter on one server, adapter scale toggled through
`/lora-adapters`, `michel2_full`, JSON schema, temperature 0 (A3B 0.6), 768
four-book rows; the two-book PDNC column is Emma (held out, 318 rows) and The
Sun Also Rises (a training novel, 345 rows). "on/off" is server reasoning.
Every arm served correctly (0 errors, 0 retries, ≤1 blank row).

| base | rung | reasoning | four-book | Emma | Sun | evidence |
|---|---|---|---:|---:|---:|---|
| Qwen3.8-27B | Q4_K_M | off | 87.4 to 88.3 (+0.9, +21/−14) | 99.1 to 99.1 | 83.8 to 87.2 | tnr-4 `qwen38-27b-q4-k-m-rightsclean-michel2-adapter-*-reasoningoff` |
| Qwen3.8-27B | Q4_K_M | on | 89.8 to 89.8 (0, +16/−16) | 99.7 to 99.4 | 93.3 to 90.4 | `…-reasoningon` |
| Qwen3.8-27B | Q3_K_XL | on | 87.5 to **88.8 (+1.3, +30/−20)** | 99.4 to 99.7 | 87.5 to 87.0 | `qwen38-27b-q3-k-xl-…` |
| Qwen3.8-27B | IQ2_XXS | on | 83.1 to **85.7 (+2.6, +49/−29)** | 91.2 to 92.1 | 82.3 to 81.2 | `qwen38-27b-iq2-xxs-…` |
| Qwen3.6-35B-A3B | IQ1_M | off | 82.9 to **85.9 (+3.0, +65/−42)** | 97.8 to 96.2 | 71.6 to 67.0 (81.0 raw / 87.5 with the roster echo read as the app reads it) | tnr-0 `qwen36-35b-a3b-iq1m-rightsclean-michel2-adapter-*` |
| Qwen3.6-35B-A3B | IQ1_M | on | 87.5 to 85.0 (−2.5, +38/−57) | 96.2 to 98.1 | 82.3 to 84.1 | |
| Qwen3.6-35B-A3B | IQ2_XXS | on | 88.3 to 87.9 (−0.4, +46/−49) | 95.6 to 95.3 | 80.3 to 80.6 | |
| Qwen3.6-35B-A3B | IQ3_XXS | on | 87.5 to 86.6 (−0.9, +36/−43) | 95.6 to 82.7 (93.1 echo-stripped) | 80.9 to 72.8 | 79 of 663 adapter rows are the roster-line echo (§Prompt) |
| Qwen3.6-35B-A3B | Q4_K_XL | on | 90.8 to 88.5 (−2.2, +31/−48) | 96.9 to 95.3 (98.1 echo-stripped) | 83.5 to 81.4 (85.8 echo-stripped) | `qwen36-35b-a3b-q4kxl-…` |
| Qwen3.6-35B-A3B | IQ3_XXS, **nine PDNC novels** (2,655 rows), tnr-2 | low | **91.6 to 71.3 raw; 90.9 with the roster-line echo read as the app reads it** (546 of 2,655 adapter rows echo; Northanger 90.7 to 25.9 raw) | 96.2 to 75.5 (97.2 stripped) | 87.0 to 84.6 | `a3b-iq3xxs-rightsclean-michel2-adapter-michel2_full-tnr2-pdnc9lite-low-schema-20260917`; independent tnr-0 repeat: `lora_serving_eval__a3b-iq3xxs-on-michel2_full-pdnc9-tnr0-20260923.json` (strict 92.3 to 72.8, +74/−582) |
| Qwen3-14B | Q4_K_M, nine PDNC novels (2,655 rows), `default` prompt | low | 67.6 to **72.6 (+5.0)** | | | tnr-2 `qwen3-14b-rightsclean-default-tnr2-pdnc9lite` |
| Qwen3-14B | same, `michel2_full` | low | 84.3 to 84.3 (0; Emma 89.6 to 95.9, P&P 88.9 to 77.0, S&S 87.4 to 82.1) | | | `qwen3-14b-rightsclean-michel2_full-tnr2-pdnc9lite` |
| Qwen3.8-27B | Q4_K_M, **nine PDNC novels**, reasoning off | off | 93.5 to **95.8 (+2.4, +92/−29, p=8e-9)**; held-out eight 94.9 to **97.1** | 99.1 to 99.1 | 83.8 to 87.2 | `qwen38-q4km-off-michel2_full-pdnc9-tnr4-20260922` |
| Qwen3.6-35B-A3B | IQ1_M, **nine PDNC novels**, reasoning off | off | 89.4 to 85.7 (−3.7, +130/−228, p=2.5e-7); held-out eight 91.4 to 88.9 | 97.8 to 96.5 | 75.5 to 63.7 | `a3b-iq1m-off-michel2_full-pdnc9-tnr0-20260922` |
| Qwen3-14B | Q4_K_M, held-out eight novels, `default` replication | low | 72.2 to **74.9 (+2.7, +298/−235, p=.007)** | 76.1 to 81.8 | — | `qwen14-rightsclean-default-pdnc8-replication-tnr2-20260922` |

Read across: the dense Qwen3.8 adapter's gain grows as the quant shrinks
(0 to +1.3 to +2.6), which is the shape the adapters were kept for: it earns
its place at Q3_K_XL and below. The nine-novel reasoning-off replication now
shows that it also earns its place at Q4_K_M (+2.4). The A3B adapter's
four-book IQ1_M gain does not generalise: the nine-novel reasoning-off run is
significantly negative. It is also flat-to-negative with reasoning on at every rung, including the shipping Q4_K_XL (−2.2); on the nine novels it is a null once the echo is read (91.6 to 90.9) and −20 as the model writes it, so on any alias-bearing roster its real output is the echo; its
rows were rendered with reasoning off, and the base's own reasoning already
covers what it learned. The Qwen3-14B adapter's +5.0 on the nine novels
under `default` is a null under the product prompt; the adapter and
`michel2_full` supply the same information, and the adapter's `default`-shape
training does not carry (§"Attribution adapters", first paragraph).

### Muse Gen 3 scale pilot (2026-09-22)

The first Gen 3 RFT evaluation used eight held-out PDNC novels, 10 windows per
novel and 631 shared rows. Scale 0.25 improved 92.9 to **96.0** (+23/−3,
p=8.8e-5); scale 0.5 was exactly flat (+22/−22); scale 1.0 regressed to 89.4
(+11/−33, p=.0013). Scale 0.25 is therefore the candidate for the full
40-window replication, not yet a shipping recommendation. A separate clean
batch-8 rerun of the older Muse Q4 rightsclean-lossfix adapter remained a
served-contract failure: 617 held-out LoRA rows were unanswered and the 259
shared answered rows fell 96.1 to 38.2. Keep that adapter experimental.

## Prompt variants × bases, complete cells (2026-09-18)

Same 768 rows, batch 25, JSON schema, base only, reasoning low with the server
`--reasoning-budget 1024` unless the column says otherwise; DeepSeek is the API
with thinking off (its thinking-low cell is separate). A blank cell is not yet
measured. Every artifact is
`ab_test_runtime/experiments/lora_serving_eval__<tag>-20260917.json`; the
structural audit classes them **provisional** (probe-branch harness
`probe/attribute-prompt-v2` at 7a781e4…4d33772, run from a worktree it reports
as dirty), so they are cited here as measured numbers, not as release evidence.

| base | file | default | michel | michel2 | michel2_full | michel2_shot | notes |
|---|---|---:|---:|---:|---:|---:|---|
| DeepSeek v4-pro (API, thinking off) | - | 91.1 | 91.8 | 93.2 | **94.9** | 93.8 | thinking **low, 8k**: michel2_full **95.4** (1 blank), the ceiling; ~$0.50–0.75 per cell |
| Qwen3.8-27B UD-Q4_K_M | 16.5 GB | 82.9 | 84.8 | **90.9** | 89.8 | 90.1 | the best local number on record; the three michel2 variants are within a point (michel2 94.3 / 88.6 / 88.7 / 85.8; shot owari **94.4**, the best owari of any local base); the one base where the worked example does not hurt |
| Qwen3.6-35B-A3B UD-Q4_K_XL (temp 0.6) | 22.4 GB | queued | 86.6 | 87.5 | **89.6** | 86.6 | shot = michel (86.6 both); the surround block is the whole gain |
| Muse-Glimmer-30B UD-Q3_K_XL | 13.4 GB | 81.5 | 78.6 (none: 75.7, 83 blank) | 86.6 (665/768, 0 blank; 90.4 / 81.8 / 84.2 / 82.1; **none: 72.1, 136 blank**; Muse without reasoning loses 14 and goes blank on a sixth of the rows) | **90.5** (695/768, 0 blank; 91.4 / 87.5 / 85.7 / **93.8**, the shipped base's best owari on record, +11.7 over its michel2 owari; `muse-michel2full-low-tnr1-cleangold-replication-20260917`) | queued | `michel` cost 3, `michel2` gains 5; paired on the same rows against default low: +68/-29; against michel low: +76/-15. The shipped base's first owari over 80. full / shot land after the A3B adapter on tnr-1 |
| Qwen3-14B Q4_K_M | 9.0 GB | 65.9 / 66.1 | 78.0 (none 69.3) | 77.5 (none 74.5) | **82.0** (3 blank; 87.3 / 81.8 / 85.7 / 66.7) | 75.7 (27 blank) | +16 from the prompt alone, the largest gain of any base; the worked example hurts here (-6 vs full, 27 blank); the rights-clean adapter under `default` reaches 74.7–76.6 |
| Qwen3-30B-A3B-Thinking-2507 UD-Q4_K_XL | 17.7 GB | - | - | - | 78.5 (41 blank) | - | not pursued further |
| Qwen3-30B-A3B-2507 UD-Q4_K_XL, Instruct / Thinking, default prompt, schema | 17.7 GB | 64.6 / 66.4 (7 blank) | - | - | - | - | below Qwen3-14B under the same prompt (66.1); `qwen3-30b-a3b-{instruct,thinking}-2507-tnr0-cleangold-product-batch25-schema-20260917`; not pursued |
| Qwen3.5-9B Q4_K_M (RX 9070 XT) | 5.7 GB | 62.6 | - | - | 71.9 (10 blank) | - | |
| Qwen3-8B Q4_K_M (RX 9070 XT) | 5.0 GB | 60.8 | - | - | 71.7 (4 blank) | - | Qwen3.5-9B and Qwen3-8B are within noise of each other; both collapse on owari (46.9 / 62.3) |

What holds across bases (2026-09-18, every cell but Muse full/shot in):
michel2_full ≥ michel2 ≥ michel ≥ default on DeepSeek, A3B and Qwen3-14B;
on Qwen3.8 michel2 edges michel2_full; on Muse `michel` costs 3 and `michel2`
gains 5. The surrounding-text block (`--surround-chars 2000`,
`three_pass_attribute_context_chars` in the product) is the single biggest
step on DeepSeek (+1.7), Qwen3-14B (+4.5) and A3B (+2.1). The worked example
(`michel2_shot`) never helps: DeepSeek −1.1, Qwen3-14B −6.3, A3B −3.0,
Qwen3.8 +0.3 vs full. **The michel2 family has won on every base measured, including the shipped
one, and `michel2_full` is the product default since 2026-09-19.** Muse's own
cell confirmed it that morning: `michel2_full` 90.5 vs `michel2` 86.6 vs
default 81.5, zero blank rows, owari 93.8. `generation.three_pass_attribute_prompt_variant`
defaults to `michel2_full` and `three_pass_attribute_context_chars` to 2000
(`config_settings.py`); the Setup dropdown opens on it. A saved `config.json`
keeps whatever it holds; only a fresh install gets the new default. The one
standing exception: the Qwen3-14B rights-clean adapters were trained on the
`default` shape and lose under any other (row above), so serve them under
`default`; the `michel2`-shape A3B and Qwen3.8 adapters are the ones built
for the new default.

## September 22 follow-up: low-quant adapter and Nemotron API baselines

### Muse base quant comparison: nine PDNC novels (2026-09-17/21)

Base-only Muse-Glimmer-30B measurements on the same nine-novel PDNC panel,
with `michel2_full`, reasoning low, JSON schema, temperature 0, and 40 windows
per novel (2,655 rows):

| quant | result | accuracy | conditional accuracy | raw artifact |
|---|---:|---:|---:|---|
| Q3_K_XL, 13.4 GB | 2,478 / 2,655 | **93.33%** | 95.21% (1,869 / 1,963 available) | [`muse Q3`](ab_test_runtime/experiments/lora_serving_eval__muse-q3-michel2_full-tnr1-pdnc9lite-low-schema-20260917.json) |
| Q4 K-quant, about 17 GB | 2,512 / 2,655 | **94.61%** | 95.42% (1,873 / 1,963 available) | [`muse Q4`](ab_test_runtime/experiments/lora_serving_eval__muse-q4-kquant17-michel2_full-tnr4-pdnc9lite-low-schema-20260921.json) |

These artifacts validate as `ok` and share the same gold-fixture hashes and
probe-harness hash, making the comparison like-for-like at the evaluation
instrument level. Both record source commit `4d33772`; their provenance also
records a dirty checkout with `app/default_prompts_attribute.txt` modified.
The explicit `michel2_full` variant was selected for both runs, but this
working-tree detail is retained as a reproducibility caveat. These are base
quant baselines, not adapter gains. See the [reader-oriented comparison and
method notes](docs/results/muse-quant-baselines.md). The queued Muse IQ3_XXS
and IQ3_M measurements are not results yet and are intentionally not scored
here.

**Qwen3.8-27B UD-IQ2_XXS rights-clean adapter, eight-book PDNC pilot:**
paired base to adapter at scale 0/1, `michel2_full`, reasoning low, JSON
schema, temperature 0, 40 windows per book. On all 2,310 requested rows,
accuracy was **89.6% (2,070/2,310) to 91.1% (2,105/2,310), +1.5 pp**.
The strict shared-row comparison (2,292 rows) was 90.2% to 91.4% (+1.2 pp;
108 improved / 80 regressed, paired p=0.0486). This is a small pilot, not a
release-wide claim; the evaluator does not independently observe quant or
adapter precision. Evidence:
`lora_serving_eval__qwen38-iq2-rightsclean-pdnc8-tnr2-20260922.json`.

**Nemotron 3 Ultra 550B A55B, paid OpenRouter, base-only book baselines:**
temperature 0, batch 8, max 4,096 tokens, low reasoning, `michel2_full`,
structured output off. These runs load no adapter and therefore say nothing
about adapter gains. OpenRouter reported the requested model; routing was
configured to prefer Baseten then Venice with provider fallbacks, and provider
hardware is not observed. Per-book accuracy (correct / total):

| book | accuracy | evidence |
|---|---:|---|
| Mansfield Park | 96.7% (710/734) | `lora_serving_eval__nemotron3-ultra-paid-clean-mansfieldpark-michel2full-b8-low-20260922.json` |
| Northanger Abbey | 97.6% (656/672) | `lora_serving_eval__nemotron3-ultra-paid-clean-northangerabbey-michel2full-b8-low-20260922.json` |
| Persuasion | 97.1% (300/309) | `lora_serving_eval__nemotron3-ultra-paid-clean-persuasion-michel2full-b8-low-20260922.json` |
| The Sign of the Four | 85.3% (301/353) | `lora_serving_eval__nemotron3-ultra-paid-clean-thesignofthefour-michel2full-b8-low-20260922.json` |
| The Sun Also Rises | 87.3% (1,536/1,759) | `lora_serving_eval__nemotron3-ultra-paid-clean-thesunalsorises-michel2full-b8-low-20260922.json` |

These are independent per-book fixture runs, not a matched comparison to a
local model or to one another; do not pool the percentages into a model-wide
score. Full row-level traces and run metadata are in the linked artifacts.

## September 23 nine-novel paired follow-up

Three queued reasoning-on `michel2_full` cells completed on the same 2,655-row
PDNC nine-novel panel. Each used 40 windows/book, batch 25, temperature 0,
JSON-schema serving and one server with adapter scale toggled between arms.
All three stored artifacts report validation `ok`, a clean source checkout at
`4d337725`, and the same probe-harness hash. The Sun Also Rises overlaps
adapter training, so this panel is not a wholly held-out test.

| model quant | base | adapter | strict shared rows; improved / regressed; paired p | artifact |
|---|---:|---:|---|---|
| A3B IQ2_XXS, 10.8 GB | 2,431/2,655 (91.6%) | 2,345/2,655 (88.3%) | 2,640; 82 / 166; 1.04e-7 | [raw result](ab_test_runtime/experiments/lora_serving_eval__a3b-iq2xxs-on-michel2_full-pdnc9-tnr0-20260922.json) |
| A3B Q4_K_XL, 22.4 GB | 2,445/2,655 (92.1%) | 1,714/2,655 (64.6%) | 2,644; 62 / 782; 1.60e-159 | [raw result](ab_test_runtime/experiments/lora_serving_eval__a3b-q4kxl-on-michel2_full-pdnc9-tnr0-20260922.json) |
| Qwen3.8 Q4_K_M, 16.5 GB | 2,519/2,655 (94.9%) | 2,545/2,655 (95.9%) | 2,650; 66 / 45; 0.057 | [raw result](ab_test_runtime/experiments/lora_serving_eval__qwen38-q4km-on-michel2_full-pdnc9-tnr4-20260922.json) |

These are raw harness scores. Output inspection explains most of the A3B
Q4_K_XL gap: the adapter copied a roster entry's full `NAME (also: …)` string
on 784/2,655 rows, all marked wrong by the raw scorer. On 727 of those rows,
the leading name exactly matches the expected speaker after the same
punctuation/case normalization used by the scorer. Applying only the existing
`strip_roster_alias_echo` rule to those stored predictions gives 2,441/2,655
(91.9%) versus base 2,445/2,655 (92.1%). The 57 other echoed names do not
exactly match; 157 non-echo adapter rows are also raw-wrong, including 11
blanks. The IQ2_XXS artifact has 88 echoed predictions, 79 exact-name
recoveries, and an offline corrected count of 2,424/2,655 (91.3%) versus
base 2,431/2,655 (91.6%).

The evaluation ran source commit `4d337725`, which returned the full speaker
string; the later roster-echo fix strips that tail in the app's validation and
binding path. This is a deterministic *offline rescore of stored predictions*,
not a rerun of the current app or a full alias-aware product score. It shows
that the raw Q4_K_XL collapse is chiefly an output-format/scoring mismatch,
not evidence of a 27-point recognition loss. The Qwen3.8 improvement remains
descriptive and misses p<0.05 on strict shared rows.

## September 24: an unbounded reply schema, and gen-3's second negative

### The reply schema never required the model to stop

`gemma-4-12b-it-qat-q4_0` returned **264 objects for a 25-entry window**, indices
running to `n=263`, with the array never closed: 4,096 tokens, then 6,144 on the
retry, roughly **eight minutes a window**, no parseable JSON, on every window of
its base cell. Qwen3.8 UD-IQ2_XXS on the same chain, the same box and the same
flags returned `finish_reason=stop` in about 30 s.

The cause was in `ATTRIBUTION_RESPONSE_SCHEMA`, not the model. It is an array of
`{n, speaker}` with **no `minItems`/`maxItems`**, which llama.cpp compiles to
`"[" item ("," item)* "]"`. Every prefix of that is valid and nothing in it
obliges the model to close the array, so stopping is the model's disposition
rather than a constraint. The logged replies are strictly valid JSON items the
whole way, which is how we know the grammar *was* applied and simply had no
stopping condition. The earlier guess that no schema was reaching the server was
wrong, and the response log is what corrected it.

`attribution_response_schema(n)` now sets `minItems = maxItems = n`, which
llama.cpp turns into a bounded repetition. This states to the sampler the rule
`index_head_check` already enforced afterwards: exactly one object per input
entry, every index once. It shapes generation instead of only judging it.

Measured against a live Qwen3.8 IQ2_XXS server, one real 25-entry window:

| schema | finish | completion tokens | parses | items |
|---|---|---:|---|---:|
| none | length | 4,096 | no (prose) | — |
| unbounded (previous) | stop | 1,303 | yes | 25 |
| bounded 25..25 | stop | 1,303 | yes | 25 |

So the bound is a **no-op for a model that already stops**, with identical token
count and identical items. It binds only the runaway case. That probe could not
reproduce the Gemma failure because Qwen does not have it; the 264-item reply is
the evidence for that half.

**Instrument note.** The fix was deployed to all four cloud boxes on 2026-09-24 at
about 13:35Z by atomic rename, so it takes effect at each box's next cell and
running evals keep the module they had already loaded. Rows measured before that
point used the unbounded grammar and rows after it use the bounded one. On every
model measured so far the difference is nil, but the boundary is recorded rather
than assumed. The local `dev11` worktree was deliberately left unbounded so the
six small-model prompt-variant cells match the `default` and `michel2_full` cells
already in their rows.

### Muse UD-IQ3_XXS, nine novels, gen-3 adapter

| arm | score |
|---|---|
| base | 2,459/2,655 = **92.6%** |
| gen-3 rights-clean adapter | 2,363/2,655 = **89.0%** |
| delta | **−3.6 points**, paired **+75/−171** over all 2,655 shared rows |

`michel2_full`, reasoning low, batch 25, schema auto, temperature 0, 40
windows/book; served correctly, both arms from one server with the adapter scale
toggled. This is the **gen-3** adapter, trained on single-entry traces
carrying the pre-#616 prompt and 800 Sun Also Rises rows. It is that recipe's
second measured negative, after −2.0 on the four-book fixture. The contract defect
recorded above has now cost it twice.

The base arm also fills a rung. The Muse base ladder on the nine-novel fixture now
reads **Q4_K_M 94.6, Q3_K_XL 93.3, IQ3_XXS 92.6**, declining monotonically with
quant size, with IQ3_M queued.


### Concurrency changed a fifth of the rows while leaving the total intact (2026-09-24)

The evaluation harness is sequential, so the boxes were running one request at a
time on 48 GB cards. `--workers` was added to overlap windows, and checked
before use on one book, `michel2_full`, Muse Q3_K_XL, 318 rows, one worker
against three:

| | w1 | w3 |
|---|---:|---:|
| correct | 239/318 | 241/318 |
| predictions differing | — | **100** |
| of those, same scored outcome | — | 36 (alias-level or both wrong) |
| of those, **outcome flipped** | — | **64** (31 right to wrong, 33 wrong to right) |

**The totals are the trap.** 239 against 241 looks like agreement; underneath it
a fifth of the rows changed their scored outcome and the flips happened to
cancel. Anything reading accuracy alone would have adopted this. Every adapter
verdict in this file is a PAIRED comparison (+75/−171 and so on), and paired
statistics over rows that move at random are meaningless; the feature would
have quietly corrupted the one statistic the project decides on.

The cause is not the sampler. `make_provider` keeps per-run memory across calls
(`memory["tail"]`, `["previous"]`, `["summary"]`), and the michel2 family renders
it into the prompt as "HOW THE PREVIOUS PASSAGE ENDED", writing it after every
window. Overlapping windows interleave that shared state, so concurrent requests
are answering different prompts. The flips look exactly like that: runs of
`MR. KNIGHTLEY` and `MRS. WESTON` alternating through one conversation, which is
what a wrong "who spoke last" does.

`--workers > 1` is now refused at argument-parse time for every variant except
`default`, which builds no provider and is provably free of the dependency, and
for `--roster-mode mentioned`, whose roster is built from the previous window's
answer. Nothing ever ran with it above 1, so no result in this file is affected.

The throughput problem is real and unsolved: a 48 GB card serving one stream at
a time, `-c 32768` allocated against a largest-observed call of 7,976 tokens.
The fix is per-worker provider memory, not a bigger `--parallel`.

**What did work** is a GPU lease. The chains had been waiting for the card with
`while nvidia-smi --query-compute-apps | grep -q '[0-9]'; do sleep 60; done`,
which is a poll with a race between "is it free?" and "start mine". On this date
five chains sat on that loop on tnr-4 and three started together: four
llama-servers on one card, 42.2 GB of 49.1 GB, every cell at about a third of
its solo rate, 119 s a window against 39 s. `gpu_lease.sh` holds an exclusive
`flock` across the whole cell, server included, and the kernel releases it when
the process exits. One caveat learned the same hour: children inherit the lock
descriptor, so pausing a cell means killing its process tree, not just the
wrapper.


## September 25: the ladder the adapter was built for

### Muse quant ladder, base vs the window25b adapter, four-book gold

One adapter (`muse-window25b.f16.gguf`) served across four rungs of its own base.
Every cell is PAIRED on one server with the adapter scale toggled, `michel2_full`,
reasoning low, batch 25, schema auto, temperature 0, `-c 32768`, `--parallel 1`.
All five artifacts carry the same fixture, `gold_sha256 79d754e1d55c1f6e9815`.

| rung | on disk | base | + adapter | delta | paired | p |
|---|---|---|---|---|---|---|
| Q4_K_M | 15.6 GiB | **90.9** | 88.1 | −2.8 | +5/−10 | 0.302 |
| Q3_K_XL (two boxes) | 12.4 GiB | 89.5 | 90.6 | +1.1 | +15/−11 | 0.557 |
| IQ3_M | 11.9 GiB | 85.2 | 89.2 | +4.0 | +12/−5 | 0.143 |
| IQ3_XXS | 10.4 GiB | 85.8 | 90.3 | +4.5 | +12/−4 | 0.077 |
| **IQ3_M + IQ3_XXS pooled** | | **85.5** | **89.8** | **+4.3** | **+24/−9** | **0.014** |
| *the same two rungs on nine novels* | | *92.4* | *92.6* | ***+0.3*** | *+212/−197* | ***0.489*** |

**No single rung is significant and none should be quoted as if it were**; 176
rows cannot resolve four points. Pooling the two IQ3 rungs can, and does:
24 improved against 9 regressed, p = 0.014.

The shape is the result, not any row. **The base falls 90.9 to 85.5 down the
ladder while the adapter arm stays flat at 88–91.** The adapter is not adding
attribution skill; it is buying back what quantisation takes away. That is the
first end-to-end confirmation of the premise these adapters were trained on, and
it means the honest claim is "the adapter makes the small quants usable", not
"the adapter improves Muse"; at Q4_K_M it measured 2.8 points WORSE.

Q3_K_XL ran independently on tnr-1 and tnr-4: base 90.3 / 88.6, adapter 90.9 /
90.3. **A 1.7-point spread between two boxes on identical configuration is the
noise floor for this fixture**, and it is the same size as the Q4 and Q3 effects,
which is the arithmetic reason those two rows are reported as flat rather than
as a loss and a win.

### What the adapter is actually doing: repair, not improvement

The flat adapter line above has a mechanism, and two simpler explanations are
ruled out first.

**It is not the output contract breaking.** At every rung the base's errors are
overwhelmingly "a valid roster name, wrong person": 11 of 16 wrong rows at
Q4_K_M, 20 of 26 at IQ3_M. Empty replies are 0 or 1. JSON, indices and roster
format all survive to IQ3_XXS. This is what separates IQ3_XXS from IQ2_XXS,
where the contract really does collapse (2,613 empty of 2,655).

**It is not mode collapse.** Low quant does not retreat onto a few frequent
names. Distinct speakers predicted are 45–51 against gold's 52, and prediction
entropy 4.66–4.84 against gold's 4.82, at every rung and in both arms.

So quantisation degrades *discrimination* diffusely, breaking nothing
structural. The lower-precision model gets worse at choosing among several
plausible speakers.

What the adapter does about that, splitting the 176 rows by what the BASE did at
high versus low quant (Q4_K_M and IQ3_M, both from tnr-4, so no cross-GPU drift
in this comparison) and asking what the IQ3_M adapter arm makes of each group:

| row group | n | adapter correct |
|---|---|---|
| lost to quantisation (Q4 base right, IQ3 base wrong) | 14 | **10 = 71%** |
| survived quantisation (base right at both) | 146 | 141 = **97%** |
| hard (base wrong at BOTH quants) | 12 | 2 = **17%** |

That is the shape of a repair, not an upgrade: it recovers most of what
quantisation broke, leaves working rows alone, and barely touches problems that
were never about quantisation.

**Why that yields a flat line and a negative at Q4_K_M.** Two terms compete. The
collateral cost is roughly constant: the adapter breaks 3–6% of rows the base
already had right, at every rung. The damage available to recover grows as the
quant shrinks: 0 rows at Q4_K_M, 5 at Q3_K_XL, 14 at IQ3_M, 11 at IQ3_XXS. At
Q4_K_M there is nothing to repair, so only the collateral shows, and the cell
reads −2.8. Further down, recovery overtakes collateral and the total holds near
90 while the base falls to 85.

**Two limits on this account.** The two-term arithmetic does not fully close:
observed deltas run 3–6 rows better than recovery-minus-collateral predicts,
because the adapter also fixes some rows the base missed at *every* quant, which
the split above assigns to the "hard" group. And the counts are small: 71% is
10 of 14 rows. The three-group split is a real measurement on this fixture, not
a figure to quote: the nine-novel confirmation at 2,655 rows (IQ3_M on tnr-4,
IQ3_XXS on tnr-1) is what would turn it into one.

### RETRACTED: the "cross-GPU reproducibility floor" was confounded

**This section previously reported that temperature 0 is deterministic on one
machine but not across two, citing 8.0% of base predictions changing between an
A6000 and an A100 and deriving a ±1.7-point reproducibility floor. That reading
is wrong and is withdrawn.**

The two Q3_K_XL cells did not share a prompt. Their own `meta.git` records it:
tnr-4 ran commit `4d337725`, whose `attribution_prompt_variants.py` opens "You
assign speaker names to the spoken lines" (pre-#616, 1,825 chars); tnr-1 ran
`5e905c07` on branch `remeasure-michel2-20260920`, which §Prompt already names as
"one commit carrying only the prompt text" (post-#616, 2,071 chars). So the pair
differs in hardware AND prompt, and #616 alone moves 60-67 of 768 rows on the
small bases, about 8%, the same size as the effect attributed to kernels.

Two consequences, both of which stand:

- The ladder row "Q3_K_XL (two boxes), 352 rows" pools two instruments. Read
  +1.7 (tnr-4) and +0.6 (tnr-1) as separate cells, not as a replicate spread.
- **The pooled IQ3 result is NOT affected.** IQ3_M (tnr-4) and IQ3_XXS (tnr-2)
  are both pre-#616 on A6000s, so +4.3 at p=0.014 holds as measured.

**The clean measurement is now in** (§Cross-vendor drift, below): with the
prompt pinned and only the GPU varying, the base arm moves 2.8 points and the
adapter arm 0.5. The withdrawn claim's *direction* survives; its magnitude and
its attribution to kernels alone did not.

What the episode actually shows is that a "replicate" is a claim about the whole
instrument, and this file had the evidence to refute it in the artifacts' own
git provenance the whole time.

### #616 is variant-specific: it moves `michel2_full` and nothing else

The three cells published with the ladder could not separate "helps
`michel2_full`" from "helps everything". Both small bases have now been run
across all three variants #616 touched, same card, same fixture, 768 rows:

| base | variant | pre-#616 | post-#616 | delta | paired | p |
|---|---|---|---|---|---|---|
| Qwen3.5-9B | `michel2` | 70.8 | 70.4 | −0.4 | +49/−52 | 0.842 |
| Qwen3.5-9B | **`michel2_full`** | 71.9 | **74.9** | **+3.0** | +60/−37 | **0.025** |
| Qwen3.5-9B | `michel2_shot` | 69.4 | 70.6 | +1.2 | +52/−43 | 0.412 |
| Qwen3-8B | `michel2` | 75.3 | 73.0 | −2.2 | +49/−66 | 0.135 |
| Qwen3-8B | **`michel2_full`** | 71.7 | **77.0** | **+5.2** | +67/−27 | **<0.001** |
| Qwen3-8B | `michel2_shot` | 71.5 | 73.0 | +1.6 | +66/−54 | 0.315 |

Significant on `michel2_full` for both bases and null everywhere else; the
non-full variants disagree in sign across bases and none approaches
significance.

`michel2_full` is the only variant that sends a surround: `surround_passage()`
renders the window with narration entries marked `[n]` plus 2,000 characters of
context. `michel2` and `michel2_shot` send `passage_text()`, which carries no
narration entries. So the reframing lands where there are narration entries to
get wrong and nowhere else.

**The mechanism is still not established.** The clean-gold fixture scores no
narration rows at all. All 768 are spoken, so the gain is measured entirely on
spoken lines even in the variant that carries narration. Index alignment is the
plausible route (a dropped `[n]` shifts the array and misaligns the spoken
answers after it) and it is testable against the stored replies, but it has not
been tested. Combined with Muse's 0.0, the effect is both variant-specific and
base-dependent.

### Nine novels confirm the adapter's cost at Q4_K_M

| arm | score |
|---|---|
| base | 2511/2655 = **94.6%** |
| + window25b adapter | 2485/2655 = **93.6%** |
| strict paired | **−1.0 points, +59/−85 of 2,650, p = 0.037** |

Four-book gold put Q4_K_M at −2.8 but could not call it (p=0.30, 176 rows). At
2,650 shared rows it is significant. The adapter costs about a point at the top
of the ladder, which is what "repair, not improvement" predicts: there is no
quantisation damage to recover there, so only the collateral shows. Five rows in
each arm went unanswered and are excluded from the strict comparison.

### The A3B adapter was trained on a different task, so its rows say UNMEASURED

Every A3B gold-LN row reads flat to negative: Q4_K_XL −2.2, IQ3_XXS −0.9,
IQ2_XXS −0.4, IQ1_M −2.5. None of it is a verdict on the recipe.

`qwen36a3b_rightsclean_michel2_20260917/train__rightsclean_michel2.jsonl` has
**10,154 rows and every single one carries a one-element completion**
`[{"n": 0, "speaker": ...}]`, with a user prompt of median 838 characters. It is
served with `michel2_full`, which asks for 25 entries off a ~2,720-token prompt.
Its recipe also sets `max_length: 2048` against training prompts whose median is
7,470 characters, so the examples were truncated as well.

This is the same contract mismatch that blocked Muse gen-3, and the A3B adapter
(20260917) predates the window25 rebuild (20260924) that fixed it. It is also
the likeliest source of the roster-line echo recorded in §Prompt: 546 of 2,655
adapter rows on the nine-novel fixture emitting `EMMA (also: …)` instead of
`EMMA`: a model trained only on one-element arrays never learned rule 6's
main-form convention across a 25-entry reply.

The fix needs no new data. `build_window25_michel2_full_20260924.py` is
base-agnostic: it renders windows from the source books with no tokenizer or
model reference. So A3B retrains on the same 1,993 windows that produced the
working Muse adapter. Queued on the A100; `a3b_window25_michel2_full_20260925.sh`
refuses if any training example has a single entry, and re-measures token
lengths under A3B's own tokenizer rather than trusting the 8192 validated on
Muse's.

The Gemma 4 E2B, E4B and 12B window25 runs were reported to use the same
dataset with lr 2e-4, r16/a16 and max_len 8192. Their original training
manifests remain unverified, so the reversal is unconfirmed for those runs.
The early evaluations used
`--jinja --chat-template-kwargs '{"enable_thinking":false}'` confirmed in the
server logs: **E2B 7.4 to 58.5 (+51.1)** and **E4B 33.5 to 67.6 (+34.1)**, both
p<0.001 at 20 windows. E2B's base is 137/176 rows empty *with* the thinking fix
applied, so that is genuine incapacity at the 25-entry contract rather than a
serving defect. **Withdrawn 2026-09-27: it was a serving defect.** The E2B/E4B
q8_0 GGUFs these cells served were converted locally without a
`tokenizer.chat_template`; see §"A fourth family". The 12B adapter is trained but **unevaluated**: the only 12B
GGUF on hand is the QAT release, a different checkpoint from the `-it` base the
adapter was trained on, and serving a LoRA across that gap would produce a
plausible number that means nothing.

### A stale fixture set scored eight of nine books against an empty roster

The first nine-novel IQ3_XXS attempt on tnr-1 was tracking −4.9 points and was
very nearly reported as the nine-novel result contradicting the gold ladder.
Its per-book log gives it away: `roster 0` for every book except
`thesunalsorises`, against tnr-4's 16/74/35/22 for the same books.

Eight of tnr-1's nine PDNC fixtures were stale copies predating `4d337725`
("the seven other held-out PDNC fixtures carry the corpus cast as roster"). The
one correct file was the one copied in that morning to fix a *different* fault,
a missing fixture. That is how the rest escaped checking. `michel2_full` is
built around a ROSTER, and the two arms are not handicapped equally by its
absence, so those rows are unmeasured rather than negative.

**Check the roster count in the per-book header before reading any PDNC cell.**
It is printed on every run and it is the cheapest available proof that the
fixture is the one intended.

### Cross-vendor drift, with the prompt held constant

The replacement for the retracted section. Muse IQ3_XXS gold, base vs
window25b adapter, run on an A6000 (tnr-2) and an RX 9070 XT (ROCm/RDNA4).
Everything but the GPU is pinned: model md5 `5f06dde79ad04f3e6744c988f79b404c`,
adapter md5 `e7000f9e5d7125d87c42b5aea352e472`, `MICHEL2_SYSTEM` sha256
`8447565f8afc7294` (enforced by a preflight that refuses otherwise), and a
harness verified byte-identical: tnr-2's `4d337725` is an ancestor of the
local checkout's `0872ab06` with no commit between them touching
`lora_serving_eval.py` or `attribution_prompt_variants.py`.

| arm | A6000 | RX 9070 XT | drift |
|---|---|---|---|
| base | 85.8 | **88.6** | **2.8 points** |
| + adapter | 90.3 | **89.8** | **0.5 points** |
| delta | **+4.5** | **+1.1** | — |

Two readings, and the second is the important one.

**The adapter arm is the more reproducible one**, 0.5 against 2.8. That was also
the shape of the confounded comparison, so it survives removing the confound,
but two cells is still two cells and it is not claimed as a property.

**The effect size itself moves from +4.5 to +1.1 on a change of GPU.** This is a
sharper caution than the ±1.7 it replaces: a single-box rung measurement cannot
distinguish a four-point effect from a one-point one. Every per-rung delta in
the ladder above is a single box. The pooled IQ3 result (+4.3, p=0.014) is two
rungs on two A6000s, so it is not immune either; it is better powered, not
hardware-independent.

Relevant to scheduling as well: **the RX 9070 XT ran this cell 2.07x FASTER than
the A6000** (6,175s against 12,793s, per-book base-arm ratios 2.00/1.95/2.17/
2.38). An earlier ETA in this session assumed the local card was ~2.6x *slower*
and was simply invented; it was never measured until this pair existed.

### The adapter rescues IQ2_XXS, which is otherwise unusable

Muse IQ2_XXS (7.4 GiB) gold, paired, tnr-2:

| | base | + adapter |
|---|---|---|
| pooled | 28/176 = **15.9%** | 137/176 = **77.8%** |
| rows unanswered | **137 of 176 (78%)** | 7 (4%) |
| strict, on the 37 rows BOTH arms answered | 73.0% | **89.2%** (+16.2, +6/−0, p=0.031) |

**+61.9 points raw.** The base arm is not weak here, it is absent: it answers
about a fifth of rows, and its per-book arms take 10,918s and 14,054s against
the adapter's 485s and 231s because every call burns its full reasoning budget
and returns no content. §"IQ2_XXS is below the contract floor" records the same
collapse on the nine-novel base cell (2,613 empty of 2,655).

The strict row matters: restricted to the 37 rows the base did answer, the
adapter still wins **+16.2 points, +6/−0, p=0.031**. So this is not only a
recovery of output: where the base produces an answer at all, the adapter's is
better.

At IQ3 the adapter repairs discrimination; at IQ2 it repairs the contract
itself. **This moves the usable floor for Muse from 10.4 GiB to 7.4 GiB**, which
changes the card-size guidance. A cross-vendor replicate is running on the
9070 XT before that guidance is rewritten.

### The pooled IQ3 gain does not replicate on the nine-novel fixture

The four-book result above is **+4.3 at p = 0.014 on 352 rows**. Both rungs have
now been run on the nine-novel PDNC fixture at 40 windows a book:

| fixture / rung | n | base | adapter | delta | paired | p |
|---|---|---|---|---|---|---|
| gold IQ3_M (tnr-4) | 176 | 85.2 | 89.2 | +4.0 | +12/−5 | 0.143 |
| gold IQ3_XXS (tnr-2) | 176 | 85.8 | 90.3 | +4.5 | +12/−4 | 0.077 |
| **pooled gold** | 352 | 85.5 | 89.8 | **+4.3** | +24/−9 | **0.014** |
| nine-novel IQ3_M (tnr-4) | 2,655 | 91.7 | 92.1 | +0.4 | +103/−92 | 0.474 |
| nine-novel IQ3_XXS (tnr-1) | 2,655 | 93.0 | 93.2 | +0.2 | +109/−105 | 0.838 |
| **pooled nine-novel** | **5,310** | 92.4 | 92.6 | **+0.3** | +212/−197 | **0.489** |

**Fifteen times the rows and the effect is gone**; 212 improved against 197
regressed is a coin flip. The p = 0.014 cell is now the weaker measurement and
should not be quoted as the headline.

This is not a contradiction of the ladder, it is the same mechanism seen from
the other end. The gold base sits at 85.5 and the nine-novel base at 92.4. The
adapter's gain tracks how far the base is below the fixture's own ceiling, so
where the base is already at the ceiling there is nothing to repair and only the
3.4% collateral shows. It is the same reason Q4_K_M reads −1.0 (p = 0.037).

**The supportable claim is now narrower.** The adapter is unambiguously valuable
where the base is *degraded*, such as IQ2_XXS +61.9 (the Gemma E2B +51.1 / E4B +34.1 first
listed here were a base-file packaging fault; see §"A fourth family"),
and is indistinguishable from nothing where the base is healthy, which includes
the whole nine-novel fixture at IQ3.

### Muse IQ2_XXS: the base itself drops the contract (2026-09-27)

The Muse IQ2_XXS base cells returned HTTP 500s from llama-server ("output that does not
match the expected peg-native format"), and the adapter-only cells were stopped on the
theory that the 500s *were* the collapse. A three-arm diagnostic on identical windows
(Sun Also Rises, 4 windows, paired base + window25b, tnr-2, new prompt) says otherwise:

| serving | peg-native 500s | base | adapter | base unanswered |
|---|---:|---:|---:|---:|
| A: flags the cells used | 4 | 2/36 | 26/36 | 27 |
| B: A + `--reasoning-format deepseek`, `reasoning_strength` low (the reasoning-on row above) | 4 | 2/36 | 26/36 | 27 |
| C: the documented Muse row: `--reasoning off --skip-chat-parsing`, `reasoning_strength` none | **0** | 2/36 | 27/36 | **26** |

B changed nothing (the server was confirmed to start with the flags). C removes every
500, and the base still leaves 26 of 36 rows unanswered: its replies contain no JSON at
all. So at IQ2_XXS the **base cannot hold the output contract**, whatever the parser,
and the adapter restores it (0 unanswered in all three arms). The 500s were parser noise
on top of a real base failure, and the stopped adapter-only cells were measuring
something real. Scope: 36 rows on one book that is in the adapter's training set, so
the adapter arm's accuracy is not a held-out number; the base collapse is the finding.

Artifacts: `lora_serving_eval__muse-iq2xxs-flagdiag-{A,B,C}-tnr-2-20260927.json`.

### Overnight cells, 2026-09-27/28 (nine novels, paired, 2,655 rows)

Each row says whether the adapter was served its **training** prompt (see §"Every Gemma row
in this section was served off its training prompt"). **All nine novels are held out for
every adapter in this table**: the window25 and KL adapters trained on 19 PDNC novels that
exclude the whole evaluation set, so the all-nine column is the held-out result. The
eight-novel column (The Sun Also Rises removed) is kept only for comparison with the
rights-clean michel2 adapters, which did train on it.

| cell | prompt | base to adapter (all nine, held out) | without Sun (8) | collateral |
|---|---|---|---|---:|
| A3B window25 UD-Q4_K_XL (tnr-1) | on | 91.9 to 91.0, −0.8 (+78/−100, p=0.12) | +0.6 (p=0.24) | 4.1% |
| Gemma 12B window25 Q4_K_M (tnr-0) | **off** | 83.2 to 86.3, **+3.1** (+174/−92, p=6e−7) | +2.6 (p=3e−5) | 4.2% |
| Muse KL seed 2, Q3_K_XL (tnr-2) | on | 94.5 to 95.3, +0.8 (+72/−51, p=0.07) | **+1.3** (p=0.001) | 2.0% |
| Muse KL seed 1, Q3_K_XL (tnr-2, 09-26) | on | 94.5 to 95.1, +0.7 (+64/−46, p=0.10) | +0.7 (p=0.09) | 1.8% |
| Muse KL seed 2, IQ3_M (tnr-4) | **off** | 91.7 to 93.2, **+1.5** (+107/−67, p=0.003) | +0.9 (p=0.09) | 2.8% |
| Muse KL seed 1, IQ3_M (tnr-4, 09-26) | **off** | 91.7 to 93.3, +1.6 (+134/−92, p=0.006) | +2.1 (p=9e−5) | 3.8% |

- **The KL recipe replicates across seeds** at both rungs: +0.8 vs +0.7 at Q3_K_XL, +1.5 vs
  +1.6 at IQ3_M, collateral 2–4% throughout. Small and real at IQ3_M, marginal at Q3_K_XL.
- ~~**A3B window25 is flat at Q4_K_XL**~~ **Rescored 2026-09-28 (next section): −2.1, p=0.00015**,
  and IQ3_XXS/IQ2_XXS fall to null; only IQ1_M (+1.5) stays positive. The rows above are the
  stored scoring.
- **Gemma 12B at Q4_K_M: +3.1 off-prompt**, above the +2.11 its Q8_0 cell read. The on-prompt
  twin (same file and adapter, tnr-2) is running; the pair isolates the prompt for Gemma.

Artifacts in `ab_test_runtime/cloud_pull_20260928/`.

## Rescored 2026-09-28: PDNC's silent short names

PDNC lists some names that never speak beside the character who does. The Sign of the
Four's Wooden-Legged Man speaks 100 lines and carries the alias Jonathan Small; PDNC also
lists **"Small" with zero quotations**, so a model answering SMALL for his confession named
the right man and was scored as naming another character. Five such pairs were reviewed by
hand and accepted (`pdnc_fixture.REVIEWED_SILENT_ALIASES`: SMALL, DENNY, BOUNDERBY, HARTHOUSE,
REGGIE); MISS ELLIOT for Anne and BERTRAM for Edmund/Tom were rejected, CATHERINE for Mrs.
Manson Mingott left undecided. An automatic rule was tried first and rejected: it also accepts
SMALL for "A Small, Dark, Brisk Man", who is Williams.

Rescoring every stored artifact (`rescore_fixture_aliases.py`, 367 artifacts, CPU only;
`ab_test_runtime/analysis/rescore_fixture_aliases_20260928.json`) moved exactly the five
reviewed pairs and no other row: 1,465 SMALL, 87 DENNY, 29 BOUNDERBY, 10 REGGIE, 5 HARTHOUSE,
all upward. **Ten of 57 paired verdicts change**, all nine-novel (or eight-novel) panel:

| cell | stored | rescored | what the adapter does on those lines |
|---|---|---|---|
| A3B window25 UD-Q4_K_XL (published, v1.6.0) | −0.8 (p=0.12) | **−2.1** (+78/−134, p=0.00015) | answers MORDECAI SMITH where the base said SMALL |
| A3B window25 UD-IQ3_XXS | **+1.6** (p=0.004) | +0.4 (p=0.50) | echoes PDNC's main name WOODEN-LEGGED MAN |
| A3B window25 UD-IQ2_XXS | +1.3 (p=0.03) | +0.7 (p=0.28) | MORDECAI SMITH (23 of 34) |
| Gemma 12B window25 Q8_0 | **+2.1** (p=0.001) | +1.1 (p=0.09) | echoes WOODEN-LEGGED MAN |
| Muse KL seed 1, IQ3_M | +1.6 (p=0.006) | +1.0 (p=0.08) | base said SMALL / A SMALL DARK BRISK MAN, adapter JONATHAN SMALL |
| Muse KL seed 2, IQ3_M | +1.5 (p=0.003) | +0.9 (p=0.08) | MCMURDO (32 of 34) |
| Qwen3.8 `michel2v1` Q4_K_M, reasoning low (two copies of one cell) | +1.0 (p=0.02) | +0.6 (p=0.17) | echoes WOODEN-LEGGED MAN |
| Qwen3.8 `michel2v1` Q3_K_XL | +0.8 (p=0.047) | +0.8 (p=0.057) | at the threshold |
| Qwen3-14B `attrv1`, eight-novel replication | +2.3 (p=0.03) | +1.9 (p=0.07) | — |

The two Qwen3.8 rows are nine-novel figures, and The Sun Also Rises is one of that adapter's
training books. **On its held-out eight it stays positive**: reasoning off +2.4 to +1.2
(p=6e−4), reasoning low +1.6 to +1.1 (p=0.003), Q3_K_XL +1.0 to +1.0 (p=0.004), IQ2_XXS +1.2 to
+1.3 (p=0.045). For the window25 A3B adapter, which holds out all nine, the eight-novel
figures move the same way: IQ1_M +3.5 to +2.0, IQ3_XXS +2.2 to +0.9 (p=0.10), Q4_K_XL +0.6 to
−0.9 (p=0.09).

Two mechanisms, both invisible under the stored scoring: adapters that are **wrong** on
lines the base got right looked tied, because both were marked wrong; and adapters that
learned PDNC's labelling habit (answering the main name) were credited with an attribution
gain. Unchanged: every large result, including Qwen3-8B window25 (+9.0 at Q3_K_XL, +6.2 at Q4_K_M),
Gemma E2B (+10.3), Gemma 12B Q4_K_M (+2.6, p=3e−5), A3B IQ1_M (+1.5, p=0.013), Qwen3.8 Q4_K_M
reasoning off (+1.5, p=9e−5), Qwen3-14B `attrv1` (+4.8).

### A fourth family, and the same shape

| Gemma window25 adapter | base | adapter | delta |
|---|---|---|---|
| ~~E2B~~ | ~~7.4~~ | ~~58.5~~ | ~~+51.1~~ *(withdrawn: base file had no chat template)* |
| ~~E4B~~ | ~~33.5~~ | ~~67.6~~ | ~~+34.1~~ *(withdrawn: same)* |
| 12B, four-book gold | 86.9 | 85.2 | −1.7 *(3 fixed, 6 broken; p=0.51)* |
| **12B, nine novels** | **85.6** | **87.7** | **+2.11** *(175 fixed, 119 broken; p=0.0013)* |

All three trained on the same 1,993 windows with the same recipe, all served
with the thinking fix confirmed in the server logs. The 12B base holds the
25-entry contract where E2B and E4B do not, so it has far less to recover.

**Withdrawn 2026-09-27: the E2B and E4B rows measured a broken base file, not
Gemma.** Their q8_0 GGUFs (`tnr-1:~/models/gemma4-E{2,4}B-q8_0.gguf`, sha256
`42ff715d…` / `b6b33f03…`) match no Hub copy and carry **no
`tokenizer.chat_template`**; ggml-org's official Q8_0 carries Gemma's 18,567-character
template and is otherwise identical (same tensor count and tokenizer). With `--jinja`
and no embedded template llama-server falls back to a generic format Gemma was not
trained on, which is why the base mostly failed the contract; the same files gave
21–25% on the nine-novel fixture. With a correctly packaged base (unsloth Q4_K_M,
template present, verified in the file) the nine-novel picture is different:

| Q4_K_M, nine novels | base | adapter | fixed / broken | p |
|---|---:|---:|---:|---:|
| E2B (final, 2,655 rows) | **43.7** | 53.6 (**+9.9**) | +460 / −198 | 6e−25 |
| E4B (final, 2,655 rows) | **67.5** | 66.6 (−0.9) | +214 / −238 | 0.28 |

Artifacts: `lora_serving_eval__gemma4-e2b-w25-q4km-paired-michel2_full-tnr-0-pdnc9-20260927.json`,
`lora_serving_eval__gemma4-e4b-w25-q4km-paired-michel2_full-tnr-4-pdnc9-20260927.json`.
All nine novels are held out for the window25 adapters (none of their 19 training novels
is in the evaluation set), so the row above is E4B's held-out result: 67.5 to 66.6, −0.9
(+214/−238, p=0.28), repairing 24.8% of the base's errors and breaking 13.3% of its
correct rows. *Corrected 2026-09-28:* this paragraph first reported the eight novels
without The Sun Also Rises (70.7 to 68.5, −2.2, p=0.008) as the held-out figure, carrying
over a rule that applies to the rights-clean michel2 adapters, not to window25.

**Every Gemma row in this section was served off its training prompt (found
2026-09-27).** The window25 training windows carry `MICHEL2_SYSTEM` `a63e2124546ce050`
(2,071 characters) in every row's `system`; tnr-0 and tnr-4, where all the Gemma cells
ran, serve the older `8447565f8afc7294` (1,825). Both arms share the prompt, so each
pairing is fair, but none of them sees the adapter at the input it was trained on,
including the 12B's +2.11 and E2B's +9.9. The 13–17% collateral on E2B and E4B, three
to four times the larger bases', may be partly that mismatch; that is untested. Until
a matched-prompt cell reads, treat E4B's result as **unmeasured at the trained prompt**,
not as harm. The same applies to the Muse KL IQ3_M cells on tnr-4 (seed 1 and 2). A
matched-prompt E4B re-run is queued on tnr-4 (tag `gemma4-e4b-w25-newprompt`).

One existing pair isolates the prompt: **Muse window25b at Q3_K_XL**, nine novels, both on
A6000s. Off-prompt (tnr-4, `muse-window25b-q3kxl-paired-michel2_full-tnr-4-pdnc9-20260926.json`):
base 93.9, −0.1, repair 47.5%, collateral **3.2%**. Trained prompt (tnr-2,
`muse-window25b-q3kxl-paired-michel2_full-tnr-2-pdnc9-20260926.json`): base 94.5, −0.7,
repair 42.9%, collateral **3.3%**. For Muse the mismatch does not raise collateral. Across
every window25 cell, collateral tracks base strength instead: 3–4% on every base above 85,
10.2% on Qwen3-8B (base 75.5) **on its trained prompt**, 13–21% on the Gemma E2B/E4B
bases (21–68). That points at weak bases, not the prompt, for Gemma's collateral, an
inference from one pair and a cross-family pattern, which the queued E4B re-run tests.

The mismatch runs the other way for the 2026-09-17 **michel2** adapters: Qwen3.8-27B and
Qwen3.6-35B-A3B rights-clean michel2 trained on the *older* `8447565f` text (10,154 of 10,154
training rows), so their cells on tnr-1, local, and tnr-2 after 2026-09-26 were the off-prompt
ones. And the Qwen3-14B `rightsclean` pair is not a clean seed replication: seed 1 trained on
the attribute prompt at `30d09501` (`e5fd22ad`), seed 2's chain replaced the prompt file with
main's on 2026-09-17 (`f39ea0eb`, #565). Released adapters now carry their training prompt in
their names (HF_MODEL_GUIDE §"Adapter names carry their training prompt").
So most of the "rescue" was the adapter compensating for a malformed file; on a
correctly packaged E2B it is a real +9.9, but it also breaks **17%** of the rows the
base already had right, four times the ~4% seen on the larger bases. The 12B's
Q8_0 is ggml-org's official file (template present), so its rows stand. A base-only
GPU A/B of the broken vs official Q8_0 was started and deliberately stopped: the file
metadata above already settles the cause, and the run would only have sized it.

**Check any GGUF for an embedded chat template before trusting a base or adapter
number from it.**

**Corrected 2026-09-26: the 12B adapter is not a cost.** The four-book −1.7
first recorded here is nine discordant rows out of 176; a sign test gives
p=0.51, and §"The per-cell numbers" shows that fixture cannot resolve anything
under about ±4.5 points. It was never evidence of harm. On the nine-novel
fixture (2,655 rows, Q8_0 of `gemma-4-12B-it`, non-QAT, same prompt) the same
adapter is **+2.11, p=0.0013**, repairing 45.8% of the base's errors and
breaking 5.2% of its correct rows, ordinary on both terms of the decomposition
below. The two cells differ in more than fixture: the four-book one ran with
reasoning `none`, the nine-novel one with reasoning `low` (`--reasoning on`,
budget 1024). Their window limits (20 vs 40) are each fixture's standard
instrument, not a difference. So fixture and reasoning effort are confounded;
a four-book re-run at reasoning `low` on the same older-prompt A6000 setup is
queued on tnr-0 (2026-09-26) to separate them. Four
independent model families show the same dose-response: Muse, Qwen3.8, A3B
once retrained, and Gemma.

Artifacts: `cloud_pull_20260925/lora_serving_eval__gemma4-12b-w25-earlyread-w20-tnr4-20260925.json`
(four-book), `cloud_pull_20260926/lora_serving_eval__gemma4-12b-w25-q8_0-paired-michel2_full-tnr-4g-pdnc9-20260925.json`
(nine novels).

The 12B was served on `ggml-org/gemma-4-12B-it-GGUF` (`general.name =
gemma-4-12B-it`), **not** the QAT release sitting on the same box: QAT is a
separate training run, and a LoRA applied across that gap produces a plausible
number that means nothing.

### The adapter does two separable things, and only one of them is broken

The dose-response above is not a property of the adapter. It is two constants
doing arithmetic, and separating them says where training effort should go.

**15 paired serving cells** span base accuracy 15.9% to 94.6%, across four
model families, five quant rungs, three GPU architectures, and both fixtures. Score
each arm not by net accuracy but by what it does to the two populations the base
hands it:

- **repair**: of the rows the base got WRONG, what fraction does the adapter fix?
- **collateral**: of the rows the base got RIGHT, what fraction does it break?

| | mean | sd | correlation with base accuracy |
|---|---:|---:|---:|
| **repair** (% of the base's errors fixed) | **44.8%** | 12.0 | **−0.670** |
| **collateral** (% of the base's correct rows broken) | **3.9%** | 1.1 | **+0.067** |

**Collateral does not track base health at all.** It is a flat tax of about 3.9%
charged whether the base is at 16% or 95%, whether the adapter is repairing two
rows or a hundred and ten. Repair is doing its job; it scales with how much
there is to fix. So:

```
net = 0.448 × (100 − base) − 0.039 × base        crossover at base = 92.0%
```

| base | predicted | observed |
|---:|---:|---:|
| 94.6 | −1.27 | −0.98 |
| 93.0 | −0.49 | +0.15 |
| 91.7 | +0.15 | +0.41 |
| 87.5 | +2.19 | +1.14 |
| 85.2 | +3.31 | +3.98 |

**This is why every training change so far has come back flat.** More data, more
epochs, harder examples, and roster weighting all target repair, which is
already at 45% against a ceiling set by genuine ambiguity. Collateral has never
been targeted and its floor is provably zero:

| change | crossover | net at base 93 |
|---|---:|---:|
| today | 92.0% | −0.49 |
| repair 45% to 65% *(a 45% relative gain; hard)* | 94.3% | +0.92 |
| collateral 3.9% to 2.0% | **95.7%** | **+1.28** |

Per *relative* unit the two have equal leverage on the crossover (1.0×, not the
7× first claimed here before the arithmetic was done). The asymmetry is
**headroom**, not leverage.

#### Collateral is systematic, so it is trainable

It is not random damage. Taking the three nine-novel Muse cells, the rows broken
in one cell are **12–17× enriched** among the rows broken in another, against
the rate expected if each cell broke rows independently, and that holds across
different quant rungs, different GPU architectures *and* different pass-2 prompt
revisions. **65 rows break in ≥2 of the 3 cells; 15 break in all three.**

#### The mechanism is a one-turn lag in alternating dialogue

Of the 105 collateral rows in the IQ3_XXS nine-novel cell, **41.9% are the
speaker of an ADJACENT gold line**, against a ~3.5% chance baseline at the
median roster size of 57. It is asymmetric: **34.3% the previous line's
speaker, 7.6% the next**. The adapter *lags*: it attributes a line to
whoever spoke before it. JAKE BARNES and BRETT ASHLEY, THE WIFE and THE HUSBAND.

Not a contract failure, not an off-roster hallucination, not the roster-line
echo of §Prompt. The right name is in the roster and the base picks it; the
adapter moves it one turn.

It partly propagates: collateral runs have mean length **1.544** against a
within-book shuffled null of 1.069 (95th percentile 1.117), including two runs
of 9 consecutive rows that look like a whole window flipping parity. But **52 of
68 runs are singletons**, so boundary anchoring alone would address a minority
of it, which is why the first countermeasure queued is a loss-side one rather
than a change to the window renderer.

**It is not a data bug.** Checked before blaming the renderer: **0 of the 1,993
training windows have misaligned indices**, and `n` runs 0..24 matching the
prompt marks exactly. Cross-entropy simply cannot see this failure; it is
already told the right answer on the ~93% the base gets right, and the adapter
drifts on them anyway, because the gradient that repairs the other 7% perturbs
them too. Nothing in the loss costs anything for moving a correct answer.

#### The per-cell numbers

| cell | n | base | repaired | collateral | repair % of errors | collateral % of correct | net |
|---|---:|---:|---:|---:|---:|---:|---:|
| `muse-window25b-iq2xxs-nani-gold-tnr-2-20260924` | 176 | 15.9 | 110 | 1 | **74.3%** | **3.6%** | +61.93 |
| `muse-window25b-iq3m-mentionedroster-tnr-4r-pdnc9-20260` | 2655 | 62.6 | 534 | 75 | **53.7%** | **4.5%** | +17.29 |
| `muse-window25b-iq3m-gold-tnr-4-20260924` | 176 | 85.2 | 12 | 5 | **46.2%** | **3.3%** | +3.98 |
| `muse-window25b-iq3xxs-gold-tnr-2-20260924` | 176 | 85.8 | 12 | 4 | **48.0%** | **2.6%** | +4.55 |
| `muse-window25b-q2kxl-gold-tnr-0q-20260924` | 176 | 87.5 | 6 | 4 | **27.3%** | **2.6%** | +1.14 |
| `muse-window25b-q3kxl-gold-tnr-4-20260924` | 176 | 88.6 | 9 | 6 | **45.0%** | **3.8%** | +1.70 |
| `muse-window25b-iq3xxs-gold-local9070xt-20260925` | 176 | 88.6 | 7 | 5 | **35.0%** | **3.2%** | +1.14 |
| `qwen38-rightsclean-michel2-iq2xxs-tnr-0-pdnc9-20260924` | 2655 | 89.0 | 125 | 99 | **43.0%** | **4.2%** | +0.98 |
| `muse-window25b-q3kxl-gold-tnr-1-20260924` | 176 | 90.3 | 6 | 5 | **35.3%** | **3.1%** | +0.57 |
| `muse-window25b-q4km-gold-tnr-4-20260924` | 176 | 90.9 | 5 | 10 | **31.2%** | **6.2%** | -2.84 |
| `muse-window25b-q4km-gold-tnr-0-20260924` | 176 | 90.9 | 5 | 10 | **31.2%** | **6.2%** | -2.84 |
| `muse-window25b-iq3m-tnr-4-pdnc9-20260924` | 2655 | 91.7 | 103 | 92 | **46.6%** | **3.8%** | +0.41 |
| `muse-window25b-iq3xxs-tnr-1h-pdnc9-20260924` | 2655 | 93.0 | 109 | 105 | **58.9%** | **4.3%** | +0.15 |
| `qwen38-rightsclean-michel2-q2kxl-tnr-0q-pdnc9-20260924` | 2655 | 93.7 | 94 | 88 | **56.0%** | **3.5%** | +0.23 |
| `muse-window25b-q4km-tnr-0-pdnc9-20260924` | 2655 | 94.6 | 59 | 85 | **41.0%** | **3.4%** | -0.98 |

Read the two Q4_K_M gold rows as one measurement: they are the same cell on two
A6000 instances and are bit-identical, per §"Temperature 0 is exactly
deterministic within one architecture".

#### Refit over 19 cells (2026-09-26): the flat tax holds, its spread is wider

Four cells landed after the fit above and were added to it rather than left
beside it:

| cell | n | base | repaired | collateral | repair % of errors | collateral % of correct | net |
|---|---:|---:|---:|---:|---:|---:|---:|
| `qwen3-8b-q4km-window25-post616-local9070xt-20260925` | 768 | 77.0 | 90 | 49 | **50.8%** | **8.3%** | +5.34 |
| `gemma4-12b-w25-q8_0-tnr-4g-pdnc9-20260925` | 2655 | 85.6 | 175 | 119 | **45.8%** | **5.2%** | +2.11 |
| `muse-window25b-q3kxl-tnr-0-pdnc9-20260924` † | 2477 | 94.0 | 68 | 75 | **45.9%** | **3.2%** | −0.28 |
| `muse-window25b-iq3xxs-tnr-2-post616-pdnc9-20260926` | 2655 | 93.1 | 90 | 89 | **49.5%** | **3.6%** | +0.04 |

| | 15 cells (above) | 19 cells |
|---|---:|---:|
| repair mean (sd) | 44.8% (12.0) | 45.5% (10.8) |
| repair r(base) | −0.670 | −0.646 |
| collateral mean (sd) | 3.9% (1.1) | **4.2% (1.4)** |
| collateral r(base) | +0.067 | **−0.039** |
| crossover | 92.0% | 91.6% |

(sd is the population sd, as in the first fit; recomputed from every paired
`lora_serving_eval__*paired*.json` under `ab_test_runtime/`, which is exactly
these 19. † scored without 178 unanswered base rows; see below.)

**Collateral still does not track base health**; the correlation moved from
+0.07 to −0.03 across four out-of-sample cells. What changed is the tail: the
Qwen3-8B cell's 8.3% is four sd above the first fit's mean, and outliers now sit
at both ends of the base range (8.3% at base 77.0, 6.2% at base 90.9), which is
what no correlation looks like. Use sd 1.4, not 1.1, when asking whether a
collateral figure is unusual.

**The Q3_K_XL nine-novel "+6.06" was an unanswered base arm, not a repair
rate.** As first reported it read base 87.7 to 93.8, +6.06, p=1.5e-20, repair
72.4%, the highest of any healthy-base cell and +4 points over the fit. Per
book, the whole effect is Pride and Prejudice: base 36.5% with **178 of 296 rows
unanswered**, against 0 unanswered on every other book. All 178 are
`base|batch_failed` rows that came in from the checkpoint: the cell was resumed
several times, and the final segment (`tnr-0:~/muse_q3kxl_pdnc9_resume_tnr0_20260926.log`)
ran only the 3 windows still missing, in 102 s. An earlier complete run of the
same cell on the same box (`adapter_sweep_muse-window25b_tnr-0.log`, which later
died on `Connection refused`) scored Pride and Prejudice's base at **276/296 =
93.2%, 0 unanswered**, so the 36.5% is lost windows, not the model. The adapter
arm answered them and each one scored as a "repair". Without them the cell is
**base 94.0 to 93.7, −0.28, p=0.62, repair 45.9%, collateral 3.2%**, ordinary,
and on the fit (predicted −0.99). Because its checkpoint was stitched across
attempts with different fixture states, treat even the corrected row as one
cell's reading, not a replication target. The decomposition's linearity was
never broken.

Two lessons, both recorded rather than fixed here:

- **An empty prediction is two different things the artifact cannot tell
  apart.** Here it was a transport failure; in the IQ2_XXS gold cell the same
  empty rows are the model's real contract collapse, which a user does hit and
  which the adapter genuinely rescues. Dropping every row either arm left blank
  would erase that rescue (+61.9 to +16.2). Only the run log separates them, so
  unanswered windows need their cause recorded in the artifact.
- **A same-architecture re-run is not a replication at temperature 0.** The tnr-4
  "replication" of this cell matched tnr-0 on every one of its first 1,562 paired
  rows, base and adapter, per §"Temperature 0 is exactly deterministic within one
  architecture". It can only show whether the Pride and Prejudice failure was
  transient.

#### Training the adapter in 4-bit does not cut collateral (2026-09-26)

`muse-qlora4bit-window25` is the window25b recipe with `--load_in_4bit` and nothing
else changed. It was served at IQ3_XXS on the nine novels, tnr-1 A100, #619/#623
prompt. Its base arm matches the bf16 window25b cell on the same box on **all
2,655 rows**, so the two adapters are compared on identical ground:

| adapter @ IQ3_XXS, tnr-1 | net | repaired | collateral (% of correct) | blank |
|---|---:|---:|---:|---:|
| bf16 window25b | +0.15 (p=0.84) | 109 (58.9%) | 105 (4.25%) | 5 |
| qlora4bit | +0.26 (p=0.65) | 93 (50.3%) | **86 (3.48%)** | 0 |

Collateral fell 18% (105 to 86) but not significantly: on the 2,470 rows both
bases got right, 50 broke only under qlora4bit and 69 only under bf16, p=0.099,
short of the ~27% cut this fixture needs. Repair fell by about as much, so net
did not move. Read it as the adapter moving answers less overall, not moving
them more carefully. Only 36 of the two adapters' broken rows are shared, so
two retrains of one recipe already differ by about this much, which is the
bar the KL-to-base adapter has to clear.

Artifact: `cloud_pull_20260926/lora_serving_eval__muse-qlora4bit-window25-iq3xxs-paired-michel2_full-tnr-1-pdnc9-20260926.json`.


**Score every future adapter arm this way.** Net accuracy is the difference of
two similar rates and hides both of them: at IQ3_XXS it reads +0.2 while the
adapter is repairing 109 rows and destroying 105. On the nine-novel fixture a
27% relative collateral cut (105 to 77) reaches p<0.05; net accuracy needs +1.1
points, which even a 40% collateral cut does not deliver.

On the four-book gold fixture, at its observed discordant rate, nothing smaller
than **+4.5 points** is resolvable at all (n=176, ~10 discordant pairs, 8 net
rows needed). That retrospectively explains the retraction in §"The pooled IQ3
gain does not replicate": the celebrated pooled gold **+4.3 at p = 0.014** sat
essentially AT that fixture's detection floor. It did not fail to replicate; a
fixture that can only resolve large effects will only ever report large effects,
so it was never able to measure something small.

### Temperature 0 is exactly deterministic within one architecture

Muse Q4_K_M gold ran on two different A6000 instances (`dlgr5prk` and
`d2ijtkhu`), same commit `4d337725`, same build:

**0 of 352 predictions differ. Not one character.**

That completes the reproducibility picture and makes the cross-vendor numbers
stronger rather than weaker; every point of drift measured between *different*
architectures is attributable to the hardware, not to sampling:

| comparison | base-arm drift |
|---|---|
| same architecture, same build | **0.0%, bit-identical** |
| cross-vendor (A6000 vs RX 9070 XT) | 2.8 points |
| cross-architecture (A6000 vs A100) | 8.0% of predictions (also prompt-confounded, §RETRACTED) |

### IQ2_XXS is below the contract floor, and the accuracy number says so wrongly

Muse IQ2_XXS (7.4 GiB) base, nine-novel fixture, 2,655 rows: **1.1%**.

That figure is not an attribution score. **2,613 of the 2,655 predictions are the
empty string**: the model cannot hold the JSON contract at 2 bits at all. Only
42 rows produced any answer. Recorded here so the number is never averaged into
a quant ladder as though it were a weak result rather than an absent one; the
usable range for Muse on this task ends at IQ3_XXS.

### #616's prompt reframing, measured

#616 reopened `MICHEL2_SYSTEM` from "You assign speaker names to the spoken lines
of a novel" to "You label EVERY marked entry … narration entries included". The
probe branch carries its own copy of the prompt and had never been updated, so
every `michel2_full` number on it, including the 90.5 in this file, was taken
with a prompt the product had stopped shipping. Re-measured with the prompt text
ported and nothing else changed (both literals 2,071 chars, sha256
`a63e2124546ce050`), four-book gold, 768 rows:

| cell | pre-#616 | post-#616 | delta | paired | p |
|---|---|---|---|---|---|
| Qwen3-8B Q4_K_M `michel2_full` | 71.7 | **77.0** | +5.2 | +67/−27 | <0.001 |
| Qwen3.5-9B Q4_K_M `michel2_full` | 71.9 | **74.9** | +3.0 | +60/−37 | 0.025 |
| Qwen3.5-9B Q4_K_M `michel2` | 70.8 | 70.4 | −0.4 | +49/−52 | 0.842 |

Significant on `michel2_full` for both bases, null on `michel2`.

**On Muse the same change measured NOTHING**, and that cell already existed:
`muse-michel2full-low-tnr1-cleangold-replication-20260917` vs
`…-reworded-20260920` are **695/768 = 90.5% both times**, same box, same binary,
same fixture, a commit apart carrying only the prompt text. The per-book numbers
do move and offset: setcx18 87.5 to 80.7, seriesa16 85.7 to 92.5, owari 93.8 to
92.0, seriesb 91.4 to 91.4. So it is a coincidence of cancelling shifts rather
than a null on every book, but the total is unchanged.

So the reframing's effect is **base-dependent: +5.2 and +3.0 on two ~8B bases,
0.0 on Muse.** The reading that fits is that #616 fixes a compliance failure the
weak bases had and the strong one never did. `index_head_check` was rejecting
dropped `[n]` entries from small models, not from Muse. That compliance-failure
explanation is an inference, and the mechanism above is still open.

**The mechanism is NOT established, and the obvious explanation is false.** The
natural reading is that the fix teaches the model to label narration, and
`michel2_full` is the variant whose window contains narration entries. That reading was
checked against the rows rather than asserted: the clean-gold fixture contains
**no narration rows at all**, all 768 are spoken lines, so the entire gain is on
spoken lines. Why an instruction about narration entries improves spoken-line
accuracy is open.


## September 28: prompt text, reasoning strength, and the cast list

**With the training prompt template, Muse window25b gains at Q4_K_M.** Same box,
file and adapter; only `MICHEL2_SYSTEM` differs:

| Muse window25b, KQuant Q4_K_M, nine novels | base to adapter | fixed / broken | p |
|---|---|---:|---:|
| older text `8447` (09-24) | 94.7 to 93.6 (−1.1) | +58 / −86 | 0.024 |
| its training text `a63e` (09-27) | 94.2 to **95.2 (+1.1)** | +77 / −49 | 0.016 |

**The KL adapter, on its training prompt: no reliable gain above IQ2.** Seed 1 at IQ3_M read
**+1.7** (91.5 to 93.2, +123/−77, p=0.0014), but at IQ3_XXS the two seeds on two GPUs disagree:

| KL at IQ3_XXS, nine novels | A6000 | A100 |
|---|---|---|
| seed 1 | −1.5 (p=0.003) | −1.3 (+85/−120, p=0.017) |
| seed 2 | −0.2 (+80/−85, p=0.76) | +1.5 (+103/−63, p=0.002) |

Seed 1 hurts on both cards; seed 2's +1.5 did not survive the move to the A6000. Base arms are
identical run to run on one card (93.07 twice on the A100) and 0.5 apart between cards. At Q4_K_M
both seeds are flat (seed 1 −0.3, p=0.61; seed 2 +0.6, p=0.19).

**At IQ2_XXS, adapter only,** KL answers almost every line: **83.4%** with 0.2% unanswered, against
window25b's 71.8% with 13.7%, both served at `reasoning_strength` "none". **Served at `low` (the
trained strength) both are worse**, with replies capped at 4,096 tokens (`--hard-max-tokens`, #690)
because at `low` IQ2 runs on to the length limit: window25b 71.8 to **65.8** (+91/−251,
p=2e-18; 525 unanswered), KL 83.4 to **82.4** (+22/−48, p=0.003). At IQ2, serve at "none".

**Which reasoning strength a Muse run actually rendered.** Adapters train at `low`. Measured with
llama-server `/apply-template` on three builds (identical):

| server `--chat-template-kwargs` | request `reasoning_effort` | rendered |
|---|---|---|
| none set | low | low |
| none set | none, or omitted | **high** |
| `{"reasoning_strength":"none"}` | any, including low | **none** |
| `{"reasoning_strength":"low"}` | any | low |

Every nine-novel adapter sweep of 09-22..28 rendered `low`. The 09-13 tplfix product evaluations
(the +4.4 to +8.5 quoted in the Muse-Glimmer HF discussion #63) rendered `none`; several 09-12/13
runs rendered `high`. Scope and evidence: `ab_test_runtime/analysis/muse_reasoning_strength_audit_20260928.md`.

**A shorter cast list hurts on both models measured.** Offering only the characters mentioned in
the window plus the previous window's speakers, capped at 30 (`--roster-mode mentioned`):

| nine novels | full list | mentioned, cap 30 | on lines where the speaker was offered |
|---|---:|---:|---|
| Muse window25b IQ3_M (base) | 92.3 | **63.6** | 93.5 vs 95.9 with the full list |
| DeepSeek v4-pro, thinking off | 98.0 | **86.0** | 98.7 vs 99.0 |

The short list leaves the real speaker out on about half the lines. For DeepSeek that is the whole
loss; Muse also does worse when the speaker is offered.

**Published:** the window25b adapter as `Om22s/alexandria-muse-glimmer-attribution` v1.0.1, the
card carrying only on-prompt cells and each row's serving condition.

**The Qwen3-8B window25 adapter gains more the smaller the quant, until the base collapses**
(nine novels, rescored with the reviewed aliases; UD-Q2_K_XL has two training seeds, the other rungs one):

| Qwen3-8B base | base to adapter | fixed / broken | p |
|---|---|---:|---:|
| Q8_0 | 77.2 to 83.9 (+6.7) | +378 / −201 | 2e-13 |
| Q4_K_M | 76.6 to 82.8 (+6.2) | Hub card v1.6.2 | |
| UD-Q3_K_XL | +9.0 | Hub card v1.6.2 | |
| Q3_K_M | 72.3 to **83.4 (+11.0)** | +476 / −183 | 6e-31 |
| UD-IQ3_XXS | 66.7 to **79.9 (+13.2)** | +539 / −189 | 8e-40 |
| Q2_K | 62.5 to **73.0 (+10.5)** | +575 / −296 | 2e-21 |
| UD-Q2_K_XL, seed 1 | 62.3 to **74.5 (+12.2)** | +597 / −274 | 2e-28 |
| UD-Q2_K_XL, seed 2 (A100) | 65.0 to **77.0 (+11.9)** | +530 / −213 | 5e-32 |
| UD-IQ2_M | 60.0 to **75.9 (+15.9)** | +644 / −223 | 4e-48 |
| UD-IQ2_XXS | 30.3 to 38.6 (+8.2) | +548 / −329 | 1e-13 |

The cells ran on different boxes and harness revisions. The second UD-Q2_K_XL seed's base arm scores 65.0 against
seed 1's 62.3, and a base arm has no adapter, so that gap is serving, not the seed. Q2_K, UD-IQ3_XXS and UD-IQ2_M
ran with a 16384-token retry cap the other cells did not have, and the result files record neither the
llama.cpp build nor a hash of the prompt text. The Hub card (v1.6.6) carries the same caveats.

IQ2_XXS was served correctly (template embedded, 98% answered) and is unusable either way.

**Gemma 4 12B window25 at Q4_K_M, with and without the reported training template:** +2.1 (84.2 to 86.3, +184/−129,
p=0.002) on it, +2.6 (84.4 to 87.0, +174/−104) on the older text. Its training prompt did not
enlarge the gain, and unanswered lines rose from 19 to 51 (of 2,655).

**DeepSeek v4-pro: thinking `low` beat thinking off on every set measured.**

| set | off | low | fixed / broken | p |
|---|---:|---:|---:|---:|
| nine novels | 98.0 | 98.6 | +29 / −13 | 0.02 |
| goal 4.2's nine books, 40 windows | 96.5 | 97.8 | +48 / −10 | 5e-7 |
| WP2021 (Chinese), 380 lines | 93.9 | 98.7 | +20 / −2 | 1e-4 |

Low costs about six times as much per line in output tokens.

**Goal 4.2, the Qwen3.8 half** (UD-Q3_K_XL, same 2,893 lines): 92.0% against DeepSeek's 96.5
(off) and 97.8 (low); five of the nine books are within 5 points of DeepSeek off (Hard Times,
Northanger Abbey, Persuasion, The Sign of the Four, Where Angels Fear to Tread), four are 6–8
behind (A Passage to India, A Room with a View, Howards End, Winnie-the-Pooh).

**Qwen3.6-35B-A3B on all 28 PDNC novels is flat from IQ1_M to IQ3_XXS:** 89.2 / 87.9 / 89.1
(IQ1_M / IQ2_XXS / IQ3_XXS); IQ3_XXS vs IQ1_M +131/−133, p=0.95.

**Voice LoRA at lr 2e-6 does not stop** (LJSpeech, the 1e-6 eval recipe otherwise): seed 1235
fails the stop check (median 3.2× the expected length, worst 30×) and seed 1234 passes on the
median while two of its five lines run 16× and 18×. The shipped 1e-6 adapter, same session:
worst 1.2×. The 1e-6 row stands. `verify_adapter_stops` judges the median, which passed an
adapter that runs away on 40% of its lines.

## Independence check on novels this project never tuned on (2026-09-17/18)

Every number above is on the same four light novels (768 rows) that every
prompt and adapter decision was made against. The check: DeepSeek v4-pro
(thinking off), `default` against `michel2_full`, on two PDNC novels whose
gold is the published `quotation_info.csv` with the corpus cast as the roster
(`pdnc_fixture.py`; the attestation gate is off for corpus-cast fixtures).

| novel | rows | default | michel2_full | delta | evidence |
|---|---:|---:|---:|---:|---|
| *Emma* (Austen) | 998 | 96.9 | **99.4** | +2.5 | `lora_serving_eval__deepseek-v4-pro-api-pdnc_emma-batch25-thinking-off-{default,michel2_full}-20260917.json` |
| *The Sun Also Rises* (Hemingway) | 1,759 | 87.0 | **92.1** | +5.1 | `…pdnc_thesunalsorises-…` |

The prompt's gain replicates on both, and is largest on the harder book,
the same shape as on the four light novels, on text that shares nothing with
them. Rule adopted: **a product default needs both fixtures; owari is the
tie-breaker.** The nine-book version (Emma, Mansfield Park, Northanger Abbey,
Persuasion, Pride and Prejudice, Sense and Sensibility, The Awakening, The Sign
of the Four, The Sun Also Rises; ~2,300 evenly spaced rows via
`--window-limit`) ran on the RX 9070 XT for A3B IQ3_XXS / IQ2_XXS / IQ1_M
(`local_matrix_20260917d.sh` + `local_matrix_makeup_20260918b.sh`); the
Qwen3-14B and Muse prompt blocks moved to the cloud boxes (tnr-2 / tnr-0 /
tnr-1, 2026-09-20). Complete cells:

| A3B quant (experts in RAM, RX 9070 XT) | default | michel | michel2 | michel2_full | michel2_shot |
|---|---:|---:|---:|---:|---:|
| UD-IQ3_XXS 13.2 GB | 78.7 | running | 87.9 | **91.6** | queued |
| UD-IQ2_XXS 10.8 GB | 75.1 | 85.3 | 87.5 | **90.5** | 87.5 |
| UD-IQ1_M 10.0 GB | dropped | dropped | dropped | **89.3** | dropped |

Nine-novel base scores, 2,655 rows each, 0 blank (`lora_serving_eval__a3b-<quant>-<variant>-local-9070xt-pdnc9lite-low-schema-20260917.json`, 2026-09-18/20). **The chain was cut on 2026-09-19 at 9:18 PM** after the IQ1_M `michel2_full` cell: the four other IQ1_M prompts, the Qwen3.5-9B / Qwen3-8B / Uncensored / Gemma-E4B sweep were dropped so the reference arms, the contamination campaign and the full-book drift run could have the card (they are recorded here as dropped, not pending). The product prompt is 13–16 points over `default` at every rung, and the three rungs sit within 2.3 points of each other under it (91.6 / 90.5 / 89.3); the 10 GB IQ1_M loses less to quantisation on these novels than on the four light novels (85.0). The two hard books are the same at every rung: The Sun Also Rises 79–81 and The Sign of the Four 79–85.

`lora_serving_eval__a3b-iq3xxs-michel2_full-local-9070xt-pdnc9lite-low-schema-20260917.json`.
The two hard books are Doyle and Hemingway: terse, sparsely attributed
dialogue. That is the same shape DeepSeek showed, with Sun Also Rises its low book at
92.1. Higher than its four-book 88.0: the light novels are the harder
fixture. Against its own `default` control on the same rows the prompt is
worth ~18 points on books this project never tuned on.
